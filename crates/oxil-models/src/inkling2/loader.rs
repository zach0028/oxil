//! Inkling 2 checkpoint loader over normalized tensor keys.

use oxil_backend::{MlxBackend, Tensor};

use crate::ModelError;
use crate::config::{Inkling2LoopConfig, QuantizationMap};
use crate::weights::{EmbeddingWeights, LinearWeights, WeightStore};

use super::keys::NormalizedKeys;
use super::loader_layer::{load_layer, load_message_queries, reshape_query};
use super::weights::{Inkling2LayerWeights, Inkling2Weights};

pub(super) fn take_req(
    store: &mut WeightStore,
    keys: &NormalizedKeys,
    canonical: &str,
) -> Result<Tensor, ModelError> {
    let actual = keys
        .get(canonical)
        .ok_or_else(|| ModelError::MissingWeight(canonical.to_owned()))?;
    store.take_tensor(actual)
}

pub(super) fn take_opt(
    store: &mut WeightStore,
    keys: &NormalizedKeys,
    canonical: &str,
) -> Result<Option<Tensor>, ModelError> {
    let Some(actual) = keys.get(canonical) else {
        return Ok(None);
    };
    Ok(Some(store.take_tensor(actual)?))
}

pub(crate) fn infer_quant(
    weight: &Tensor,
    scales: &Tensor,
    in_features: usize,
    expert: bool,
) -> Result<(i32, i32, String), ModelError> {
    let ws = weight.shape();
    let ss = scales.shape();
    let packed = *ws
        .last()
        .ok_or_else(|| ModelError::InvalidShape("quant weight missing last dim".into()))?;
    let groups = *ss
        .last()
        .ok_or_else(|| ModelError::InvalidShape("quant scales missing last dim".into()))?;
    if in_features == 0 || packed.saturating_mul(32) % in_features != 0 {
        return Err(ModelError::InvalidShape(format!(
            "cannot infer bit-width from weight shape {ws:?} for in_features {in_features}"
        )));
    }
    let bits = i32::try_from(packed * 32 / in_features)
        .map_err(|_| ModelError::InvalidShape("quant bits overflow i32".into()))?;
    if groups == 0 || !in_features.is_multiple_of(groups) {
        return Err(ModelError::InvalidShape(format!(
            "cannot infer group size from scales shape {ss:?} for in_features {in_features}"
        )));
    }
    let group_size = i32::try_from(in_features / groups)
        .map_err(|_| ModelError::InvalidShape("quant group size overflow i32".into()))?;
    let elems: u64 = ss
        .iter()
        .try_fold(1_u64, |acc, &d| acc.checked_mul(d as u64))
        .ok_or_else(|| ModelError::InvalidShape("scales element count overflow".into()))?;
    let bytes = scales.nbytes().0;
    let bpe = bytes.checked_div(elems).unwrap_or(0);
    let mode = if bpe == 1 {
        match (bits, group_size) {
            (4, 16) => "nvfp4",
            (8, 32) => "mxfp8",
            _ => {
                if expert {
                    return Err(ModelError::InvalidShape(format!(
                        "unsupported Inkling expert quant bits={bits} group={group_size}"
                    )));
                }
                "affine"
            }
        }
    } else {
        "affine"
    };
    Ok((bits, group_size, mode.to_owned()))
}

pub(super) fn load_linear(
    backend: &MlxBackend,
    store: &mut WeightStore,
    keys: &NormalizedKeys,
    prefix: &str,
    in_features: usize,
    _quant: &QuantizationMap,
) -> Result<LinearWeights, ModelError> {
    let weight = take_req(store, keys, &format!("{prefix}.weight"))?;
    let Some(scales) = take_opt(store, keys, &format!("{prefix}.scales"))? else {
        return Ok(LinearWeights::Dense(weight));
    };
    let biases = take_opt(store, keys, &format!("{prefix}.biases"))?;
    let (bits, group_size, mode) = infer_quant(&weight, &scales, in_features, false)?;
    let _ = backend;
    Ok(LinearWeights::Quantized {
        weight,
        scales,
        biases,
        bits,
        group_size,
        mode,
    })
}

pub(super) fn slice_linear_rows(
    backend: &MlxBackend,
    lin: &LinearWeights,
    start: usize,
    end: usize,
) -> Result<LinearWeights, ModelError> {
    if start >= end {
        return Err(ModelError::InvalidShape(format!(
            "empty linear row slice {start}..{end}"
        )));
    }
    let start_i =
        i32::try_from(start).map_err(|_| ModelError::InvalidShape("row overflow".into()))?;
    let end_i = i32::try_from(end).map_err(|_| ModelError::InvalidShape("row overflow".into()))?;
    match lin {
        LinearWeights::Dense(w) => {
            let shape = w.shape();
            let [_, cols] = shape.as_slice() else {
                return Err(ModelError::InvalidShape("dense linear must be 2D".into()));
            };
            let cols_i = i32::try_from(*cols)
                .map_err(|_| ModelError::InvalidShape("cols overflow".into()))?;
            let out = backend.slice(w, &[start_i, 0], &[end_i, cols_i])?;
            Ok(LinearWeights::Dense(out))
        }
        LinearWeights::Quantized {
            weight,
            scales,
            biases,
            bits,
            group_size,
            mode,
        } => {
            let wshape = weight.shape();
            let sshape = scales.shape();
            let [_, wcols] = wshape.as_slice() else {
                return Err(ModelError::InvalidShape("quant weight must be 2D".into()));
            };
            let [_, scols] = sshape.as_slice() else {
                return Err(ModelError::InvalidShape("quant scales must be 2D".into()));
            };
            let wcols_i = i32::try_from(*wcols)
                .map_err(|_| ModelError::InvalidShape("cols overflow".into()))?;
            let scols_i = i32::try_from(*scols)
                .map_err(|_| ModelError::InvalidShape("cols overflow".into()))?;
            let weight = backend.slice(weight, &[start_i, 0], &[end_i, wcols_i])?;
            let scales = backend.slice(scales, &[start_i, 0], &[end_i, scols_i])?;
            let biases = match biases {
                Some(b) => Some(backend.slice(b, &[start_i, 0], &[end_i, scols_i])?),
                None => None,
            };
            Ok(LinearWeights::Quantized {
                weight,
                scales,
                biases,
                bits: *bits,
                group_size: *group_size,
                mode: mode.clone(),
            })
        }
        _ => Err(ModelError::UnsupportedFormat(
            "Inkling 2 fused linear slicing only supports dense/affine".into(),
        )),
    }
}

pub(super) fn concat_linear_rows(
    backend: &MlxBackend,
    parts: &[LinearWeights],
) -> Result<LinearWeights, ModelError> {
    if parts.is_empty() {
        return Err(ModelError::InvalidShape("concat_linear_rows empty".into()));
    }
    if parts.len() == 1 {
        return match &parts[0] {
            LinearWeights::Dense(w) => Ok(LinearWeights::Dense(w.clone())),
            LinearWeights::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            } => Ok(LinearWeights::Quantized {
                weight: weight.clone(),
                scales: scales.clone(),
                biases: biases.clone(),
                bits: *bits,
                group_size: *group_size,
                mode: mode.clone(),
            }),
            _ => Err(ModelError::UnsupportedFormat(
                "concat_linear_rows unsupported linear kind".into(),
            )),
        };
    }
    match &parts[0] {
        LinearWeights::Dense(_) => {
            let mut weights = Vec::with_capacity(parts.len());
            for part in parts {
                let LinearWeights::Dense(w) = part else {
                    return Err(ModelError::InvalidShape(
                        "cannot mix dense and quantized linear rows".into(),
                    ));
                };
                weights.push(w.clone());
            }
            Ok(LinearWeights::Dense(backend.concat_many(&weights, 0)?))
        }
        LinearWeights::Quantized {
            bits,
            group_size,
            mode,
            biases: first_bias,
            ..
        } => {
            let mut weights = Vec::with_capacity(parts.len());
            let mut scales = Vec::with_capacity(parts.len());
            let mut biases = Vec::with_capacity(parts.len());
            for part in parts {
                let LinearWeights::Quantized {
                    weight,
                    scales: s,
                    biases: b,
                    bits: pb,
                    group_size: pg,
                    mode: pm,
                } = part
                else {
                    return Err(ModelError::InvalidShape(
                        "cannot mix dense and quantized linear rows".into(),
                    ));
                };
                if pb != bits || pg != group_size || pm != mode {
                    return Err(ModelError::UnsupportedFormat(
                        "Inkling 2 fused rows have mixed quantization specs".into(),
                    ));
                }
                weights.push(weight.clone());
                scales.push(s.clone());
                match (first_bias.as_ref(), b.as_ref()) {
                    (Some(_), Some(bb)) => biases.push(bb.clone()),
                    (None, None) => {}
                    _ => {
                        return Err(ModelError::InvalidShape(
                            "Inkling 2 fused rows mix bias presence".into(),
                        ));
                    }
                }
            }
            let weight = backend.concat_many(&weights, 0)?;
            let scales = backend.concat_many(&scales, 0)?;
            let biases = if biases.is_empty() {
                None
            } else {
                Some(backend.concat_many(&biases, 0)?)
            };
            Ok(LinearWeights::Quantized {
                weight,
                scales,
                biases,
                bits: *bits,
                group_size: *group_size,
                mode: mode.clone(),
            })
        }
        _ => Err(ModelError::UnsupportedFormat(
            "concat_linear_rows unsupported linear kind".into(),
        )),
    }
}

pub(super) fn normalize_conv_weight(
    backend: &MlxBackend,
    tensor: &Tensor,
    channels: usize,
    kernel: usize,
) -> Result<Tensor, ModelError> {
    let shape = tensor.shape();
    let c_i = i32::try_from(channels).map_err(|_| ModelError::InvalidShape("C overflow".into()))?;
    let k_i = i32::try_from(kernel).map_err(|_| ModelError::InvalidShape("K overflow".into()))?;
    match shape.as_slice() {
        [c, k] if *c == channels && *k == kernel => Ok(backend.reshape(tensor, &[c_i, k_i, 1])?),
        [c, k, 1] if *c == channels && *k == kernel => Ok(tensor.clone()),
        [c, 1, k] if *c == channels && *k == kernel => {
            let t = backend.transpose(tensor, &[0, 2, 1])?;
            Ok(backend.reshape(&t, &[c_i, k_i, 1])?)
        }
        _ => Err(ModelError::InvalidShape(format!(
            "conv weight shape {shape:?} does not match channels={channels} kernel={kernel}"
        ))),
    }
}

pub(super) fn normalize_static(
    backend: &MlxBackend,
    tensor: &Tensor,
    kernel: usize,
    channels: usize,
) -> Result<Tensor, ModelError> {
    let shape = tensor.shape();
    match shape.as_slice() {
        [k, c] if *k == kernel && *c == channels => Ok(tensor.clone()),
        [c, k] if *c == channels && *k == kernel => Ok(backend.transpose(tensor, &[1, 0])?),
        _ => Err(ModelError::InvalidShape(format!(
            "static conv shape {shape:?} does not match kernel={kernel} channels={channels}"
        ))),
    }
}

fn load_embedding(
    store: &mut WeightStore,
    keys: &NormalizedKeys,
    config: &Inkling2LoopConfig,
    quant: &QuantizationMap,
) -> Result<EmbeddingWeights, ModelError> {
    let weight = take_req(store, keys, "model.embed.weight")?;
    let Some(scales) = take_opt(store, keys, "model.embed.scales")? else {
        return Ok(EmbeddingWeights::Dense(weight));
    };
    let biases = take_opt(store, keys, "model.embed.biases")?;
    let (bits, group_size, mode) = infer_quant(&weight, &scales, config.hidden_size, false)?;
    let _ = quant;
    Ok(EmbeddingWeights::Quantized {
        weight,
        scales,
        biases,
        bits,
        group_size,
        mode,
    })
}

/// Computes the derived loop-controller weights once. Left lazy, the compiled decode traces would
/// capture their concatenations and casts and repeat them for every token.
fn materialize_controllers(
    backend: &MlxBackend,
    layers: &[Inkling2LayerWeights],
) -> Result<(), ModelError> {
    let mut batch = backend.eval_batch();
    for layer in layers {
        for gate in layer.controllers.iter().flatten() {
            batch.push(&gate.fg_bf16);
        }
        let stacked = [
            &layer.controller_down3,
            &layer.controller_fg3,
            &layer.controller_norms3,
        ];
        for tensor in stacked.into_iter().flatten() {
            batch.push(tensor);
        }
    }
    Ok(batch.eval()?)
}

/// Loads all text weights from a checkpoint directory.
pub fn load_weights(
    backend: &MlxBackend,
    model_dir: &std::path::Path,
    config: &Inkling2LoopConfig,
    quant: &QuantizationMap,
) -> Result<Inkling2Weights, ModelError> {
    let mut store = WeightStore::open(model_dir)?;
    let raw_keys = store.keys();
    let keys = NormalizedKeys::build(&raw_keys, config)?;
    let embed = load_embedding(&mut store, &keys, config, quant)?;
    let embed_norm = take_req(&mut store, &keys, "model.embed_norm.weight")?;
    let norm = take_req(&mut store, &keys, "model.norm.weight")?;
    let final_q = take_req(&mut store, &keys, "model.final_input.query")?;
    let final_input_query = reshape_query(backend, &final_q, 1, config.hidden_size)?;
    let message_queries = load_message_queries(backend, &mut store, &keys, config)?;
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for idx in 0..config.num_hidden_layers {
        layers.push(load_layer(
            backend,
            &mut store,
            &keys,
            config,
            quant,
            idx,
            &message_queries,
        )?);
    }
    materialize_controllers(backend, &layers)?;
    let lm_head = load_linear(
        backend,
        &mut store,
        &keys,
        "lm_head",
        config.hidden_size,
        quant,
    )?;
    Ok(Inkling2Weights {
        embed,
        embed_norm,
        norm,
        final_input_query,
        layers,
        lm_head,
    })
}
