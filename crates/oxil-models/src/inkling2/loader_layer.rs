//! Inkling 2 layer, loop-controller, message-query, and routed-expert loader helpers.

use std::collections::HashMap;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape};

use crate::ModelError;
use crate::config::{Inkling2LoopConfig, QuantizationMap};
use crate::weights::{SwitchLinearWeights, WeightStore};

use super::keys::{InklingLayout, NormalizedKeys};
use super::loader::{
    concat_linear_rows, infer_quant, load_linear, normalize_conv_weight, normalize_static,
    slice_linear_rows, take_opt, take_req,
};
use super::weights::{
    Inkling2AttentionWeights, Inkling2LayerWeights, Inkling2MessageGateWeights, Inkling2MoeWeights,
};

fn stack_interleaved(
    backend: &MlxBackend,
    gate: &Tensor,
    up: &Tensor,
    experts: usize,
    out: usize,
    cols: usize,
) -> Result<Tensor, ModelError> {
    let e_i = i32::try_from(experts).map_err(|_| ModelError::InvalidShape("E overflow".into()))?;
    let c_i = i32::try_from(cols).map_err(|_| ModelError::InvalidShape("cols overflow".into()))?;
    let g = backend.expand_dims(gate, 2)?; // [E, out, 1, cols]
    let u = backend.expand_dims(up, 2)?;
    let both = backend.concat2(&g, &u, 2)?; // [E, out, 2, cols]
    let rows_i =
        i32::try_from(out * 2).map_err(|_| ModelError::InvalidShape("rows overflow".into()))?;
    Ok(backend.reshape(&both, &[e_i, rows_i, c_i])?)
}

#[allow(clippy::too_many_arguments)]
fn combine_expert_parts(
    backend: &MlxBackend,
    store: &mut WeightStore,
    keys: &NormalizedKeys,
    config: &Inkling2LoopConfig,
    layer_prefix: &str,
    which: &str,
    in_features: usize,
    inter: usize,
) -> Result<(SwitchLinearWeights, Option<Tensor>), ModelError> {
    let combined = format!("{layer_prefix}mlp.experts.{which}");
    let experts = config.n_routed_experts;
    let (weight, scales, biases, global_scale) = if keys.contains(&format!("{combined}.weight")) {
        let weight = take_req(store, keys, &format!("{combined}.weight"))?;
        let scales = take_opt(store, keys, &format!("{combined}.scales"))?;
        let biases = take_opt(store, keys, &format!("{combined}.biases"))?;
        let gs = load_expert_global_scale(backend, store, keys, &combined)?;
        (weight, scales, biases, gs)
    } else {
        let (src_gate, src_up) = if which == "gate_up_proj" {
            (
                format!("{layer_prefix}mlp.experts.gate_proj"),
                format!("{layer_prefix}mlp.experts.up_proj"),
            )
        } else {
            return Err(ModelError::MissingWeight(format!("{combined}.weight")));
        };
        let gw = take_req(store, keys, &format!("{src_gate}.weight"))?;
        let uw = take_req(store, keys, &format!("{src_up}.weight"))?;
        let wshape = gw.shape();
        let cols = *wshape
            .last()
            .ok_or_else(|| ModelError::InvalidShape("expert weight missing cols".into()))?;
        let weight = stack_interleaved(backend, &gw, &uw, experts, inter, cols)?;
        let gs_scales = take_opt(store, keys, &format!("{src_gate}.scales"))?;
        let us_scales = take_opt(store, keys, &format!("{src_up}.scales"))?;
        let scales = match (gs_scales, us_scales) {
            (Some(gs), Some(us)) => {
                let sshape = gs.shape();
                let groups = *sshape
                    .last()
                    .ok_or_else(|| ModelError::InvalidShape("scales missing cols".into()))?;
                Some(stack_interleaved(
                    backend, &gs, &us, experts, inter, groups,
                )?)
            }
            (None, None) => None,
            _ => {
                return Err(ModelError::InvalidShape(
                    "expert gate/up scale presence mismatch".into(),
                ));
            }
        };
        let gb = take_opt(store, keys, &format!("{src_gate}.biases"))?;
        let ub = take_opt(store, keys, &format!("{src_up}.biases"))?;
        let biases = match (gb, ub) {
            (Some(g), Some(u)) => {
                let bshape = g.shape();
                let groups = *bshape
                    .last()
                    .ok_or_else(|| ModelError::InvalidShape("bias missing cols".into()))?;
                Some(stack_interleaved(backend, &g, &u, experts, inter, groups)?)
            }
            (None, None) => None,
            _ => {
                return Err(ModelError::InvalidShape(
                    "expert gate/up bias presence mismatch".into(),
                ));
            }
        };
        let gate_gs = load_expert_global_scale(backend, store, keys, &src_gate)?;
        let up_gs = load_expert_global_scale(backend, store, keys, &src_up)?;
        let gs = match (gate_gs, up_gs) {
            (Some(g), Some(u)) => {
                if g.to_vec_f32()? != u.to_vec_f32()? {
                    return Err(ModelError::InvalidShape(
                        "expert gate/up outer scales differ".into(),
                    ));
                }
                Some(g)
            }
            (Some(g), None) | (None, Some(g)) => Some(g),
            (None, None) => None,
        };
        (weight, scales, biases, gs)
    };
    let sw = match scales {
        Some(scales) => {
            let (bits, group_size, mode) = infer_quant(&weight, &scales, in_features, true)?;
            SwitchLinearWeights::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            }
        }
        None => SwitchLinearWeights::Dense(weight),
    };
    Ok((sw, global_scale))
}

fn load_expert_global_scale(
    backend: &MlxBackend,
    store: &mut WeightStore,
    keys: &NormalizedKeys,
    prefix: &str,
) -> Result<Option<Tensor>, ModelError> {
    if let Some(gs) = take_opt(store, keys, &format!("{prefix}.global_scale"))? {
        return Ok(Some(gs));
    }
    if let Some(scale2) = take_opt(store, keys, &format!("{prefix}.weight_scale_2"))? {
        return Ok(Some(backend.scale(&scale2, 448.0 * 6.0)?));
    }
    let amax = take_opt(store, keys, &format!("{prefix}.amax"))?;
    let denom = take_opt(store, keys, &format!("{prefix}.denom"))?;
    match (amax, denom) {
        (Some(a), Some(d)) => {
            let factor = backend.div(
                &backend.tensor_from_f32(&[448.0 * 6.0], &TensorShape::new(vec![1]))?,
                &d,
            )?;
            let gs = backend.mul(&a, &factor)?;
            Ok(Some(gs))
        }
        (None, None) => Ok(None),
        _ => Err(ModelError::InvalidShape(format!(
            "{prefix}: incomplete amax/denominator pair"
        ))),
    }
}

pub(super) fn reshape_query(
    backend: &MlxBackend,
    tensor: &Tensor,
    queries: usize,
    hidden: usize,
) -> Result<Tensor, ModelError> {
    let q_i = i32::try_from(queries).map_err(|_| ModelError::InvalidShape("Q overflow".into()))?;
    let h_i = i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
    Ok(backend.reshape(tensor, &[q_i, h_i])?)
}

pub(super) fn slice_rows(
    backend: &MlxBackend,
    tensor: &Tensor,
    start: usize,
    end: usize,
) -> Result<Tensor, ModelError> {
    let shape = tensor.shape();
    let mut starts = vec![0_i32; shape.len()];
    let mut stops: Vec<i32> = shape
        .iter()
        .map(|&d| i32::try_from(d).map_err(|_| ModelError::InvalidShape("dim overflow".into())))
        .collect::<Result<_, _>>()?;
    starts[0] =
        i32::try_from(start).map_err(|_| ModelError::InvalidShape("row overflow".into()))?;
    stops[0] = i32::try_from(end).map_err(|_| ModelError::InvalidShape("row overflow".into()))?;
    Ok(backend.slice(tensor, &starts, &stops)?)
}

pub(super) fn load_message_queries(
    backend: &MlxBackend,
    store: &mut WeightStore,
    keys: &NormalizedKeys,
    config: &Inkling2LoopConfig,
) -> Result<HashMap<usize, Tensor>, ModelError> {
    let mut out = HashMap::new();
    let Some(loop_cfg) = &config.loop_config else {
        return Ok(out);
    };
    let core_count = loop_cfg.core_end - loop_cfg.core_start;
    let hidden = config.hidden_size;
    if let Some(all) = take_opt(store, keys, "model.message_queries")? {
        let rows = reshape_query(backend, &all, core_count * 4, hidden)?;
        for i in 0..core_count {
            let row = slice_rows(backend, &rows, i * 4, i * 4 + 4)?;
            out.insert(loop_cfg.core_start + i, row);
        }
        return Ok(out);
    }
    if let (Some(q), Some(kv)) = (
        take_opt(store, keys, "model.message_q_raw")?,
        take_opt(store, keys, "model.message_kv_raw")?,
    ) {
        let q = backend.reshape(
            &q,
            &[
                i32::try_from(core_count)
                    .map_err(|_| ModelError::InvalidShape("core overflow".into()))?,
                2,
                i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?,
            ],
        )?;
        let kv = backend.reshape(
            &kv,
            &[
                i32::try_from(core_count)
                    .map_err(|_| ModelError::InvalidShape("core overflow".into()))?,
                2,
                i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?,
            ],
        )?;
        let core_i = i32::try_from(core_count)
            .map_err(|_| ModelError::InvalidShape("core overflow".into()))?;
        let h_i =
            i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
        let q0 = backend.slice(&q, &[0, 0, 0], &[core_i, 1, h_i])?;
        let q1 = backend.slice(&q, &[0, 1, 0], &[core_i, 2, h_i])?;
        let all = backend.concat_many(&[q0, kv, q1], 1)?;
        for i in 0..core_count {
            let row = slice_rows(backend, &all, i, i + 1)?;
            let row = reshape_query(backend, &row, 4, hidden)?;
            out.insert(loop_cfg.core_start + i, row);
        }
        return Ok(out);
    }
    for idx in loop_cfg.core_start..loop_cfg.core_end {
        let key = format!("model.layers.{idx}.loop_message.query");
        let tensor = take_req(store, keys, &key)?;
        out.insert(idx, reshape_query(backend, &tensor, 4, hidden)?);
    }
    Ok(out)
}

fn load_controllers(
    backend: &MlxBackend,
    store: &mut WeightStore,
    keys: &NormalizedKeys,
    idx: usize,
    config: &Inkling2LoopConfig,
) -> Result<Option<[Inkling2MessageGateWeights; 4]>, ModelError> {
    let Some(loop_cfg) = &config.loop_config else {
        return Ok(None);
    };
    if idx < loop_cfg.core_start || idx >= loop_cfg.core_end {
        return Ok(None);
    }
    let names = ["q", "k", "v", "mlp"];
    let canonical = format!("model.layers.{idx}.q_message_gate.down_proj.weight");
    if keys.contains(&canonical) {
        let mut out = Vec::with_capacity(4);
        for name in names {
            let base = format!("model.layers.{idx}.{name}_message_gate");
            let down = take_req(store, keys, &format!("{base}.down_proj.weight"))?;
            let forget = take_req(store, keys, &format!("{base}.forget_gate_proj.weight"))?;
            let gain = take_req(store, keys, &format!("{base}.message_gate_proj.weight"))?;
            let fg = backend.concat2(&gain, &forget, 0)?;
            let bf16_ref = backend.zeros_bf16(&[1])?;
            let fg_bf16 = backend.cast_like(&fg, &bf16_ref)?;
            out.push(Inkling2MessageGateWeights { down, fg, fg_bf16 });
        }
        let arr: [Inkling2MessageGateWeights; 4] = out
            .try_into()
            .map_err(|_| ModelError::InvalidShape("controller count".into()))?;
        return Ok(Some(arr));
    }
    let down_key = format!("model.layers.{idx}.loop_down");
    let gf_key = format!("model.layers.{idx}.loop_gain_forget");
    if keys.contains(&down_key) && keys.contains(&gf_key) {
        let loop_down = take_req(store, keys, &down_key)?;
        let gf = take_req(store, keys, &gf_key)?;
        let hidden = i32::try_from(config.hidden_size)
            .map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
        let rank = i32::try_from(loop_cfg.gate_rank)
            .map_err(|_| ModelError::InvalidShape("rank overflow".into()))?;
        let bf16_ref = backend.zeros_bf16(&[1])?;
        let mut out = Vec::with_capacity(4);
        for n in 0..4 {
            let dn = slice_rows(backend, &loop_down, n, n + 1)?;
            let dn = backend.squeeze(&dn, 0)?; // [2, H, rank]
            let half0 = backend.slice(&dn, &[0, 0, 0], &[1, hidden, rank])?;
            let half1 = backend.slice(&dn, &[1, 0, 0], &[2, hidden, rank])?;
            let half0 = backend.squeeze(&half0, 0)?;
            let half1 = backend.squeeze(&half1, 0)?;
            let half0 = backend.transpose(&half0, &[1, 0])?; // [rank, H]
            let half1 = backend.transpose(&half1, &[1, 0])?;
            let down_f = backend.concat2(&half0, &half1, 1)?; // [rank, 2H]
            let down = backend.cast_like(&down_f, &bf16_ref)?;
            let gn = slice_rows(backend, &gf, n, n + 1)?;
            let gn = backend.squeeze(&gn, 0)?; // [rank, 2H]
            let gain_t = backend.slice(&gn, &[0, 0], &[rank, hidden])?;
            let forget_t = backend.slice(&gn, &[0, hidden], &[rank, 2 * hidden])?;
            let gain = backend.transpose(&gain_t, &[1, 0])?; // [H, rank]
            let forget = backend.transpose(&forget_t, &[1, 0])?;
            let fg = backend.concat2(&gain, &forget, 0)?; // [2H, rank]
            let fg_bf16 = backend.cast_like(&fg, &bf16_ref)?;
            out.push(Inkling2MessageGateWeights { down, fg, fg_bf16 });
        }
        let arr: [Inkling2MessageGateWeights; 4] = out
            .try_into()
            .map_err(|_| ModelError::InvalidShape("controller count".into()))?;
        return Ok(Some(arr));
    }
    Ok(None)
}

#[allow(clippy::too_many_lines)]
pub(super) fn load_layer(
    backend: &MlxBackend,
    store: &mut WeightStore,
    keys: &NormalizedKeys,
    config: &Inkling2LoopConfig,
    quant: &QuantizationMap,
    idx: usize,
    message_queries: &HashMap<usize, Tensor>,
) -> Result<Inkling2LayerWeights, ModelError> {
    let prefix = format!("model.layers.{idx}.");
    let sliding = config.layer_is_sliding(idx);
    let hidden = config.hidden_size;
    let kernel = config.sconv_kernel_size;
    let (n_heads, n_kv, head_dim, window, rel_extent) = if sliding {
        (
            config.swa_num_attention_heads,
            config.swa_num_key_value_heads,
            config.swa_head_dim,
            config.sliding_window_size,
            config.sliding_window_size,
        )
    } else {
        (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            0,
            config.rel_extent,
        )
    };
    let dq = n_heads * head_dim;
    let dkv = n_kv * head_dim;
    let dr = n_heads * config.d_rel;
    let runtime_fused = keys.layout == InklingLayout::Runtime;

    let (in_proj, q_proj, k_proj, v_proj, tail_proj) =
        if sliding && runtime_fused && keys.contains(&format!("{prefix}attn.in_proj.weight")) {
            let fused = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.in_proj"),
                hidden,
                quant,
            )?;
            let q = slice_linear_rows(backend, &fused, 0, dq)?;
            let k = slice_linear_rows(backend, &fused, dq, dq + dkv)?;
            let v = slice_linear_rows(backend, &fused, dq + dkv, dq + 2 * dkv)?;
            let tail = slice_linear_rows(
                backend,
                &fused,
                dq + 2 * dkv,
                dq + 2 * dkv + dr + dq + n_heads,
            )?;
            (Some(fused), q, k, v, Some(tail))
        } else if sliding {
            let q = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.q_proj"),
                hidden,
                quant,
            )?;
            let k = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.k_proj"),
                hidden,
                quant,
            )?;
            let v = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.v_proj"),
                hidden,
                quant,
            )?;
            let r = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.r_proj"),
                hidden,
                quant,
            )?;
            let gate = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.gate_proj"),
                hidden,
                quant,
            )?;
            let sink = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.sink_proj"),
                hidden,
                quant,
            )?;
            // The separate projections are views of the fused rows, not second copies.
            let fused = concat_linear_rows(backend, &[q, k, v, r, gate, sink])?;
            let rows = |start, end| slice_linear_rows(backend, &fused, start, end);
            let q = rows(0, dq)?;
            let k = rows(dq, dq + dkv)?;
            let v = rows(dq + dkv, dq + 2 * dkv)?;
            let tail = rows(dq + 2 * dkv, dq + 2 * dkv + dr + dq + n_heads)?;
            (Some(fused), q, k, v, Some(tail))
        } else if runtime_fused && keys.contains(&format!("{prefix}attn.q_proj.weight")) {
            let qf = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.q_proj"),
                hidden,
                quant,
            )?;
            let kf = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.k_proj"),
                hidden,
                quant,
            )?;
            let vf = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.v_proj"),
                hidden,
                quant,
            )?;
            (None, qf, kf, vf, None)
        } else {
            let q = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.q_proj"),
                hidden,
                quant,
            )?;
            let k = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.k_proj"),
                hidden,
                quant,
            )?;
            let v = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.v_proj"),
                hidden,
                quant,
            )?;
            let r = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.r_proj"),
                hidden,
                quant,
            )?;
            let gate = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.gate_proj"),
                hidden,
                quant,
            )?;
            let sink = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.sink_proj"),
                hidden,
                quant,
            )?;
            let kc = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.k_conv_proj"),
                hidden,
                quant,
            )?;
            let vc = load_linear(
                backend,
                store,
                keys,
                &format!("{prefix}attn.v_conv_proj"),
                hidden,
                quant,
            )?;
            let qf = concat_linear_rows(backend, &[q, r, gate, sink])?;
            let kf = concat_linear_rows(backend, &[k, kc])?;
            let vf = concat_linear_rows(backend, &[v, vc])?;
            (None, qf, kf, vf, None)
        };
    let o_proj = load_linear(
        backend,
        store,
        keys,
        &format!("{prefix}attn.o_proj"),
        dq,
        quant,
    )?;
    let q_scale = take_req(store, keys, &format!("{prefix}attn.q_scale"))?;
    let r_scale = take_req(store, keys, &format!("{prefix}attn.r_scale"))?;
    let rel_proj = take_req(store, keys, &format!("{prefix}attn.rel_proj"))?;
    let (k_conv, v_conv, k_static, v_static) = if sliding {
        let kc = take_req(store, keys, &format!("{prefix}attn.k_conv"))?;
        let vc = take_req(store, keys, &format!("{prefix}attn.v_conv"))?;
        (
            Some(normalize_conv_weight(backend, &kc, dkv, kernel)?),
            Some(normalize_conv_weight(backend, &vc, dkv, kernel)?),
            None,
            None,
        )
    } else {
        let ks = take_req(store, keys, &format!("{prefix}attn.k_static"))?;
        let vs = take_req(store, keys, &format!("{prefix}attn.v_static"))?;
        (
            None,
            None,
            Some(normalize_static(backend, &ks, kernel, dkv)?),
            Some(normalize_static(backend, &vs, kernel, dkv)?),
        )
    };
    let attn = Inkling2AttentionWeights {
        is_sliding: sliding,
        n_heads,
        n_kv,
        head_dim,
        window,
        rel_extent,
        d_rel: config.d_rel,
        in_proj,
        q_proj,
        k_proj,
        v_proj,
        tail_proj,
        o_proj,
        q_scale,
        r_scale,
        rel_proj,
        k_conv,
        v_conv,
        k_static,
        v_static,
    };
    let input_norm = if sliding {
        Some(take_req(
            store,
            keys,
            &format!("{prefix}input_layernorm.weight"),
        )?)
    } else {
        None
    };
    let (q_input_norm, k_input_norm, v_input_norm) = if sliding {
        (None, None, None)
    } else {
        (
            Some(take_req(
                store,
                keys,
                &format!("{prefix}q_input_layernorm.weight"),
            )?),
            Some(take_req(
                store,
                keys,
                &format!("{prefix}k_input_layernorm.weight"),
            )?),
            Some(take_req(
                store,
                keys,
                &format!("{prefix}v_input_layernorm.weight"),
            )?),
        )
    };
    let post_attention_norm = take_req(
        store,
        keys,
        &format!("{prefix}post_attention_layernorm.weight"),
    )?;
    let attn_conv = normalize_conv_weight(
        backend,
        &take_req(store, keys, &format!("{prefix}attn_conv"))?,
        hidden,
        kernel,
    )?;
    let mlp_conv = normalize_conv_weight(
        backend,
        &take_req(store, keys, &format!("{prefix}mlp_conv"))?,
        hidden,
        kernel,
    )?;
    let router_weight = take_req(store, keys, &format!("{prefix}mlp.gate.weight"))?;
    let router_bias = take_req(
        store,
        keys,
        &format!("{prefix}mlp.gate.e_score_correction_bias"),
    )?;
    let (gate_up, gate_up_global_scale) = combine_expert_parts(
        backend,
        store,
        keys,
        config,
        &prefix,
        "gate_up_proj",
        hidden,
        config.intermediate_size,
    )?;
    let (down, down_global_scale) = combine_expert_parts(
        backend,
        store,
        keys,
        config,
        &prefix,
        "down_proj",
        config.intermediate_size,
        hidden,
    )?;
    let mlp = Inkling2MoeWeights {
        router_weight,
        router_bias,
        gate_up,
        down,
        gate_up_global_scale,
        down_global_scale,
        top_k: config.num_experts_per_tok,
        route_scale: config.route_scale,
        gate_cap: config.mlp_gate_softcap,
        up_cap: config.mlp_up_softcap,
    };
    let attn_input_query = if idx == 0 {
        None
    } else {
        let q = take_req(store, keys, &format!("{prefix}attn_input.query"))?;
        Some(reshape_query(
            backend,
            &q,
            if sliding { 1 } else { 3 },
            hidden,
        )?)
    };
    let mlp_input_query = {
        let q = take_req(store, keys, &format!("{prefix}mlp_input.query"))?;
        reshape_query(backend, &q, 1, hidden)?
    };
    let loop_message_query = message_queries.get(&idx).cloned();
    let controllers = load_controllers(backend, store, keys, idx, config)?;
    let (controller_down3, controller_fg3, controller_norms3) =
        if let Some(ctrls) = controllers.as_ref() {
            let rank = config.loop_config.as_ref().map_or(0, |l| l.gate_rank);
            let r_i = i32::try_from(rank)
                .map_err(|_| ModelError::InvalidShape("rank overflow".into()))?;
            let h_i =
                i32::try_from(hidden).map_err(|_| ModelError::InvalidShape("H overflow".into()))?;
            let hidden2_i = i32::try_from(hidden.saturating_mul(2))
                .map_err(|_| ModelError::InvalidShape("2H overflow".into()))?;
            let down_flat = backend.concat_many(
                &[
                    ctrls[0].down.clone(),
                    ctrls[1].down.clone(),
                    ctrls[2].down.clone(),
                ],
                0,
            )?;
            let down3 = backend.reshape(&down_flat, &[3, r_i, hidden2_i])?;
            let fg_flat = backend.concat_many(
                &[
                    ctrls[0].fg_bf16.clone(),
                    ctrls[1].fg_bf16.clone(),
                    ctrls[2].fg_bf16.clone(),
                ],
                0,
            )?;
            let fg3 = backend.reshape(&fg_flat, &[3, hidden2_i, r_i])?;
            let (qn, kn, vn) = if sliding {
                let n = input_norm
                    .as_ref()
                    .ok_or_else(|| ModelError::MissingWeight("input_layernorm".into()))?;
                (n, n, n)
            } else {
                (
                    q_input_norm
                        .as_ref()
                        .ok_or_else(|| ModelError::MissingWeight("q_input_layernorm".into()))?,
                    k_input_norm
                        .as_ref()
                        .ok_or_else(|| ModelError::MissingWeight("k_input_layernorm".into()))?,
                    v_input_norm
                        .as_ref()
                        .ok_or_else(|| ModelError::MissingWeight("v_input_layernorm".into()))?,
                )
            };
            let norms_flat = backend.concat_many(&[qn.clone(), kn.clone(), vn.clone()], 0)?;
            let norms3 = backend.reshape(&norms_flat, &[3, h_i])?;
            (Some(down3), Some(fg3), Some(norms3))
        } else {
            (None, None, None)
        };
    Ok(Inkling2LayerWeights {
        index: idx,
        is_sliding: sliding,
        is_block_boundary: idx.is_multiple_of(config.n_layers_per_attn_res_block),
        attn_input_query,
        mlp_input_query,
        loop_message_query,
        attn,
        mlp,
        input_norm,
        q_input_norm,
        k_input_norm,
        v_input_norm,
        post_attention_norm,
        attn_conv,
        mlp_conv,
        controllers,
        controller_down3,
        controller_fg3,
        controller_norms3,
    })
}
