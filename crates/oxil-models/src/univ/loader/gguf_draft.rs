use std::path::Path;

use crate::gguf::{GgmlType, GgufCatalog, GgufFile, GgufValue, GgufValueType};
use crate::univ::spec::UnivFamily;

use super::{
    ModelError, UnivBufDesc, UnivDFlashDesc, UnivDFlashLayerDesc, UnivLinearDesc, UniversalConfig,
    gguf::location,
};

fn config(file: &GgufFile, target: &UniversalConfig) -> Result<UnivDFlashDesc, ModelError> {
    let meta = &file.metadata;
    let invalid = |key: &str| {
        ModelError::InvalidShape(format!("missing or incompatible Glimmer drafter {key}"))
    };
    if file.architecture() != Some("dflash") || target.family != UnivFamily::MuseGlimmer {
        return Err(ModelError::UnsupportedFormat(
            "expected a dflash GGUF companion for Muse Glimmer".into(),
        ));
    }
    let number = |key: &str| {
        meta.get(key)
            .and_then(GgufValue::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| invalid(key))
    };
    let required = |key: &str, expected: u32| {
        let value = number(key)?;
        if value != expected {
            return Err(invalid(key));
        }
        Ok(value)
    };
    let positive = |key: &str| {
        meta.get(key)
            .and_then(GgufValue::as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| invalid(key))
    };
    let vocab = match meta.get("tokenizer.ggml.tokens") {
        Some(GgufValue::LazyArray {
            elem_type: GgufValueType::String,
            count,
            ..
        }) => *count,
        _ => return Err(invalid("tokenizer.ggml.tokens")),
    };
    let mask_token_id = required("tokenizer.ggml.mask_token_id", 201_818)?;
    let hidden_size = required("dflash.embedding_length", 6656)?;
    if hidden_size as usize != target.hidden_size
        || vocab != target.vocab_size
        || mask_token_id as usize >= vocab
        || target.num_layers != 52
    {
        return Err(invalid("target dimensions or mask token"));
    }
    let mut target_layer_ids = meta
        .get("dflash.target_layers")
        .and_then(GgufValue::as_u32_vec)
        .filter(|ids| ids.as_slice() == [2, 14, 26, 38, 50])
        .ok_or_else(|| invalid("dflash.target_layers"))?;
    // GGUF counts the input embedding as hidden state 0; Metal taps zero-based block outputs.
    for id in &mut target_layer_ids {
        *id -= 1;
    }
    let num_layers = required("dflash.block_count", 5)?;
    let max_ctx = required("dflash.attention.sliding_window", 2048)?;
    if number("dflash.context_length")? < max_ctx
        || meta
            .get("dflash.attention.causal")
            .and_then(GgufValue::as_bool)
            != Some(false)
        || !matches!(
            meta.get("dflash.attention.sliding_window_pattern"),
            Some(GgufValue::Array(pattern)) if pattern.len() == num_layers as usize
                && pattern.iter().all(|v| v.as_bool() == Some(true))
        )
    {
        return Err(invalid("noncausal sliding attention"));
    }
    let head_dim = required("dflash.attention.key_length", 128)?;
    required("dflash.attention.value_length", head_dim)?;
    Ok(UnivDFlashDesc {
        enabled: true,
        num_layers,
        n_q: required("dflash.attention.head_count", 32)?,
        n_kv: required("dflash.attention.head_count_kv", 8)?,
        head_dim,
        hidden_size,
        inter_size: required("dflash.feed_forward_length", 19968)?,
        block_size: required("dflash.block_size", 16)?,
        mask_token_id,
        max_ctx,
        conv_taps: required("dflash.conv_kernel_size", 2)?,
        conv_group_size: required("dflash.conv_group_size", 16)?,
        rope_theta: positive("dflash.rope.freq_base")?,
        rms_eps: positive("dflash.attention.layer_norm_rms_epsilon")?,
        target_layer_ids,
        selector_rank: required("dflash.selector_rank", 256)?,
        selector_top_k: required("dflash.selector_top_k", 16)?,
        ..Default::default()
    })
}

struct Draft<'a> {
    catalog: &'a GgufCatalog,
    base: u32,
}

impl Draft<'_> {
    fn tensor(&self, key: &str, shape: &[usize], ty: GgmlType) -> Result<(u32, u64), ModelError> {
        let loc = self.catalog.require(key)?;
        if loc.info.ggml_type != ty {
            return Err(ModelError::UnsupportedFormat(format!(
                "{key}: expected {}, got {}",
                ty.name(),
                loc.info.ggml_type.name()
            )));
        }
        let alignment = self.catalog.shards[loc.shard_idx].alignment;
        let (shard, off) = location(loc, alignment, shape)?;
        let shard = self
            .base
            .checked_add(shard)
            .ok_or_else(|| ModelError::InvalidShape("GGUF draft shard index overflow".into()))?;
        Ok((shard, off))
    }

    fn buf(&self, key: &str, shape: &[usize], ty: GgmlType) -> Result<UnivBufDesc, ModelError> {
        let (shard, off) = self.tensor(key, shape, ty)?;
        Ok(UnivBufDesc {
            shard,
            off,
            is_f32: ty == GgmlType::F32,
            is_f16: false,
            present: true,
        })
    }

    fn linear(
        &self,
        key: &str,
        rows: u32,
        cols: u32,
        ty: GgmlType,
    ) -> Result<UnivLinearDesc, ModelError> {
        let (w_shard, w_off) = self.tensor(key, &[rows as usize, cols as usize], ty)?;
        Ok(UnivLinearDesc {
            w_shard,
            w_off,
            rows,
            cols,
            ggml_type: if ty == GgmlType::Bf16 { 0 } else { ty.as_u32() },
            present: true,
            ..Default::default()
        })
    }
}

pub(super) fn weights(
    shard_paths: &mut Vec<String>,
    path: &Path,
    target: &UniversalConfig,
) -> Result<UnivDFlashDesc, ModelError> {
    use GgmlType::{Bf16, F32, Q4K};

    let catalog = GgufCatalog::open(path)?;
    let mut df = config(catalog.primary(), target)?;
    let draft = Draft {
        catalog: &catalog,
        base: u32::try_from(shard_paths.len())
            .map_err(|_| ModelError::InvalidShape("too many target shards".into()))?,
    };
    let h = df.hidden_size;
    let inter = df.inter_size;
    let q = df.n_q * df.head_dim;
    let kv = df.n_kv * df.head_dim;
    let conv_out = 2 * df.conv_taps * (h / df.conv_group_size);
    let conv_shape = [2, df.conv_taps as usize, h as usize];
    let cb_shape = [target.vocab_size, df.selector_rank as usize];
    let taps = u32::try_from(df.target_layer_ids.len())
        .map_err(|_| ModelError::InvalidShape("too many target taps".into()))?;
    df.fc = draft.linear("fc.weight", h, taps * h, Q4K)?;
    df.hidden_norm = draft.buf("enc.output_norm.weight", &[h as usize], F32)?;
    df.final_norm = draft.buf("output_norm.weight", &[h as usize], F32)?;
    df.selector_hidden_proj = draft.linear("selector_hidden.weight", df.selector_rank, h, Bf16)?;
    df.selector_pred_cb = draft.buf("selector_predecessor.weight", &cb_shape, Bf16)?;
    df.selector_succ_cb = draft.buf("selector_successor.weight", &cb_shape, Bf16)?;
    for i in 0..df.num_layers {
        let name = |stem: &str| format!("blk.{i}.{stem}.weight");
        df.layers.push(UnivDFlashLayerDesc {
            input_norm: draft.buf(&name("attn_norm"), &[h as usize], F32)?,
            post_attn_norm: draft.buf(&name("ffn_norm"), &[h as usize], F32)?,
            q_proj: draft.linear(&name("attn_q"), q, h, Q4K)?,
            k_proj: draft.linear(&name("attn_k"), kv, h, Q4K)?,
            v_proj: draft.linear(&name("attn_v"), kv, h, Q4K)?,
            o_proj: draft.linear(&name("attn_output"), h, q, Q4K)?,
            q_norm: draft.buf(&name("attn_q_norm"), &[df.head_dim as usize], F32)?,
            k_norm: draft.buf(&name("attn_k_norm"), &[df.head_dim as usize], F32)?,
            gate_proj: draft.linear(&name("ffn_gate"), inter, h, Q4K)?,
            up_proj: draft.linear(&name("ffn_up"), inter, h, Q4K)?,
            down_proj: draft.linear(&name("ffn_down"), h, inter, Q4K)?,
            attn_conv_base: draft.buf(&format!("blk.{i}.attn_conv_base"), &conv_shape, F32)?,
            attn_conv_proj: draft.linear(&name("attn_conv_proj"), conv_out, h, Bf16)?,
            mlp_conv_base: draft.buf(&format!("blk.{i}.ffn_conv_base"), &conv_shape, F32)?,
            mlp_conv_proj: draft.linear(&name("ffn_conv_proj"), conv_out, h, Bf16)?,
        });
    }
    shard_paths.extend(catalog.shard_paths.iter().map(|p| p.display().to_string()));
    Ok(df)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_local_dflash_gguf_after_target_shards_if_present() -> Result<(), ModelError> {
        let Some(home) = std::env::var_os("HOME") else {
            return Ok(());
        };
        let models = Path::new(&home).join("models");
        let target = models.join("Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf");
        let draft = models.join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
        if target.is_file() && draft.is_file() {
            let mut cfg = UniversalConfig::from_dir(&target)?;
            let mut paths = vec![target.display().to_string()];
            let df = super::super::build_dflash_desc(&mut paths, &draft, &cfg)?;
            assert_eq!(paths.len(), 2);
            assert_eq!(df.mask_token_id, 201_818);
            assert_eq!(df.target_layer_ids, [1, 13, 25, 37, 49]);
            assert_eq!((df.fc.w_shard, df.fc.cols, df.fc.ggml_type), (1, 33280, 12));
            assert_eq!(df.selector_pred_cb.shard, 1);
            assert!(!df.selector_pred_cb.is_f32 && !df.selector_pred_cb.is_f16);
            assert_eq!(df.layers.len(), 5);
            for layer in df.layers {
                assert!(layer.attn_conv_base.is_f32 && layer.mlp_conv_base.is_f32);
                assert_eq!(layer.attn_conv_proj.ggml_type, 0);
                assert_eq!(layer.q_proj.ggml_type, 12);
                assert_eq!(layer.q_norm.shard, 1);
            }
            cfg.vocab_size -= 1;
            assert!(weights(&mut paths, &draft, &cfg).is_err());
            assert_eq!(paths.len(), 2);
        }
        Ok(())
    }
}
