use std::path::Path;

use oxil_metal::univ::{UnivBufDesc, UnivLayerDesc, UnivLinearDesc};

use super::{ModelError, TargetWeights, UniversalConfig};
use crate::gguf::{GgmlType, GgufCatalog, GgufTensorLoc};
use crate::univ::spec::UnivFamily;

fn dimension(n: usize) -> Result<u32, ModelError> {
    u32::try_from(n)
        .ok()
        .filter(|&d| d != 0)
        .ok_or_else(|| ModelError::InvalidShape(format!("invalid GGUF dimension {n}")))
}

pub(super) fn location(
    loc: &GgufTensorLoc,
    alignment: usize,
    shape: &[usize],
) -> Result<(u32, u64), ModelError> {
    let info = &loc.info;
    // GgufFile checks block geometry and the full payload range against the mmap.
    if info.row_major_shape() != shape || !info.file_offset.is_multiple_of(alignment.max(4)) {
        return Err(ModelError::InvalidShape(format!(
            "{}: expected shape {shape:?} and aligned offset, got {:?} at {}",
            info.name,
            info.row_major_shape(),
            info.file_offset
        )));
    }
    let shard = u32::try_from(loc.shard_idx)
        .map_err(|_| ModelError::InvalidShape("GGUF shard index overflow".into()))?;
    Ok((shard, info.file_offset as u64))
}

fn linear(
    loc: &GgufTensorLoc,
    alignment: usize,
    rows: usize,
    cols: usize,
) -> Result<UnivLinearDesc, ModelError> {
    let (w_shard, w_off) = location(loc, alignment, &[rows, cols])?;
    let ty = loc.info.ggml_type;
    if !matches!(
        ty,
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq3S | GgmlType::Iq4Xs
    ) {
        return Err(ModelError::UnsupportedFormat(format!(
            "{}: unsupported Universal GGUF matrix type {}",
            loc.info.name,
            ty.name()
        )));
    }
    Ok(UnivLinearDesc {
        w_shard,
        w_off,
        rows: dimension(rows)?,
        cols: dimension(cols)?,
        ggml_type: ty.as_u32(),
        bits: 0,
        gs: 0,
        present: true,
        ..Default::default()
    })
}

fn norm(loc: &GgufTensorLoc, alignment: usize, width: usize) -> Result<UnivBufDesc, ModelError> {
    let (shard, off) = location(loc, alignment, &[width])?;
    if loc.info.ggml_type != GgmlType::F32 {
        return Err(ModelError::UnsupportedFormat(format!(
            "{}: expected F32 GGUF norm, got {}",
            loc.info.name,
            loc.info.ggml_type.name()
        )));
    }
    Ok(UnivBufDesc {
        shard,
        off,
        is_f32: true,
        is_f16: false,
        present: true,
    })
}

pub(super) fn weights(path: &Path, cfg: &UniversalConfig) -> Result<TargetWeights, ModelError> {
    let catalog = GgufCatalog::open(path)?;
    if catalog.architecture() != Some("muse-glimmer") || cfg.family != UnivFamily::MuseGlimmer {
        return Err(ModelError::UnsupportedFormat(
            "Universal GGUF requires muse-glimmer".into(),
        ));
    }
    dimension(cfg.num_layers)?;
    if cfg.layer_schedule.len() != cfg.num_layers {
        return Err(ModelError::InvalidShape(
            "GGUF layer schedule mismatch".into(),
        ));
    }
    let head_width = |heads: usize| {
        heads.checked_mul(cfg.head_dim).ok_or_else(|| {
            ModelError::InvalidShape("GGUF attention projection width overflow".into())
        })
    };
    let q = head_width(cfg.num_heads)?;
    let kv = head_width(cfg.num_kv_heads)?;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let matrix = |name: &str, rows, cols| {
        let loc = catalog.require(name)?;
        linear(loc, catalog.shards[loc.shard_idx].alignment, rows, cols)
    };
    let vector = |name: &str, width| {
        let loc = catalog.require(name)?;
        norm(loc, catalog.shards[loc.shard_idx].alignment, width)
    };
    let embed_tokens = matrix("token_embd.weight", cfg.vocab_size, h)?;
    let lm_head = matrix("output.weight", cfg.vocab_size, h)?;
    let final_norm = vector("output_norm.weight", h)?;
    if cfg.qk_norm_mode != 1 || cfg.qk_scale_factor.to_bits() != 3.87_f32.to_bits() {
        return Err(ModelError::UnsupportedFormat(
            "Glimmer GGUF requires weightless QK normalization with Q scale 3.87".into(),
        ));
    }
    let mut layers = Vec::with_capacity(cfg.num_layers);
    for (i, sched) in cfg.layer_schedule.iter().enumerate() {
        let name = |stem: &str| format!("blk.{i}.{stem}.weight");
        for (key, scale) in [
            (name("attn_q_norm"), cfg.qk_scale_factor),
            (name("attn_k_norm"), 1.0),
        ] {
            if catalog.get(&key).is_some() {
                vector(&key, cfg.head_dim)?;
                if !catalog
                    .tensor_bytes(&key)?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|bytes| *bytes == scale.to_le_bytes())
                {
                    return Err(ModelError::UnsupportedFormat(format!(
                        "{key}: expected constant F32 scale {scale}"
                    )));
                }
            }
        }
        layers.push(UnivLayerDesc {
            input_norm: vector(&name("attn_norm"), h)?,
            post_attn_norm: vector(&name("post_attention_norm"), h)?,
            pre_ffn_norm: vector(&name("ffn_norm"), h)?,
            post_ffn_norm: vector(&name("post_ffw_norm"), h)?,
            q_proj: matrix(&name("attn_q"), q, h)?,
            k_proj: matrix(&name("attn_k"), kv, h)?,
            v_proj: matrix(&name("attn_v"), kv, h)?,
            o_proj: matrix(&name("attn_output"), h, q)?,
            attn_gate_proj: matrix(&name("attn_gate"), q, h)?,
            q_norm: UnivBufDesc::default(),
            k_norm: UnivBufDesc::default(),
            gate_proj: matrix(&name("ffn_gate"), inter, h)?,
            up_proj: matrix(&name("ffn_up"), inter, h)?,
            down_proj: matrix(&name("ffn_down"), h, inter)?,
            rope_theta: sched.rope_theta,
            sliding_window: sched.sliding_window,
            is_sliding: sched.is_sliding,
            has_rope: sched.has_rope,
        });
    }
    Ok(TargetWeights {
        shard_paths: catalog
            .shard_paths
            .iter()
            .map(|p| p.display().to_string())
            .collect(),
        embed_tokens,
        lm_head,
        final_norm,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufTensorInfo;

    #[test]
    fn maps_padded_ggml_dimensions_and_preserves_absolute_offsets() -> Result<(), ModelError> {
        let mut loc = GgufTensorLoc {
            shard_idx: 2,
            info: GgufTensorInfo {
                name: "blk.0.attn_q.weight".into(),
                ggml_dims: vec![6656, 4096, 1, 1],
                ggml_type: GgmlType::Q5K,
                file_offset: 1 << 33,
                byte_len: GgmlType::Q5K.row_bytes(6656)? * 4096,
            },
        };
        let desc = linear(&loc, 32, 4096, 6656)?;
        assert_eq!((desc.w_shard, desc.w_off), (2, 1 << 33));
        assert_eq!((desc.rows, desc.cols, desc.ggml_type), (4096, 6656, 13));
        assert_eq!(desc.bits, 0);
        assert!(linear(&loc, 32, 6656, 4096).is_err());
        loc.info.file_offset += 4;
        assert!(linear(&loc, 32, 4096, 6656).is_err());
        loc.info.file_offset -= 4;
        loc.info.ggml_type = GgmlType::F32;
        assert!(linear(&loc, 32, 4096, 6656).is_err());
        loc.info.ggml_dims = vec![6656, 1, 1, 1];
        loc.info.byte_len = 6656 * 4;
        assert!(norm(&loc, 32, 6656)?.is_f32);
        assert!(norm(&loc, 32, 128).is_err());
        loc.info.ggml_type = GgmlType::Q4K;
        assert!(norm(&loc, 32, 6656).is_err());
        Ok(())
    }

    #[test]
    fn maps_local_glimmer_gguf_if_present() -> Result<(), ModelError> {
        let Some(home) = std::env::var_os("HOME") else {
            return Ok(());
        };
        let path = Path::new(&home).join("models/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf");
        if path.is_file() {
            let cfg = UniversalConfig::from_dir(&path)?;
            let desc = super::super::build_univ_init_desc(&path, &cfg, None, 1)?;
            assert_eq!(desc.layers.len(), 52);
            assert_eq!(desc.embed_tokens.ggml_type, 23);
            assert_eq!(desc.lm_head.ggml_type, 12);
            assert!(desc.final_norm.is_f32);
            assert!(!desc.layer_norms_zero_centered);
            let catalog = GgufCatalog::open(&path)?;
            for (i, layer) in desc.layers.iter().enumerate() {
                assert!(!layer.q_norm.present && !layer.k_norm.present);
                for (name, proj) in [("q", layer.q_proj), ("k", layer.k_proj)] {
                    let loc = catalog.require(&format!("blk.{i}.attn_{name}.weight"))?;
                    assert_eq!(proj.w_off, loc.info.file_offset as u64);
                    assert_eq!(proj.ggml_type, loc.info.ggml_type.as_u32());
                }
            }
        }
        Ok(())
    }
}
