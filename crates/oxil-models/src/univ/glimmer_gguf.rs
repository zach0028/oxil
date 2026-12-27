//! Muse Glimmer 30B configuration embedded in GGUF checkpoints.

use std::path::{Path, PathBuf};

use super::{UnivFamily, UnivLayerSchedule, UniversalConfig};
use crate::ModelError;
use crate::gguf::{GgufFile, GgufValue, resolve_gguf_shards};

/// Resolve the primary Glimmer file, preserving the user's symlink and its `.gguf` suffix.
#[must_use]
pub fn model_path(path: &Path) -> Option<PathBuf> {
    if path.join("config.json").is_file() {
        return None;
    }
    let primary = resolve_gguf_shards(path).ok()?.into_iter().next()?;
    let file = GgufFile::open(&primary).ok()?;
    (file.architecture() == Some("muse-glimmer")).then_some(primary)
}

fn invalid(key: &str) -> ModelError {
    ModelError::InvalidShape(format!("missing or invalid Glimmer GGUF metadata: {key}"))
}

fn schedule(
    pattern: &GgufValue,
    window: u32,
    theta: f32,
) -> Result<Vec<UnivLayerSchedule>, ModelError> {
    let GgufValue::Array(flags) = pattern else {
        return Err(invalid("attention.sliding_window_pattern"));
    };
    if flags.len() != 52 || window == 0 || !theta.is_finite() || theta <= 0.0 {
        return Err(invalid("sliding attention geometry"));
    }
    flags
        .iter()
        .map(|flag| {
            let local = flag
                .as_bool()
                .ok_or_else(|| invalid("attention.sliding_window_pattern"))?;
            Ok(UnivLayerSchedule {
                rope_theta: if local { theta } else { 0.0 },
                sliding_window: if local { window } else { 0 },
                is_sliding: local,
                has_rope: local,
            })
        })
        .collect()
}

pub(super) fn load(path: &Path) -> Result<UniversalConfig, ModelError> {
    let file = GgufFile::open(path)?;
    let meta = &file.metadata;
    let uint = |key: &str| {
        meta.get(key)
            .and_then(GgufValue::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| invalid(key))
    };
    let float = |key: &str| {
        meta.get(key)
            .and_then(GgufValue::as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| invalid(key))
    };
    for (key, expected) in [
        ("muse-glimmer.block_count", 52),
        ("muse-glimmer.embedding_length", 6656),
        ("muse-glimmer.feed_forward_length", 19968),
        ("muse-glimmer.attention.head_count", 32),
        ("muse-glimmer.attention.head_count_kv", 2),
        ("muse-glimmer.attention.key_length", 128),
        ("muse-glimmer.attention.value_length", 128),
    ] {
        if uint(key)? != expected {
            return Err(invalid(key));
        }
    }
    let pattern = "muse-glimmer.attention.sliding_window_pattern";
    let window = uint("muse-glimmer.attention.sliding_window")?;
    let context = uint("muse-glimmer.context_length")?;
    if !(1..=1_048_576).contains(&context) || window > context {
        return Err(invalid("context_length"));
    }
    let layer_schedule = schedule(
        meta.get(pattern).ok_or_else(|| invalid(pattern))?,
        window,
        float("muse-glimmer.rope.freq_base")?,
    )?;
    let vocab_size = match meta.get("tokenizer.ggml.tokens") {
        Some(GgufValue::LazyArray { count: 202_048, .. }) => 202_048,
        _ => return Err(invalid("tokenizer.ggml.tokens")),
    };
    Ok(UniversalConfig {
        model_id: path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        family: UnivFamily::MuseGlimmer,
        hidden_size: 6656,
        intermediate_size: 19968,
        vocab_size,
        num_layers: layer_schedule.len(),
        num_heads: 32,
        num_kv_heads: 2,
        head_dim: 128,
        max_position_embeddings: context as usize,
        rms_norm_eps: float("muse-glimmer.attention.layer_norm_rms_epsilon")?,
        post_norm_eps: 1e-8,
        attn_scale: 1.0 / 128_f32.sqrt(),
        qk_scale_factor: 3.87,
        embed_scale: 1.0,
        output_multiplier: float("muse-glimmer.logit_scale")?,
        final_logit_softcap: float("muse-glimmer.final_logit_softcapping")?,
        norm_embed_weightless: true,
        // GGUF stores the effective layer scale, whereas HF stores its offset from one.
        layer_norms_zero_centered: false,
        final_norm_zero_centered: false,
        qk_norm_mode: 1,
        use_gelu_tanh: false,
        tie_word_embeddings: false,
        quant_bits: 0,
        quant_group_size: 0,
        bos_token_id: Some(uint("tokenizer.ggml.bos_token_id")?),
        eos_token_ids: vec![
            uint("tokenizer.ggml.eos_token_id")?,
            uint("tokenizer.ggml.eot_token_id")?,
        ],
        default_temperature: meta
            .get("general.sampling.temp")
            .and_then(GgufValue::as_f32)
            .unwrap_or(1.0),
        default_top_p: meta
            .get("general.sampling.top_p")
            .and_then(GgufValue::as_f32)
            .unwrap_or(0.95),
        default_top_k: uint("general.sampling.top_k").unwrap_or(64) as usize,
        default_min_p: 0.0,
        layer_schedule,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_attention_disables_rotary() -> Result<(), ModelError> {
        let pattern = GgufValue::Array((0..52).map(|i| GgufValue::Bool(i % 4 != 3)).collect());
        let layers = schedule(&pattern, 2048, 500_000.0)?;
        assert_eq!(layers.iter().filter(|l| l.has_rope).count(), 39);
        assert!(layers[0].is_sliding);
        assert_eq!(layers[0].sliding_window, 2048);
        assert!(!layers[51].has_rope);
        assert_eq!(layers[51].sliding_window, 0);
        assert!(schedule(&GgufValue::Array(vec![]), 2048, 500_000.0).is_err());
        assert!(schedule(&pattern, 0, 500_000.0).is_err());
        Ok(())
    }
}
