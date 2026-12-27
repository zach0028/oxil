//! Embedded Muse Glimmer byte-rank vocabulary and control tokens.

use std::collections::HashMap;
use std::path::Path;

use crate::gguf::GgufFile;
use crate::tokenizer_hf::{
    HfTokenizerVocab, PretokenizerKind, build_gpt2_unicode_to_byte, decode_gpt2_byte_level,
};
use crate::{ModelError, Qwen4Tokenizer};

pub(crate) fn load(path: &Path) -> Result<Qwen4Tokenizer, ModelError> {
    let file = GgufFile::open(path)?;
    for (key, expected) in [
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "inkling2"),
    ] {
        if file
            .metadata
            .get(key)
            .and_then(crate::gguf::GgufValue::as_str)
            != Some(expected)
        {
            return Err(ModelError::UnsupportedFormat(format!(
                "expected Glimmer {key}={expected}"
            )));
        }
    }
    let tokens = file
        .get_string_array("tokenizer.ggml.tokens")?
        .ok_or_else(|| ModelError::MissingWeight("tokenizer.ggml.tokens".into()))?;
    let types = file
        .get_i32_array("tokenizer.ggml.token_type")?
        .ok_or_else(|| ModelError::MissingWeight("tokenizer.ggml.token_type".into()))?;
    let tokenizer = build(tokens, &types)?;
    for (key, marker) in [
        ("tokenizer.ggml.bos_token_id", "<|begin_of_text|>"),
        ("tokenizer.ggml.eos_token_id", "<|end_of_text|>"),
        ("tokenizer.ggml.eot_token_id", "<|eot|>"),
    ] {
        let id = file
            .metadata
            .get(key)
            .and_then(crate::gguf::GgufValue::as_u64);
        let encoded = tokenizer.encode_segment(marker, true);
        if encoded.len() != 1
            || !tokenizer.is_special(encoded[0])
            || Some(u64::from(encoded[0].0)) != id
        {
            return Err(ModelError::InvalidShape(format!(
                "Glimmer {key} does not match {marker}"
            )));
        }
    }
    Ok(tokenizer)
}

fn build(tokens: Vec<String>, types: &[i32]) -> Result<Qwen4Tokenizer, ModelError> {
    let base = types.iter().take_while(|&&kind| kind == 1).count();
    if tokens.len() != types.len()
        || base < 256
        || base == types.len()
        || types[base..].iter().any(|&kind| kind != 3)
    {
        return Err(ModelError::InvalidShape(
            "expected Glimmer base ranks followed by control tokens".into(),
        ));
    }
    let mapping = build_gpt2_unicode_to_byte();
    let mut encoder = HashMap::with_capacity(base);
    let mut decoder = Vec::with_capacity(base);
    let mut added_tokens = HashMap::with_capacity(tokens.len() - base);
    for (id, token) in tokens.into_iter().enumerate() {
        if token.is_empty() {
            return Err(ModelError::InvalidShape(format!(
                "empty Glimmer token {id}"
            )));
        }
        if id >= base {
            added_tokens.insert(id, token);
            continue;
        }
        let bytes = decode_gpt2_byte_level(&token, &mapping)?;
        let rank = u32::try_from(id)
            .map_err(|_| ModelError::InvalidShape("Glimmer rank exceeds u32".into()))?;
        if encoder.insert(bytes.clone(), rank).is_some() {
            return Err(ModelError::InvalidShape(format!(
                "duplicate Glimmer base token {id}"
            )));
        }
        decoder.push(bytes);
    }
    if !(0_u8..=255).all(|byte| encoder.contains_key([byte].as_slice())) {
        return Err(ModelError::InvalidShape(
            "incomplete Glimmer byte vocabulary".into(),
        ));
    }
    Qwen4Tokenizer::from_vocab(
        HfTokenizerVocab {
            encoder,
            decoder,
            added_tokens,
            pretokenizer: PretokenizerKind::O200k,
        },
        Some("<|eot|>"),
        Some("<|end_of_text|>"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxil_backend::TokenId;

    #[test]
    #[ignore = "set OXIL_GLIMMER_GGUF to a Muse Glimmer IQ4_XS checkpoint"]
    fn embedded_glimmer_controls() -> Result<(), Box<dyn std::error::Error>> {
        let path = std::env::var("OXIL_GLIMMER_GGUF")?;
        let tok = Qwen4Tokenizer::load(Path::new(&path))?;
        assert_eq!(tok.vocab_size(), 202_048);
        assert_eq!(
            tok.encode_segment("<|begin_of_text|><|start|><|message|><|eot|>", true),
            [
                TokenId(200_000),
                TokenId(200_022),
                TokenId(200_023),
                TokenId(200_008)
            ]
        );
        assert!(tok.is_eos(TokenId(200_001)));
        assert!(!tok.is_eos(TokenId(200_018)));
        Ok(())
    }

    #[test]
    fn byte_ranks_and_control_boundary() -> Result<(), ModelError> {
        let mut tokens = vec![String::new(); 256];
        for (ch, byte) in build_gpt2_unicode_to_byte() {
            tokens[usize::from(byte)] = ch.to_string();
        }
        tokens.extend(["Ġa".into(), "<|eot|>".into(), "<|end_of_text|>".into()]);
        let mut types = vec![1; 257];
        types.extend([3, 3]);
        let tok = build(tokens.clone(), &types)?;
        assert_eq!(
            tok.encode_segment(" a<|eot|>", true),
            [TokenId(256), TokenId(257)]
        );
        assert_eq!(tok.eos_ids(), &[TokenId(257), TokenId(258)]);
        assert!(
            !tok.encode_segment("<|eot|>", false)
                .iter()
                .any(|&id| tok.is_special(id))
        );
        assert_eq!(tok.decode(&tok.encode_segment("🌙 café", false)), "🌙 café");
        types[17] = 3;
        assert!(build(tokens, &types).is_err());
        Ok(())
    }
}
