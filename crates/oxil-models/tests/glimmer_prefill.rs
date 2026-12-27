//! Run twice with the same `OXIL_GLIMMER_GGUF` and `OXIL_PREFILL_REFERENCE` file:
//! `OXIL_UNIV_GGML_PREFILL=0` writes reference logits, `=1` checks tiled prefill.

use oxil_models::{ChatMessage, ChatRole, ReasoningEffort, UniversalModel};
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

fn log_partition(row: &[f32]) -> f64 {
    let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    max + row
        .iter()
        .map(|&x| (f64::from(x) - max).exp())
        .sum::<f64>()
        .ln()
}

fn kl(reference: &[f32], actual: &[f32]) -> f64 {
    let p = log_partition(reference);
    let q = log_partition(actual);
    reference
        .iter()
        .zip(actual)
        .map(|(&a, &b)| {
            let log_p = f64::from(a) - p;
            log_p.exp() * (log_p - (f64::from(b) - q))
        })
        .sum()
}

#[test]
#[ignore = "requires a local Glimmer GGUF and exclusive GPU access"]
fn glimmer_tiled_prefill_parity() -> Result<(), Box<dyn Error>> {
    let path = std::env::var("OXIL_GLIMMER_GGUF")?;
    let file = std::env::var("OXIL_PREFILL_REFERENCE")?;
    let mut reader = None;
    let mut writer = None;
    match std::env::var("OXIL_PREFILL_COMPARE")
        .or_else(|_| std::env::var("OXIL_UNIV_GGML_PREFILL"))?
        .as_str()
    {
        "0" => writer = Some(BufWriter::new(File::create_new(file)?)),
        "1" => reader = Some(BufReader::new(File::open(file)?)),
        _ => return Err("expected 0 or 1".into()),
    }
    let draft = std::env::var_os("OXIL_GLIMMER_DRAFT").map(std::path::PathBuf::from);
    let model = UniversalModel::load(Path::new(&path), draft.as_deref(), true)?;
    let engine = model.engine();
    let (tokens, _) = model.encode_chat(
        &[ChatMessage::text(
            ChatRole::User,
            format!(
                "{}What is the capital of France?",
                "The Loire is a river in France. ".repeat(200)
            ),
        )],
        None,
        ReasoningEffort::Off,
        false,
    );
    let mut logits = vec![0_f32; model.config.vocab_size];
    let mut bytes = vec![0_u8; logits.len() * 4];
    let mut mismatch = false;
    for len in [192, 193, 200, 384, 385, 512, 513, 1024, 1025] {
        engine.reset()?;
        let start = Instant::now();
        let mut token = engine.prefill(&tokens[tokens.len() - len..], Some(&mut logits))?;
        eprintln!("len={len} prefill={:?}", start.elapsed());
        for step in 0..4 {
            if step > 0 {
                token = engine.decode_step(&[token], Some(&mut logits))?[0];
            }
            assert!(logits.iter().all(|v| v.is_finite()));
            if let Some(out) = &mut writer {
                out.write_all(&token.to_le_bytes())?;
                for v in &logits {
                    out.write_all(&v.to_le_bytes())?;
                }
            }
            if let Some(input) = &mut reader {
                let mut id = [0; 4];
                input.read_exact(&mut id)?;
                let expected = u32::from_le_bytes(id);
                input.read_exact(&mut bytes)?;
                let reference: Vec<_> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect();
                let divergence = kl(&reference, &logits);
                eprintln!(
                    "len={len} step={step} reference={expected} token={token} KL={divergence:e}"
                );
                mismatch |= token != expected || !(-1e-10..=1e-3).contains(&divergence);
                token = expected;
            }
        }
    }
    if let Some(mut out) = writer {
        out.flush()?;
    }
    assert!(!mismatch, "greedy mismatch or KL drift");
    Ok(())
}
