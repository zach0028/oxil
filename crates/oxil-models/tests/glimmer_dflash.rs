//! GGUF greedy verification must advance the drafter alongside the target KV cache.

use oxil_models::{ChatMessage, ChatRole, ReasoningEffort, UniversalGenParams, UniversalModel};
use std::error::Error;
use std::path::PathBuf;

#[test]
#[ignore = "run serially with both Glimmer GGUFs and exclusive GPU access"]
fn greedy_dflash_matches_target_tokens() -> Result<(), Box<dyn Error>> {
    let target = PathBuf::from(std::env::var("OXIL_GLIMMER_GGUF")?);
    let draft = PathBuf::from(std::env::var("OXIL_GLIMMER_DRAFT")?);
    let mut reference = Vec::new();
    for companion in [None, Some(draft.as_path())] {
        let mut model = UniversalModel::load(&target, companion, true)?;
        for (index, (text, max_tokens)) in [
            ("What is the capital of France? Reply only with the city name.", 16),
            ("Count from 1 to 10, separated by commas. No other text.", 48),
            ("Write a complete, clean Python LRU cache class using a doubly linked list and dict with O(1) get and put methods, type hints, and tests.", 96),
            ("Write a Rust ring buffer with a fixed capacity and unit tests. Include only the implementation and tests.", 96),
            ("Complete the sequence 1 2 3 4 5", 1),
        ].into_iter().enumerate() {
            let params = UniversalGenParams {
                max_tokens, temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0,
                presence_penalty: 0.0, seed: Some(1), reasoning_effort: ReasoningEffort::Off,
                enable_thinking: false, stop: Vec::new(),
            };
            let (tokens, prefilled) = model.encode_chat(
                &[ChatMessage::text(ChatRole::User, text)], None, ReasoningEffort::Off, false,
            );
            let result = model.generate_streaming(&tokens, prefilled, &params, |_| {})?;
            eprintln!("case={index} cached={} steps={} mean={:.2}", result.cached_tokens, result.verify_steps, result.mean_accept_len);
            assert!(index == 0 || result.cached_tokens > 0);
            if index == 0 { assert_eq!(result.finish_reason, "stop"); }
            if index == 4 { assert_eq!(result.finish_reason, "length"); }
            let actual = (result.completion_token_ids, result.finish_reason);
            if companion.is_none() {
                reference.push(actual);
            } else {
                assert_eq!(actual, reference[index], "case {index}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive GPU access and the Glimmer target and drafter GGUFs"]
fn gguf_greedy_tree_kicks_and_consumes_next_draft() -> Result<(), Box<dyn Error>> {
    let target = PathBuf::from(std::env::var("OXIL_GLIMMER_GGUF")?);
    let draft = PathBuf::from(std::env::var("OXIL_GLIMMER_DRAFT")?);
    let model = UniversalModel::load(&target, Some(&draft), true)?;
    let engine = model.engine();
    let (tokens, _) = model.encode_chat(
        &[ChatMessage::text(ChatRole::User, "Count from 1 to 20.")],
        None,
        ReasoningEffort::Off,
        false,
    );
    let mut anchor = engine.prefill(&tokens, None)?;
    let mut pos = engine.kv_pos()?;
    let mut lattice = engine.dflash_draft_lattice(anchor, 16)?;
    for _ in 0..3 {
        assert!(lattice.cand_ids.len() >= 2);
        let tree = [anchor, lattice.cand_ids[0], lattice.cand_ids[1]];
        let step = engine.decode_tree_step_and_kick_ahead(&tree, &[-1, 0, 0], 16, &[], 16)?;
        assert!(step.kicked_ahead);
        assert_eq!(step.keep, step.accepted + 1);
        assert!((1..=2).contains(&step.keep));
        pos += step.keep;
        assert_eq!(engine.kv_pos()?, pos);
        anchor = step.next_anchor_id;
        lattice = engine.dflash_finish_ahead_lattice(anchor, 16)?;
        assert_eq!(lattice.n_slots, 15);
    }
    Ok(())
}
