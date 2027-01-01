//! OXIL Boost Engine — modular, pure-Rust acceleration primitives shared across inference engines
//! (`Qwen4`, `Mistral 5`, `Universal`, `Inkling 2`), integrated incrementally with strict A/B gates.
//!
//! - [`hyprex_plan`]: Arena-first HYPREX MoE planner & prefill chunk sizer (Issue #112).
//! - [`suffix`]: Deep `SAM` (`8..15` tokens), hybrid `MTP + SAM`, and Inkling 2 lossless lookup.
//! - [`evict`]: MoE unique-expert cost and HYPREX SSD miss-rate speculative pruner.

pub mod evict;
pub mod hyprex_plan;
pub mod suffix;
