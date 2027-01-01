//! OXIL Boost Engine — modular, pure-Rust acceleration primitives shared across inference engines
//! (`Qwen4`, `Mistral 5`, `Universal`, `Inkling 2`), integrated incrementally with strict A/B gates.
//!
//! - [`hyprex_plan`]: Arena-first HYPREX MoE planner & prefill chunk sizer (Issue #112).

pub mod hyprex_plan;
