//! CLI argument definitions for the `oxil` binary.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use crate::args_actions::{CacheAction, ConfigAction, ModelsAction};
use crate::voice;

/// Unified CLI for managing `oxil-server` and launching coding agents against it.
#[derive(Debug, Parser)]
#[command(
    name = "oxil",
    version,
    about = "Apple Silicon LLM/VLM server manager & coding-agent launcher"
)]
pub(crate) struct Cli {
    /// Common server connection / model options.
    #[command(flatten)]
    pub(crate) common: CommonOpts,

    /// Action to perform.
    #[command(subcommand)]
    pub(crate) command: Commands,
}

#[derive(Debug, Args)]
pub(crate) struct CommonOpts {
    /// Bind host (default: `$OXIL_HOST` or `127.0.0.1`).
    #[arg(long)]
    pub(crate) host: Option<String>,
    /// Bind port (default: `$OXIL_PORT` or `8080`).
    #[arg(long)]
    pub(crate) port: Option<u16>,
    /// MLX model directory override (default: `$OXIL_MODEL_DIR` or auto-discovered).
    #[arg(long)]
    pub(crate) model_dir: Option<PathBuf>,
    /// Optional `DFlash2` draft checkpoint override (default: `$OXIL_DFLASH_DIR` or auto-discovered).
    #[arg(long)]
    pub(crate) dflash_dir: Option<PathBuf>,
    /// Disable `DFlash2` auto-discovery.
    #[arg(long)]
    pub(crate) no_dflash: bool,
    /// Disable bundled `MTP` head (`--no-mtp`; enables `DFlash2`-only mode saving ~0.5-1.6 GiB RAM).
    #[arg(long)]
    pub(crate) no_mtp: bool,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Commands {
    /// Start `oxil-server` in the background and wait until `/health` is ready.
    #[command(about = "Start oxil-server in the background and wait until /health is ready")]
    Start {
        /// Extra flags forwarded verbatim to `oxil-server`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Gracefully stop the background `oxil-server` (flushing `NVMe` SSD cache).
    #[command(about = "Gracefully stop the background oxil-server (flushing NVMe SSD cache)")]
    Stop,
    /// Restart the background `oxil-server`.
    #[command(about = "Restart the background oxil-server")]
    Restart {
        /// Extra flags forwarded verbatim to `oxil-server`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Show live status, loaded model, KV mode, drafter, and RAM usage.
    #[command(about = "Show live status, loaded model, KV mode, drafter, and RAM usage")]
    Status {
        /// Live refreshing TUI dashboard (`Ctrl+C` to quit).
        #[arg(long, short = 'w')]
        watch: bool,
        /// Refresh interval in seconds for `--watch` (default: `1`).
        #[arg(long, default_value_t = 1)]
        interval: u64,
        /// Render one `--watch` TUI frame and exit (useful for snapshots/scripts).
        #[arg(long)]
        once: bool,
    },
    /// Tail `oxil-server` logs (`~/.cache/oxil-hypic/server.log`).
    #[command(about = "Tail oxil-server logs (~/.cache/oxil-hypic/server.log)")]
    Logs,
    /// Launch or control the native Apple Silicon notch HUD (`oxil-notch`).
    #[command(about = "Launch or control the native MacBook notch live metrics HUD")]
    Notch {
        /// Optional action (`start`, `stop`, `status`). Defaults to `start`.
        #[arg(value_name = "ACTION")]
        action: Option<String>,
        /// Hide the notch HUD while idle and reveal automatically when requests run.
        #[arg(long)]
        active_only: bool,
        /// Cycle simulated Prefill / Multi-Agent Decode / Idle telemetry states for visual preview.
        #[arg(long)]
        demo: bool,
        /// Target display (`auto` follows primary display with simulated notch on external screens; `built-in` locks to physical MacBook notch).
        #[arg(long, value_name = "SCREEN")]
        screen: Option<String>,
        /// Also enable 24/7 ANE voice dictation inside `oxil-notch`.
        #[arg(long)]
        voice: bool,
    },
    /// Local Apple Neural Engine voice dictation inside `oxil-notch` (`0%` GPU, works 24/7).
    #[command(about = "Local Apple Neural Engine voice dictation (Fn push-to-talk, 0% GPU)")]
    Voice {
        /// Voice action (`setup`, `start`, `stop`, `status`, `autostart`, `test`). Defaults to `status`.
        #[command(subcommand)]
        action: Option<voice::VoiceAction>,
    },
    /// Summarize recent request latency and decode throughput from `telemetry.jsonl`.
    #[command(about = "Summarize recent latency and decode throughput from telemetry.jsonl")]
    Stats {
        /// Number of recent requests to summarize.
        #[arg(default_value_t = 50)]
        limit: usize,
    },
    /// Run `oxil-server` directly in the foreground.
    #[command(about = "Run oxil-server directly in the foreground")]
    Serve {
        /// Extra flags forwarded verbatim to `oxil-server`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Run the multi-seat fleet supervisor from a seats JSON config.
    #[command(about = "Run the multi-seat fleet supervisor from a seats JSON config")]
    Fleet {
        /// Path to the fleet seats JSON config file.
        config: PathBuf,
        /// Validate the config, resolve the RAM ceiling, and print the plan without spawning.
        #[arg(long)]
        dry_run: bool,
    },
    /// Run Apple Silicon pre-flight diagnostics (chip, RAM, `libmlx`, models, port, disk).
    #[command(about = "Check Apple Silicon prerequisites, memory profile, checkpoints, and cache")]
    Doctor,
    /// Choose a hardware-matched memory & model profile (`1 / 2 / 3`) for your Mac's unified RAM.
    #[command(about = "Pick a hardware-matched memory & model profile (1/2/3) for your Mac")]
    Setup {
        /// Profile option number (`1`, `2`, or `3`) to apply non-interactively.
        #[arg(long)]
        choice: Option<u8>,
        /// Also download the recommended checkpoint for the chosen profile via `oxil models pull`.
        #[arg(long)]
        pull: bool,
        /// Show the resolved profile and settings without modifying `~/.config/oxil/config.json`.
        #[arg(long)]
        dry_run: bool,
    },
    /// Discover, switch, or download local `Qwen4` and `DFlash2` MLX checkpoints.
    #[command(about = "List, switch, or download local Qwen4 / DFlash2 MLX checkpoints")]
    Models {
        /// Model action (`list`, `use`, `pull`). Defaults to `list`.
        #[command(subcommand)]
        action: Option<ModelsAction>,
    },
    /// Inspect or clear the `NVMe` SSD `HYPIC-Qwen4` KV cache.
    #[command(about = "Inspect or clear the NVMe SSD HYPIC KV cache")]
    Cache {
        /// Cache action (`status`, `clear`). Defaults to `status`.
        #[command(subcommand)]
        action: Option<CacheAction>,
    },
    /// Send a streaming text/vision prompt directly from the terminal (supports piped `stdin`).
    #[command(about = "Stream a quick prompt (or piped stdin / --image) directly in the terminal")]
    Ask {
        /// Local image file(s) attached as base64 `image_url`.
        #[arg(long = "image", short = 'i')]
        images: Vec<PathBuf>,
        /// Local video file(s) attached as `video_url` (frames + audio track).
        #[arg(long = "video")]
        videos: Vec<PathBuf>,
        /// Local audio file(s) attached as `audio_url` (WAV, MP3, M4A, FLAC, OGG).
        #[arg(long = "audio", short = 'a')]
        audios: Vec<PathBuf>,
        /// Optional system instruction.
        #[arg(long, short = 's')]
        system: Option<String>,
        /// Reasoning effort (`off`, `low`, `high`, `xhigh`).
        #[arg(long, short = 'r')]
        reasoning: Option<String>,
        /// Optional sampling temperature override.
        #[arg(long, short = 't')]
        temperature: Option<f32>,
        /// Optional max completion tokens.
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Print only visible assistant text to stdout (no `<think>`, no stats line).
        #[arg(long)]
        raw: bool,
        /// Prompt text (optional when piping via `stdin`).
        prompt: Vec<String>,
    },
    /// Run the standardized Apple Silicon benchmark and print a shareable card.
    #[command(about = "Run the standardized Apple Silicon benchmark and print a shareable card")]
    Bench {
        /// Fast ~10s 4-gate smoke benchmark instead of the full 6-gate 16K/HYPIC suite.
        #[arg(long)]
        quick: bool,
        /// Adaptive long-context + NIAH + HotSession card calibrated to your Mac's RAM.
        #[arg(long)]
        long: bool,
        /// Target context size for `--long` (e.g. `32k`, `64k`, `128k`, `256k`, `512k`; implies `--long`).
        #[arg(long, value_name = "SIZE")]
        context: Option<String>,
        /// Run 4 deterministic speed+quality verification gates (`code`, `math`, `tool JSON`, `mini-NIAH`; enabled automatically with `--share`).
        #[arg(long, conflicts_with = "no_eval")]
        eval: bool,
        /// Skip the default `--eval` quality gates when running `oxil bench --share`.
        #[arg(long, conflicts_with = "eval")]
        no_eval: bool,
        /// Opt-in transparent submission to the OXIL Shareable Mac Leaderboard (`oxil.dev/leaderboard`).
        #[arg(long)]
        share: bool,
        /// Preview the exact `--share` JSON payload without sending any network request.
        #[arg(long)]
        dry_run: bool,
        /// Skip interactive `[y/N]` confirmation prompt when publishing with `--share`.
        #[arg(long)]
        yes: bool,
        /// Include privacy-safe Metal/hardware diagnostics in `--share` (required to attach `diag` with `--yes`).
        #[arg(long, conflicts_with = "no_diag")]
        with_diag: bool,
        /// Omit hardware/Metal diagnostics from `--share` (publish benchmark metrics only).
        #[arg(long, conflicts_with = "with_diag")]
        no_diag: bool,
        /// Custom leaderboard submission URL override (defaults to `https://oxil.dev/api/leaderboard`).
        #[arg(long, value_name = "URL")]
        leaderboard_url: Option<String>,
        /// Also print a ready-to-paste Markdown table for GitHub Hardware Benchmark issues.
        #[arg(long)]
        markdown: bool,
        /// Optional path to save structured JSON results.
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Quantize a local checkpoint on Apple Silicon Metal 4 GPU (`FITQ+LDLQ` or `Q3-Mixed`).
    #[command(about = "Quantize a local model checkpoint using Metal 4 FITQ+LDLQ or Q3-Mixed")]
    Quantize {
        /// Source checkpoint directory (e.g. `~/models/NemoChonk-Nano-95B-A7B-Preview`).
        input: PathBuf,
        /// Destination directory for the quantized pack.
        output: PathBuf,
        /// Quantization preset (`48gb` FITQ+LDLQ ~35 GiB, `q3` Q3-Mixed ~44 GiB, or `fitq` custom).
        #[arg(long, default_value = "48gb")]
        preset: String,
        /// Explicit trellis code when `--preset fitq` (`t2`, `t2p5`, `t3`, `t4`).
        #[arg(long, default_value = "t2p5")]
        code: String,
        /// Trellis search effort (`balanced` or `high`).
        #[arg(long, default_value = "balanced")]
        effort: String,
        /// Force CPU encoder instead of Metal 4 GPU.
        #[arg(long)]
        cpu: bool,
        /// Optional Hessian calibration JSON directory for LDLQ error feedback.
        #[arg(long)]
        cal_dir: Option<PathBuf>,
        /// Print resolved command and plan without quantizing.
        #[arg(long)]
        dry_run: bool,
        /// Skip auto-generating a Hugging Face Model Card (`README.md`).
        #[arg(long)]
        no_model_card: bool,
    },
    /// Merge a PEFT or MLX LoRA adapter into a base checkpoint (`oxil_zap` canonical merger).
    #[command(about = "Merge a PEFT/MLX LoRA adapter into a base checkpoint (oxil_zap)")]
    Merge {
        /// Base checkpoint directory (e.g. `~/models/Muse-Glimmer-1.5-30B-MLX-4bit`).
        base: PathBuf,
        /// LoRA adapter directory or `.safetensors` file.
        adapter: PathBuf,
        /// Destination directory for the merged checkpoint.
        output: PathBuf,
        /// Extra scale multiplier applied to adapter deltas (`0.0` = byte-exact pass-through).
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        /// Print resolved plan without writing files.
        #[arg(long)]
        dry_run: bool,
    },
    /// Start `oxil-server` (if stopped) and launch a coding agent or desktop app wired to it.
    #[command(
        about = "Start oxil-server (if stopped) and launch a coding agent or app wired to it"
    )]
    Launch {
        /// Print the resolved command and environment without launching the agent.
        #[arg(long)]
        dry_run: bool,
        /// Tool name (`list`, `opencode`, `opencode-desktop`, `claude`, `vibe`, `pi`, `omp`, `copilot`, `aider`, `cline`, `kilo`, `openhands`, `openclaw`, `hermes`, `openwork`, `open-webui`, `cherry-studio`, `msty`, `editor`).
        tool: String,
        /// Additional arguments forwarded verbatim to the launched agent.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Shorthand for `oxil launch opencode [dir] [args...]`.
    #[command(about = "Shorthand for: oxil launch opencode [dir] [args...]")]
    Code {
        /// Print the resolved command without launching `OpenCode`.
        #[arg(long)]
        dry_run: bool,
        /// Optional project directory and extra arguments forwarded to `OpenCode`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Shorthand for `oxil launch vibe [dir] [args...]` (`Mistral Vibe` CLI).
    #[command(about = "Shorthand for: oxil launch vibe [dir] [args...] (Mistral Vibe CLI)")]
    Vibe {
        /// Print the resolved command without launching `Mistral Vibe`.
        #[arg(long)]
        dry_run: bool,
        /// Optional project directory (mapped to `--workdir`) and extra arguments for `Mistral Vibe`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Shorthand for `oxil launch pi [args...]` (`Pi` coding agent CLI, Issue #70).
    #[command(about = "Shorthand for: oxil launch pi [args...] (Pi coding agent CLI)")]
    Pi {
        /// Print the resolved command without launching `Pi`.
        #[arg(long)]
        dry_run: bool,
        /// Extra arguments forwarded verbatim to `Pi`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Shorthand for `oxil launch omp [args...]` (`Oh My Pi` CLI, Issue #107).
    #[command(about = "Shorthand for: oxil launch omp [args...] (Oh My Pi CLI)")]
    Omp {
        /// Print the resolved command without launching `Oh My Pi`.
        #[arg(long)]
        dry_run: bool,
        /// Extra arguments forwarded verbatim to `Oh My Pi`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Remove `oxil` from a configured tool and restore its original settings (`opencode`, `vibe`, `pi`, `omp`, `openclaw`, `hermes`).
    #[command(
        about = "Remove oxil from a configured tool (opencode, vibe, pi, omp, openclaw, hermes)"
    )]
    Disconnect {
        /// Tool name (`opencode`, `vibe`, `pi`, `omp`, `openclaw`, `hermes`).
        tool: String,
    },
    /// View or modify persistent `oxil` settings (`~/.config/oxil/config.json`).
    #[command(about = "View or modify persistent oxil model & server settings")]
    Config {
        /// Config action (`show`, `set`, `unset`, `reset`, `path`). Defaults to `show`.
        #[command(subcommand)]
        action: Option<ConfigAction>,
    },
    /// Check for new `oxil` releases or upgrade a Homebrew installation (restarts server if running).
    #[command(about = "Check for a newer oxil release or upgrade Homebrew install")]
    Upgrade {
        /// Only check GitHub Releases for a newer version without installing.
        #[arg(long)]
        check: bool,
        /// Upgrade without restarting a running `oxil-server`.
        #[arg(long)]
        no_restart: bool,
        /// Internal hidden helper used by opt-in detached background cache refresh.
        #[arg(long, hide = true)]
        refresh_cache: bool,
    },
}
