//! Nested subcommand definitions for `oxil`.

use std::path::PathBuf;

use clap::Subcommand;

#[derive(Debug, Subcommand)]
pub(crate) enum ModelsAction {
    /// List all discovered local `Qwen4`, `Mistral 5`, and `DFlash2` checkpoints.
    #[command(about = "List all discovered local Qwen4, Mistral 5, and DFlash2 checkpoints")]
    List,
    /// Select the active model or `DFlash2` drafter (persists to `config.json` and restarts if running).
    #[command(about = "Switch active model or DFlash2 drafter by name, substring, or path")]
    Use {
        /// Model name, substring (e.g. `swift`, `mistral5`, `oq4e`, `dflash2`), or checkpoint path.
        model: String,
        /// Save the selection without restarting a running `oxil-server`.
        #[arg(long)]
        no_restart: bool,
    },
    /// Download a clean preset (`swift-qwen4`, `mistral5-lite`, `mistral5-q2.5`, `mistral5-q3`, `mistral5-native`, `mistral5-vision`, `transcribe-nano`, `glimmer-1.5`, `qwen4-oq3e`, `qwen4-oq2.5e`, `dflash2`) or `org/repo`.
    #[command(
        about = "Download a preset (mistral5-lite/q2.5/q3/native, swift-qwen4, glimmer-1.5) or org/repo"
    )]
    Pull {
        /// Preset, `org/repo`, `org/repo:QUANT`, `org/repo:file.gguf`, or HuggingFace URL.
        target: String,
        /// Optional child filename or quant filter (matching `hf download <repo> <file>` syntax).
        file: Option<String>,
        /// Destination directory override (defaults to `~/models/<repo>`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Print resolved repo and command without downloading.
        #[arg(long)]
        dry_run: bool,
        /// Download without saving as the active model in `~/.config/oxil/config.json`.
        #[arg(long)]
        no_use: bool,
        /// Skip auto-bundling the companion `DFlash2` drafter (`~790 MB`) alongside `Qwen4` models.
        #[arg(long)]
        no_dflash: bool,
        /// Skip auto-bundling `Mistral5-Vision-FP8` (`1.61 GB` lazy, `0 MiB` idle) alongside Mistral 5 packs.
        #[arg(long)]
        no_vision: bool,
        /// Skip auto-bundling `Cohere Transcribe 2.0 Nano` (`870 MB` lazy, `0 MiB` idle) alongside Mistral 5 packs.
        #[arg(long)]
        no_audio: bool,
    },
}

#[derive(Debug, Subcommand)]
pub(crate) enum CacheAction {
    /// Show `NVMe` SSD HYPIC cache size, chunk count, quota usage, and file ages.
    #[command(about = "Show NVMe SSD HYPIC cache usage and chunk counts")]
    Status,
    /// Purge cached `chunks/` and `boundaries/` while keeping logs and telemetry.
    #[command(about = "Purge cached NVMe chunks & boundaries (preserves logs & telemetry)")]
    Clear {
        /// Stop `oxil-server`, clear cache, and restart cleanly if currently running.
        #[arg(long)]
        restart: bool,
    },
}

#[derive(Debug, Subcommand)]
pub(crate) enum ConfigAction {
    /// Print all active settings, their values, and their source (`default`, `config`, `env`).
    #[command(about = "Show all active settings and their source")]
    Show,
    /// Save a persistent setting override in `~/.config/oxil/config.json`.
    #[command(about = "Set a persistent setting (e.g. oxil config set reasoning high)")]
    Set {
        /// Setting key (see `oxil config show`).
        key: String,
        /// Setting value.
        value: String,
    },
    /// Remove a single setting override back to auto/default.
    #[command(about = "Clear a setting override back to auto/default")]
    Unset {
        /// Setting key to clear.
        key: String,
    },
    /// Reset all settings back to defaults.
    #[command(about = "Reset all settings back to defaults")]
    Reset,
    /// Print the path to `oxil`'s config file.
    #[command(about = "Print the path to ~/.config/oxil/config.json")]
    Path,
}
