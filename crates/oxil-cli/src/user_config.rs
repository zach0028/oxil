//! Persistent user configuration (`~/.config/oxil/config.json`) managed via `oxil config`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::checkpoint_info::{inspect_checkpoint_dir, parse_bits_label};
use crate::discover::{
    expand_tilde, home_dir, normalize_checkpoint_path, resolve_dflash_dir, resolve_model_dir,
    unified_ram_bytes,
};
use crate::hyprex_config::{self, ModelHyprexConfig};
use crate::profiles::format_ple_resolution_for_model;
use crate::server::{ServerConfig, parse_env_bool};
use crate::update;

/// Persistent overrides stored in `~/.config/oxil/config.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct UserConfig {
    /// Pinned MLX model directory override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_dir: Option<String>,
    /// Pinned `DFlash2` draft checkpoint directory override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dflash_dir: Option<String>,
    /// Disable `DFlash2` auto-discovery.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_dflash: Option<bool>,
    /// Disable bundled `MTP` head (`--no-mtp`; enables `DFlash2`-only mode saving ~0.5-1.6 GiB RAM).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_mtp: Option<bool>,
    /// Bind host (default `127.0.0.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// Bind port (default `8080`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    /// Live KV cache quantization (`tq4` or `bf16`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_quant: Option<String>,
    /// PLE n-gram table storage (`auto`, `ram`, or `mmap`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ple_offload: Option<String>,
    /// Compact quantized PLE row cache size in MiB when `mmap` is active (`0` disables cache).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ple_cache_mb: Option<usize>,
    /// Vision tower (`~893 MB` BF16 ViT) residency policy (`auto`, `eager`, `lazy`, or `off`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<String>,
    /// `NVMe` SSD cache directory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssd_cache_dir: Option<String>,
    /// `NVMe` SSD cache cap in GiB (`0` disables cap).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssd_max_gb: Option<u64>,
    /// HYPREX SSD-tiered MoE expert caching policy (`auto` or `off`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyprex: Option<String>,
    /// Optional explicit HYPREX RAM budget cap in GiB (`None` = automatic working-set sizing).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyprex_budget_gb: Option<f64>,
    /// Optional explicit HYPREX pinned MoE layer count override (`None` = auto).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyprex_pinned_layers: Option<u32>,
    /// Optional explicit HYPREX LRU arena slot count override (`None` = auto).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyprex_arena_slots: Option<u32>,
    /// Per-model HYPREX overrides keyed by checkpoint directory name (Issue #112).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hyprex_models: BTreeMap<String, ModelHyprexConfig>,
    /// Maximum tokens per semantic chunk (`>= 512`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_tokens: Option<usize>,
    /// Memory ceiling override in GiB (`None` = auto via `sysctl hw.memsize`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_ceiling_gib: Option<u64>,
    /// Allow local media paths on non-loopback binds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_local_media: Option<bool>,
    /// Default reasoning effort (`off`, `low`, `high`, `xhigh`) when client omits thinking flags.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Default sampling temperature override (`None` = Qwen4 official `1.0` think / `0.7` direct).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Default nucleus `top_p` override (`None` = Qwen4 official `0.95` think / `0.8` direct).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Default `top_k` override (`None` = Qwen4 official `20`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Default `presence_penalty` override (`None` = Qwen4 official `0.0` think / `1.5` direct).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    /// Opt-in daily GitHub Releases check in interactive `oxil` CLI commands (default: `false` / offline).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub check_updates: Option<bool>,
    /// OXIL Voice global hotkey (`fn`, `right_option`, `right_command`, or `ctrl_space`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice_hotkey: Option<String>,
    /// OXIL Voice language (`auto`, `fr`, `en`, `es`, `de`, `it`, `pt`, `nl`, `pl`, `ja`, `ko`, `zh`, `ar`, `vi`, `el`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice_language: Option<String>,
    /// OXIL Voice transcription style (`clean` punctuated or `verbatim`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice_mode: Option<String>,
    /// Optional explicit Pure-ANE voice model directory override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice_model_dir: Option<String>,
}

/// Returns the user config path (`OXIL_CONFIG_PATH` or `~/.config/oxil/config.json`).
pub fn config_path() -> PathBuf {
    std::env::var("OXIL_CONFIG_PATH")
        .ok()
        .filter(|v| !v.is_empty())
        .map_or_else(
            || home_dir().join(".config").join("oxil").join("config.json"),
            |s| expand_tilde(&s),
        )
}

/// Loads `~/.config/oxil/config.json` (or returns empty defaults if absent).
pub fn load() -> UserConfig {
    let Ok(raw) = fs::read_to_string(config_path()) else {
        return UserConfig::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

/// Atomically writes `cfg` to `~/.config/oxil/config.json`.
pub fn save(cfg: &UserConfig) -> Result<(), String> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let body = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("failed to serialize config: {e}"))?
        + "\n";
    let tmp = path.with_extension("json.oxil.tmp");
    fs::write(&tmp, body).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, &path).map_err(|e| format!("cannot rename {}: {e}", path.display()))
}

/// Prints the active `oxil` settings table (with value + origin: `default`, `config`, `env`).
pub fn cmd_show(active: &ServerConfig) {
    let file_cfg = load();
    println!("oxil config ({})\n", config_path().display());
    println!("  {:<20} {:<10} VALUE", "KEY", "SOURCE");
    println!("  {:<20} {:<10} -----", "---", "------");
    for (k, v, origin) in build_server_rows(active, &file_cfg) {
        println!("  {k:<20} {origin:<10} {v}");
    }
    for (k, v, origin) in hyprex_config::format_show_rows(active, &file_cfg) {
        println!("  {k:<20} {origin:<10} {v}");
    }
    for (k, v, origin) in build_sampling_rows(active, &file_cfg) {
        println!("  {k:<20} {origin:<10} {v}");
    }
    for (k, v, origin) in build_voice_rows(&file_cfg) {
        println!("  {k:<20} {origin:<10} {v}");
    }
    let upd_state = update::update_check_state(&file_cfg);
    println!(
        "  {:<20} {:<10} {}",
        "check_updates",
        upd_state.source_label(),
        upd_state.display_value()
    );
    println!(
        "\nChange any key: `oxil config set <key> <value>` · Reset one: `oxil config unset <key>`"
    );
    println!(
        "Note: run `oxil restart` after changing server settings while oxil-server is running."
    );
}

fn build_server_rows(
    active: &ServerConfig,
    file_cfg: &UserConfig,
) -> Vec<(&'static str, String, &'static str)> {
    let active_model_path = active
        .model_dir
        .clone()
        .or_else(|| resolve_model_dir(active).ok());
    let active_model_bits = active_model_path
        .as_deref()
        .and_then(|p| inspect_checkpoint_dir(p).bits_label)
        .and_then(|l| parse_bits_label(&l));
    let model_val =
        active_model_path.map_or_else(|| "(not found)".to_owned(), |p| p.display().to_string());
    let dflash_val = if active.no_dflash {
        "(disabled)".to_owned()
    } else {
        active
            .dflash_dir
            .clone()
            .or_else(|| resolve_dflash_dir(active))
            .map_or_else(|| "(none)".to_owned(), |p| p.display().to_string())
    };
    let mem_val = active
        .memory_ceiling_gib
        .map_or_else(|| "auto (~85% RAM)".to_owned(), |g| format!("{g} GiB"));
    let hyprex_val = if active.hyprex == "off" {
        "off (RAM only)".to_owned()
    } else {
        "auto (SSD tiering > 92% working set)".to_owned()
    };
    let hyprex_src = if std::env::var("OXIL_HYPREX").is_ok_and(|v| !v.is_empty())
        || parse_env_bool("OXIL_NO_HYPREX").is_some()
    {
        "env"
    } else if file_cfg.hyprex.is_some() {
        "config"
    } else {
        "default"
    };
    let hyprex_budget_val = active
        .hyprex_budget_gb
        .map_or_else(|| "auto".to_owned(), |g| format!("{g} GiB"));
    vec![
        (
            "model_dir",
            model_val,
            src("OXIL_MODEL_DIR", file_cfg.model_dir.is_some()),
        ),
        (
            "dflash_dir",
            dflash_val,
            src("OXIL_DFLASH_DIR", file_cfg.dflash_dir.is_some()),
        ),
        (
            "no_dflash",
            active.no_dflash.to_string(),
            src_bool("OXIL_NO_DFLASH", file_cfg.no_dflash.is_some()),
        ),
        (
            "no_mtp",
            active.no_mtp.to_string(),
            src_bool("OXIL_NO_MTP", file_cfg.no_mtp.is_some()),
        ),
        (
            "host",
            active.host.clone(),
            src("OXIL_HOST", file_cfg.host.is_some()),
        ),
        (
            "port",
            active.port.to_string(),
            src("OXIL_PORT", file_cfg.port.is_some()),
        ),
        (
            "kv_quant",
            active.kv_quant.clone(),
            src("OXIL_KV_QUANT", file_cfg.kv_quant.is_some()),
        ),
        (
            "ple_offload",
            format_ple_resolution_for_model(
                &active.ple_offload,
                unified_ram_bytes().map(|b| b / (1024 * 1024 * 1024)),
                active_model_bits,
            ),
            src("OXIL_PLE_OFFLOAD", file_cfg.ple_offload.is_some()),
        ),
        (
            "ple_cache_mb",
            format!("{} MiB", active.ple_cache_mb),
            src("OXIL_PLE_CACHE_MB", file_cfg.ple_cache_mb.is_some()),
        ),
        (
            "vision",
            active.vision.clone(),
            src("OXIL_VISION", file_cfg.vision.is_some()),
        ),
        (
            "ssd_cache_dir",
            active.cache_dir.display().to_string(),
            src("OXIL_SSD_CACHE_DIR", file_cfg.ssd_cache_dir.is_some()),
        ),
        (
            "ssd_max_gb",
            format!("{} GiB", active.ssd_max_gb),
            src("OXIL_SSD_MAX_GB", file_cfg.ssd_max_gb.is_some()),
        ),
        ("hyprex", hyprex_val, hyprex_src),
        (
            "hyprex_budget_gb",
            hyprex_budget_val,
            src("OXIL_HYPREX_BUDGET_GB", file_cfg.hyprex_budget_gb.is_some()),
        ),
        (
            "chunk_tokens",
            active.chunk_tokens.to_string(),
            src("OXIL_CHUNK_TOKENS", file_cfg.chunk_tokens.is_some()),
        ),
        (
            "memory_ceiling_gib",
            mem_val,
            src(
                "OXIL_MEMORY_CEILING_GIB",
                file_cfg.memory_ceiling_gib.is_some(),
            ),
        ),
        (
            "allow_local_media",
            active.allow_local_media.to_string(),
            src_bool(
                "OXIL_ALLOW_LOCAL_MEDIA",
                file_cfg.allow_local_media.is_some(),
            ),
        ),
    ]
}

fn build_sampling_rows(
    active: &ServerConfig,
    file_cfg: &UserConfig,
) -> Vec<(&'static str, String, &'static str)> {
    let reason = active
        .default_reasoning
        .clone()
        .unwrap_or_else(|| "high (official default; client-controlled)".to_owned());
    let temp = active.default_temperature.map_or_else(
        || "auto (Qwen4: 1.0 think / 0.7 direct)".to_owned(),
        |v| format!("{v:.2}"),
    );
    let top_p = active.default_top_p.map_or_else(
        || "auto (Qwen4: 0.95 think / 0.80 direct)".to_owned(),
        |v| format!("{v:.2}"),
    );
    let top_k = active
        .default_top_k
        .map_or_else(|| "auto (Qwen4: 20)".to_owned(), |v| v.to_string());
    let presence_penalty = active.default_presence_penalty.map_or_else(
        || "auto (Qwen4: 0.0 think / 1.5 direct)".to_owned(),
        |v| format!("{v:.2}"),
    );
    vec![
        (
            "reasoning",
            reason,
            src("OXIL_DEFAULT_REASONING", file_cfg.reasoning.is_some()),
        ),
        (
            "temperature",
            temp,
            src("OXIL_DEFAULT_TEMPERATURE", file_cfg.temperature.is_some()),
        ),
        (
            "top_p",
            top_p,
            src("OXIL_DEFAULT_TOP_P", file_cfg.top_p.is_some()),
        ),
        (
            "top_k",
            top_k,
            src("OXIL_DEFAULT_TOP_K", file_cfg.top_k.is_some()),
        ),
        (
            "presence_penalty",
            presence_penalty,
            src(
                "OXIL_DEFAULT_PRESENCE_PENALTY",
                file_cfg.presence_penalty.is_some(),
            ),
        ),
    ]
}

fn build_voice_rows(file_cfg: &UserConfig) -> Vec<(&'static str, String, &'static str)> {
    let hotkey = file_cfg
        .voice_hotkey
        .clone()
        .unwrap_or_else(|| "fn (hold PTT / double-tap LOCK)".to_owned());
    let lang = file_cfg
        .voice_language
        .clone()
        .unwrap_or_else(|| "auto (14 languages)".to_owned());
    let mode = file_cfg
        .voice_mode
        .clone()
        .unwrap_or_else(|| "clean (punctuated)".to_owned());
    let model = file_cfg.voice_model_dir.clone().unwrap_or_else(|| {
        crate::voice::find_local_voice_ane(None).map_or_else(
            || "(not installed — `oxil voice setup`)".to_owned(),
            |p| p.display().to_string(),
        )
    });
    vec![
        (
            "voice_hotkey",
            hotkey,
            if file_cfg.voice_hotkey.is_some() {
                "config"
            } else {
                "default"
            },
        ),
        (
            "voice_language",
            lang,
            if file_cfg.voice_language.is_some() {
                "config"
            } else {
                "default"
            },
        ),
        (
            "voice_mode",
            mode,
            if file_cfg.voice_mode.is_some() {
                "config"
            } else {
                "default"
            },
        ),
        (
            "voice_model_dir",
            model,
            src("OXIL_VOICE_MODEL", file_cfg.voice_model_dir.is_some()),
        ),
    ]
}

/// Validates and persists a single setting into `~/.config/oxil/config.json`.
pub fn cmd_set(key: &str, value: &str) -> Result<(), String> {
    let mut cfg = load();
    if let Some(saved_key) = hyprex_config::try_set(&mut cfg, key, value)? {
        save(&cfg)?;
        println!(
            "Saved {saved_key} = {value} in {}",
            config_path().display()
        );
        return Ok(());
    }
    let k = key.trim().to_ascii_lowercase().replace('-', "_");
    match k.as_str() {
        "model_dir" => {
            let expanded = expand_tilde(value.trim());
            let norm = normalize_checkpoint_path(&expanded)?;
            cfg.model_dir = Some(norm.display().to_string());
        }
        "dflash_dir" => cfg.dflash_dir = Some(validate_checkpoint_dir(value)?),
        "no_dflash" => cfg.no_dflash = Some(parse_bool(value)?),
        "no_mtp" => cfg.no_mtp = Some(parse_bool(value)?),
        "host" => cfg.host = Some(value.trim().to_owned()),
        "port" => cfg.port = Some(parse_num(value, "port")?),
        "kv_quant" => cfg.kv_quant = Some(parse_enum(value, "kv_quant", &["tq4", "bf16"])?),
        "ple_offload" => {
            cfg.ple_offload = Some(parse_enum(value, "ple_offload", &["auto", "ram", "mmap"])?);
        }
        "ple_cache_mb" => cfg.ple_cache_mb = Some(parse_num(value, "ple_cache_mb")?),
        "vision" => {
            cfg.vision = Some(parse_enum(
                value,
                "vision",
                &["auto", "eager", "lazy", "off"],
            )?);
        }
        "ssd_cache_dir" => cfg.ssd_cache_dir = Some(expand_tilde(value).display().to_string()),
        "ssd_max_gb" => cfg.ssd_max_gb = Some(parse_num(value, "ssd_max_gb")?),
        "hyprex" => cfg.hyprex = Some(parse_enum(value, "hyprex", &["auto", "off"])?),
        "hyprex_budget_gb" => {
            let v: f64 = parse_num(value, "hyprex_budget_gb")?;
            if !v.is_finite() || v <= 0.0 || v > 1024.0 {
                return Err("hyprex_budget_gb must be in (0, 1024]".to_owned());
            }
            cfg.hyprex_budget_gb = Some(v);
        }
        "chunk_tokens" => {
            let n: usize = parse_num(value, "chunk_tokens")?;
            if n < 512 {
                return Err("chunk_tokens must be >= 512".to_owned());
            }
            cfg.chunk_tokens = Some(n);
        }
        "memory_ceiling_gib" => {
            cfg.memory_ceiling_gib = Some(parse_num(value, "memory_ceiling_gib")?);
        }
        "allow_local_media" => cfg.allow_local_media = Some(parse_bool(value)?),
        "reasoning" => {
            cfg.reasoning = Some(parse_enum(
                value,
                "reasoning",
                &["off", "low", "medium", "high", "xhigh", "max"],
            )?);
        }
        "temperature" => {
            let v: f32 = parse_num(value, "temperature")?;
            if !v.is_finite() || v < 0.0 {
                return Err("temperature must be >= 0.0".to_owned());
            }
            cfg.temperature = Some(v);
        }
        "top_p" => {
            let v: f32 = parse_num(value, "top_p")?;
            if !v.is_finite() || v <= 0.0 || v > 1.0 {
                return Err("top_p must be in (0.0, 1.0]".to_owned());
            }
            cfg.top_p = Some(v);
        }
        "top_k" => cfg.top_k = Some(parse_num(value, "top_k")?),
        "presence_penalty" => {
            let v: f32 = parse_num(value, "presence_penalty")?;
            if !v.is_finite() || !(-2.0..=2.0).contains(&v) {
                return Err("presence_penalty must be in [-2.0, 2.0]".to_owned());
            }
            cfg.presence_penalty = Some(v);
        }
        "check_updates" => cfg.check_updates = Some(parse_bool(value)?),
        "voice_hotkey" => {
            cfg.voice_hotkey = Some(parse_enum(
                value,
                "voice_hotkey",
                crate::voice::VOICE_HOTKEYS,
            )?);
        }
        "voice_language" => {
            cfg.voice_language = Some(parse_enum(
                value,
                "voice_language",
                crate::voice::VOICE_LANGUAGES,
            )?);
        }
        "voice_mode" => {
            cfg.voice_mode = Some(parse_enum(value, "voice_mode", crate::voice::VOICE_MODES)?);
        }
        "voice_model_dir" => {
            let p = expand_tilde(value.trim());
            if crate::voice::resolve_complete_ane_dir(&p).is_none() {
                return Err(format!(
                    "{} does not contain a complete Pure-ANE voice pack (decoder_meta.json, encoder.mlmodelc, decoder.mlmodelc)",
                    p.display()
                ));
            }
            cfg.voice_model_dir = Some(p.display().to_string());
        }
        _ => {
            return Err(format!(
                "unknown config key '{key}'. Run `oxil config show` to list all keys."
            ));
        }
    }
    save(&cfg)?;
    println!("Saved {k} = {value} in {}", config_path().display());
    if k == "reasoning" && cfg.reasoning.as_deref() == Some("off") && cfg.presence_penalty.is_none()
    {
        println!(
            "Note: Qwen4 non-thinking mode automatically applies presence_penalty = 1.5 \
             (official Qwen4 default to prevent repetition loops). Override via `oxil config set presence_penalty <val>`."
        );
    }
    Ok(())
}

/// Clears a single setting override back to auto/default.
pub fn cmd_unset(key: &str) -> Result<(), String> {
    let mut cfg = load();
    if let Some(cleared_key) = hyprex_config::try_unset(&mut cfg, key)? {
        save(&cfg)?;
        println!("Cleared override '{cleared_key}' (back to auto/default).");
        return Ok(());
    }
    let k = key.trim().to_ascii_lowercase().replace('-', "_");
    match k.as_str() {
        "model_dir" => cfg.model_dir = None,
        "dflash_dir" => cfg.dflash_dir = None,
        "no_dflash" => cfg.no_dflash = None,
        "no_mtp" => cfg.no_mtp = None,
        "host" => cfg.host = None,
        "port" => cfg.port = None,
        "kv_quant" => cfg.kv_quant = None,
        "ple_offload" => cfg.ple_offload = None,
        "ple_cache_mb" => cfg.ple_cache_mb = None,
        "vision" => cfg.vision = None,
        "ssd_cache_dir" => cfg.ssd_cache_dir = None,
        "ssd_max_gb" => cfg.ssd_max_gb = None,
        "hyprex" => cfg.hyprex = None,
        "hyprex_budget_gb" => cfg.hyprex_budget_gb = None,
        "chunk_tokens" => cfg.chunk_tokens = None,
        "memory_ceiling_gib" => cfg.memory_ceiling_gib = None,
        "allow_local_media" => cfg.allow_local_media = None,
        "reasoning" => cfg.reasoning = None,
        "temperature" => cfg.temperature = None,
        "top_p" => cfg.top_p = None,
        "top_k" => cfg.top_k = None,
        "presence_penalty" => cfg.presence_penalty = None,
        "check_updates" => cfg.check_updates = None,
        "voice_hotkey" => cfg.voice_hotkey = None,
        "voice_language" => cfg.voice_language = None,
        "voice_mode" => cfg.voice_mode = None,
        "voice_model_dir" => cfg.voice_model_dir = None,
        _ => {
            return Err(format!(
                "unknown config key '{key}'. Run `oxil config show` to list all keys."
            ));
        }
    }
    save(&cfg)?;
    println!("Cleared override '{k}' (back to auto/default).");
    Ok(())
}

/// Removes `~/.config/oxil/config.json`, restoring all defaults.
pub fn cmd_reset() -> Result<(), String> {
    let path = config_path();
    if path.is_file() {
        fs::remove_file(&path).map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
        println!(
            "Removed {} (all settings reset to defaults).",
            path.display()
        );
    } else {
        println!(
            "Already at defaults (no config file at {}).",
            path.display()
        );
    }
    Ok(())
}

fn src(env_key: &str, in_file: bool) -> &'static str {
    if std::env::var(env_key).is_ok_and(|v| !v.is_empty()) {
        "env"
    } else if in_file {
        "config"
    } else {
        "default"
    }
}

pub(crate) fn src_bool(env_key: &str, in_file: bool) -> &'static str {
    if parse_env_bool(env_key).is_some() {
        "env"
    } else if in_file {
        "config"
    } else {
        "default"
    }
}

fn validate_checkpoint_dir(raw: &str) -> Result<String, String> {
    let p = expand_tilde(raw);
    if !p.join("config.json").is_file() {
        return Err(format!("{} does not contain config.json", p.display()));
    }
    Ok(p.display().to_string())
}

fn parse_num<T: std::str::FromStr>(raw: &str, label: &str) -> Result<T, String> {
    raw.parse::<T>()
        .map_err(|_| format!("invalid {label} '{raw}'"))
}

fn parse_enum(raw: &str, label: &str, allowed: &[&str]) -> Result<String, String> {
    let v = raw.trim().to_ascii_lowercase();
    if allowed.contains(&v.as_str()) {
        Ok(v)
    } else {
        Err(format!(
            "invalid {label} '{raw}' (expected: {})",
            allowed.join(" | ")
        ))
    }
}

fn parse_bool(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("invalid boolean '{raw}' (expected: true | false)")),
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use crate::server::build_server_args;

    struct HyprexEnvGuard(Vec<(&'static str, Option<std::ffi::OsString>)>);
    impl HyprexEnvGuard {
        fn new(keys: &[&'static str]) -> Self {
            Self(keys.iter().map(|&k| (k, std::env::var_os(k))).collect())
        }
    }
    impl Drop for HyprexEnvGuard {
        fn drop(&mut self) {
            for (k, v) in self.0.drain(..).rev() {
                unsafe {
                    match v {
                        Some(val) => std::env::set_var(k, val),
                        None => std::env::remove_var(k),
                    }
                }
            }
        }
    }

    #[test]
    fn hyprex_config_and_server_args_roundtrip_and_respect_overrides() {
        let _env_lock = crate::tests::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = std::env::temp_dir().join(format!("oxil_cli_hyprex_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("Swift-Qwen4-35B-A3B-MLX-6bit");
        let cfg_file = root.join("config.json");
        assert!(fs::create_dir_all(&model_dir).is_ok());
        assert!(fs::write(model_dir.join("config.json"), "{}").is_ok());

        let _guard = HyprexEnvGuard::new(&[
            "OXIL_CONFIG_PATH",
            "OXIL_HYPREX",
            "OXIL_NO_HYPREX",
            "OXIL_HYPREX_BUDGET_GB",
        ]);
        unsafe {
            std::env::set_var("OXIL_CONFIG_PATH", &cfg_file);
            std::env::remove_var("OXIL_HYPREX");
            std::env::remove_var("OXIL_NO_HYPREX");
            std::env::remove_var("OXIL_HYPREX_BUDGET_GB");
        }

        assert!(cmd_set("hyprex", "invalid").is_err());
        assert!(cmd_set("hyprex_budget_gb", "0").is_err());
        assert!(cmd_set("hyprex_budget_gb", "-4").is_err());
        assert!(cmd_set("hyprex", "auto").is_ok());
        assert!(cmd_set("hyprex_budget_gb", "18.5").is_ok());

        let cfg = ServerConfig::from_env(None, None, Some(model_dir.clone()), None, false, false);
        assert_eq!(cfg.hyprex, "auto");
        assert_eq!(cfg.hyprex_budget_gb, Some(18.5));
        let args = build_server_args(&cfg, &[]).unwrap_or_default();
        assert!(args.windows(2).any(|w| w == ["--hyprex", "auto"]));
        assert!(args.windows(2).any(|w| w == ["--hyprex-budget-gb", "18.5"]));

        let extra = vec!["--hyprex-budget-gb".to_owned(), "24".to_owned()];
        let args_ov = build_server_args(&cfg, &extra).unwrap_or_default();
        assert_eq!(
            args_ov
                .iter()
                .filter(|a| a.as_str() == "--hyprex-budget-gb")
                .count(),
            1
        );

        assert!(cmd_set("hyprex", "off").is_ok());
        let cfg_off = ServerConfig::from_env(None, None, Some(model_dir), None, false, false);
        let args_off = build_server_args(&cfg_off, &[]).unwrap_or_default();
        assert!(args_off.windows(2).any(|w| w == ["--hyprex", "off"]));
        assert!(!args_off.iter().any(|a| a == "--hyprex-budget-gb"));

        assert!(cmd_unset("hyprex").is_ok());
        assert!(cmd_unset("hyprex_budget_gb").is_ok());
        let cleared = load();
        assert_eq!(cleared.hyprex, None);
        assert_eq!(cleared.hyprex_budget_gb, None);

        let _ = fs::remove_dir_all(&root);
    }
}
