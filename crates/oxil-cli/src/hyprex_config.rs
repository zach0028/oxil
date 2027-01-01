//! Per-model and global HYPREX split configuration (`oxil config`, Issue #112).
//!
//! Keeps `user_config.rs` and `server.rs` under the 800-line limit while supporting:
//! - Global overrides: `hyprex_pinned_layers`, `hyprex_arena_slots`
//! - Per-model overrides keyed by checkpoint directory name (case-insensitive):
//!   `hyprex_budget_gb:<model>`, `hyprex_pinned_layers:<model>`, `hyprex_arena_slots:<model>`.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::server::{ServerConfig, has_cli_flag};
use crate::user_config::{self, UserConfig};

/// Per-model HYPREX RAM/split overrides persisted under `config.json::hyprex_models`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ModelHyprexConfig {
    /// Explicit HYPREX RAM budget cap in GiB for this model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_gb: Option<f64>,
    /// Explicit pinned MoE layer count for this model (`0` = arena-only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pinned_layers: Option<u32>,
    /// Explicit LRU arena slot count for this model (`0` = disabled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arena_slots: Option<u32>,
}

impl ModelHyprexConfig {
    /// Returns `true` when all per-model overrides are empty.
    pub const fn is_empty(&self) -> bool {
        self.budget_gb.is_none() && self.pinned_layers.is_none() && self.arena_slots.is_none()
    }
}

/// Resolved effective HYPREX overrides for a specific checkpoint directory.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EffectiveHyprexOverrides {
    pub budget_gb: Option<f64>,
    pub pinned_layers: Option<u32>,
    pub arena_slots: Option<u32>,
}

fn env_str(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

fn env_u32(key: &str) -> Option<u32> {
    env_str(key).and_then(|s| s.parse::<u32>().ok())
}

fn env_f64_gb(key: &str) -> Option<f64> {
    env_str(key)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1024.0)
}

/// Extracts the normalized model key (directory basename) from a checkpoint path.
pub fn model_key_from_dir(model_dir: &Path) -> Option<String> {
    model_dir
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Finds a per-model HYPREX entry matching `model_name` (exact or case-insensitive).
pub fn find_model_entry<'a>(
    cfg: &'a UserConfig,
    model_name: &str,
) -> Option<&'a ModelHyprexConfig> {
    if let Some(exact) = cfg.hyprex_models.get(model_name) {
        return Some(exact);
    }
    let needle = model_name.to_ascii_lowercase();
    cfg.hyprex_models
        .iter()
        .find(|(k, _)| k.to_ascii_lowercase() == needle)
        .map(|(_, v)| v)
}

fn find_model_key_ci(cfg: &UserConfig, model_name: &str) -> Option<String> {
    if cfg.hyprex_models.contains_key(model_name) {
        return Some(model_name.to_owned());
    }
    let needle = model_name.to_ascii_lowercase();
    cfg.hyprex_models
        .keys()
        .find(|k| k.to_ascii_lowercase() == needle)
        .cloned()
}

/// Resolves effective HYPREX overrides for `model_dir`:
/// precedence is `OXIL_HYPREX_*` env > per-model `config.json` > global `config.json`.
pub fn resolve_for_model(
    active: &ServerConfig,
    saved: &UserConfig,
    model_dir: &Path,
) -> EffectiveHyprexOverrides {
    let per_model = model_key_from_dir(model_dir).and_then(|name| find_model_entry(saved, &name));
    let budget_gb = env_f64_gb("OXIL_HYPREX_BUDGET_GB")
        .or_else(|| per_model.and_then(|m| m.budget_gb))
        .or(active.hyprex_budget_gb);
    let pinned_layers = env_u32("OXIL_HYPREX_PINNED_LAYERS")
        .or_else(|| per_model.and_then(|m| m.pinned_layers))
        .or(active.hyprex_pinned_layers);
    let arena_slots = env_u32("OXIL_HYPREX_ARENA_SLOTS")
        .or_else(|| per_model.and_then(|m| m.arena_slots))
        .or(active.hyprex_arena_slots);
    EffectiveHyprexOverrides {
        budget_gb,
        pinned_layers,
        arena_slots,
    }
}

/// Appends `--hyprex-budget-gb`, `--hyprex-pinned-layers`, and `--hyprex-arena-slots` when active
/// and not already overridden in `extra_args`.
pub fn append_hyprex_args(
    args: &mut Vec<String>,
    cfg: &ServerConfig,
    model_dir: &Path,
    extra_args: &[String],
) {
    if cfg.hyprex == "off" {
        return;
    }
    let saved = user_config::load();
    let eff = resolve_for_model(cfg, &saved, model_dir);
    if !has_cli_flag(extra_args, "--hyprex-budget-gb")
        && let Some(gb) = eff.budget_gb
    {
        args.extend(["--hyprex-budget-gb".to_owned(), format!("{gb}")]);
    }
    if !has_cli_flag(extra_args, "--hyprex-pinned-layers")
        && let Some(pinned) = eff.pinned_layers
    {
        args.extend(["--hyprex-pinned-layers".to_owned(), pinned.to_string()]);
    }
    if !has_cli_flag(extra_args, "--hyprex-arena-slots")
        && let Some(slots) = eff.arena_slots
    {
        args.extend(["--hyprex-arena-slots".to_owned(), slots.to_string()]);
    }
}

fn split_hyprex_key(raw_key: &str) -> (String, Option<String>) {
    let trimmed = raw_key.trim();
    if let Some((prefix, model)) = trimmed.split_once(':') {
        let p = prefix.trim().to_ascii_lowercase().replace('-', "_");
        let m = model.trim();
        let model_opt = (!m.is_empty()).then(|| m.to_owned());
        (p, model_opt)
    } else {
        (trimmed.to_ascii_lowercase().replace('-', "_"), None)
    }
}

fn parse_budget_gb(value: &str) -> Result<f64, String> {
    let v: f64 = value
        .trim()
        .parse()
        .map_err(|_| format!("invalid hyprex_budget_gb '{value}'"))?;
    if !v.is_finite() || v <= 0.0 || v > 1024.0 {
        return Err("hyprex_budget_gb must be in (0, 1024]".to_owned());
    }
    Ok(v)
}

fn parse_pinned_layers(value: &str) -> Result<u32, String> {
    let v: u32 = value
        .trim()
        .parse()
        .map_err(|_| format!("invalid hyprex_pinned_layers '{value}'"))?;
    if v > 256 {
        return Err("hyprex_pinned_layers must be in 0..=256".to_owned());
    }
    Ok(v)
}

fn parse_arena_slots(value: &str) -> Result<u32, String> {
    let v: u32 = value
        .trim()
        .parse()
        .map_err(|_| format!("invalid hyprex_arena_slots '{value}'"))?;
    if v > 262_144 {
        return Err("hyprex_arena_slots must be in 0..=262144".to_owned());
    }
    Ok(v)
}

/// Attempts to handle `hyprex_pinned_layers`, `hyprex_arena_slots`, or per-model `hyprex_*:<model>`
/// in `oxil config set`. Returns `Ok(None)` if `raw_key` is not a HYPREX split/per-model key.
pub fn try_set(cfg: &mut UserConfig, raw_key: &str, value: &str) -> Result<Option<String>, String> {
    let (prefix, model) = split_hyprex_key(raw_key);
    match (prefix.as_str(), model) {
        ("hyprex_pinned_layers", None) => {
            cfg.hyprex_pinned_layers = Some(parse_pinned_layers(value)?);
            Ok(Some(prefix))
        }
        ("hyprex_arena_slots", None) => {
            cfg.hyprex_arena_slots = Some(parse_arena_slots(value)?);
            Ok(Some(prefix))
        }
        ("hyprex_budget_gb" | "hyprex_pinned_layers" | "hyprex_arena_slots", Some(m)) => {
            let map_key = find_model_key_ci(cfg, &m).unwrap_or(m);
            let entry = cfg.hyprex_models.entry(map_key.clone()).or_default();
            match prefix.as_str() {
                "hyprex_budget_gb" => entry.budget_gb = Some(parse_budget_gb(value)?),
                "hyprex_pinned_layers" => entry.pinned_layers = Some(parse_pinned_layers(value)?),
                "hyprex_arena_slots" => entry.arena_slots = Some(parse_arena_slots(value)?),
                _ => {}
            }
            Ok(Some(format!("{prefix}:{map_key}")))
        }
        _ => Ok(None),
    }
}

/// Attempts to handle `hyprex_pinned_layers`, `hyprex_arena_slots`, or per-model `hyprex_*:<model>`
/// in `oxil config unset`. Returns `None` if `raw_key` is not handled here.
pub fn try_unset(cfg: &mut UserConfig, raw_key: &str) -> Option<String> {
    let (prefix, model) = split_hyprex_key(raw_key);
    match (prefix.as_str(), model) {
        ("hyprex_pinned_layers", None) => {
            cfg.hyprex_pinned_layers = None;
            Some(prefix)
        }
        ("hyprex_arena_slots", None) => {
            cfg.hyprex_arena_slots = None;
            Some(prefix)
        }
        ("hyprex_budget_gb" | "hyprex_pinned_layers" | "hyprex_arena_slots", Some(m)) => {
            if let Some(map_key) = find_model_key_ci(cfg, &m) {
                if let Some(entry) = cfg.hyprex_models.get_mut(&map_key) {
                    match prefix.as_str() {
                        "hyprex_budget_gb" => entry.budget_gb = None,
                        "hyprex_pinned_layers" => entry.pinned_layers = None,
                        "hyprex_arena_slots" => entry.arena_slots = None,
                        _ => {}
                    }
                    if entry.is_empty() {
                        cfg.hyprex_models.remove(&map_key);
                    }
                }
                Some(format!("{prefix}:{map_key}"))
            } else {
                Some(format!("{prefix}:{m}"))
            }
        }
        _ => None,
    }
}

/// Formats global HYPREX split rows plus any saved per-model HYPREX rows for `oxil config show`.
pub fn format_show_rows(
    active: &ServerConfig,
    saved: &UserConfig,
) -> Vec<(String, String, String)> {
    let mut rows = Vec::new();
    let pin_val = active
        .hyprex_pinned_layers
        .map_or_else(|| "auto".to_owned(), |v| v.to_string());
    let pin_src = if env_str("OXIL_HYPREX_PINNED_LAYERS").is_some() {
        "env"
    } else if saved.hyprex_pinned_layers.is_some() {
        "config"
    } else {
        "default"
    };
    rows.push((
        "hyprex_pinned_layers".to_owned(),
        pin_val,
        pin_src.to_owned(),
    ));

    let slots_val = active
        .hyprex_arena_slots
        .map_or_else(|| "auto".to_owned(), |v| v.to_string());
    let slots_src = if env_str("OXIL_HYPREX_ARENA_SLOTS").is_some() {
        "env"
    } else if saved.hyprex_arena_slots.is_some() {
        "config"
    } else {
        "default"
    };
    rows.push((
        "hyprex_arena_slots".to_owned(),
        slots_val,
        slots_src.to_owned(),
    ));

    for (model, mcfg) in &saved.hyprex_models {
        let mut parts = Vec::new();
        if let Some(gb) = mcfg.budget_gb {
            parts.push(format!("budget={gb}GiB"));
        }
        if let Some(p) = mcfg.pinned_layers {
            parts.push(format!("pinned={p}"));
        }
        if let Some(s) = mcfg.arena_slots {
            parts.push(format!("slots={s}"));
        }
        if !parts.is_empty() {
            rows.push((
                format!("hyprex:{model}"),
                parts.join(", "),
                "config".to_owned(),
            ));
        }
    }
    rows
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use std::fs;

    use super::*;
    use crate::server::build_server_args;
    use crate::user_config::{cmd_set, cmd_unset};

    struct EnvGuard(Vec<(&'static str, Option<std::ffi::OsString>)>);
    impl EnvGuard {
        fn new(keys: &[&'static str]) -> Self {
            Self(keys.iter().map(|&k| (k, std::env::var_os(k))).collect())
        }
    }
    impl Drop for EnvGuard {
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
    fn per_model_hyprex_overrides_global_and_env_overrides_per_model() {
        let _env_lock = crate::tests::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = std::env::temp_dir().join(format!("oxil_hyprex_model_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let qwen_dir = root.join("Qwen4-35B-A3B-oQ6e-mtp");
        let other_dir = root.join("Mistral-5-MLX-4bit");
        let cfg_file = root.join("config.json");
        assert!(fs::create_dir_all(&qwen_dir).is_ok());
        assert!(fs::create_dir_all(&other_dir).is_ok());
        assert!(fs::write(qwen_dir.join("config.json"), "{}").is_ok());
        assert!(fs::write(other_dir.join("config.json"), "{}").is_ok());

        let _guard = EnvGuard::new(&[
            "OXIL_CONFIG_PATH",
            "OXIL_HYPREX",
            "OXIL_NO_HYPREX",
            "OXIL_HYPREX_BUDGET_GB",
            "OXIL_HYPREX_PINNED_LAYERS",
            "OXIL_HYPREX_ARENA_SLOTS",
        ]);
        unsafe {
            std::env::set_var("OXIL_CONFIG_PATH", &cfg_file);
            std::env::remove_var("OXIL_HYPREX");
            std::env::remove_var("OXIL_NO_HYPREX");
            std::env::remove_var("OXIL_HYPREX_BUDGET_GB");
            std::env::remove_var("OXIL_HYPREX_PINNED_LAYERS");
            std::env::remove_var("OXIL_HYPREX_ARENA_SLOTS");
        }

        // Validation guards
        assert!(cmd_set("hyprex_pinned_layers", "999").is_err());
        assert!(cmd_set("hyprex_arena_slots", "999999").is_err());
        assert!(cmd_set("hyprex_budget_gb:Qwen4-35B-A3B-oQ6e-mtp", "0").is_err());

        // Set global + per-model (Issue #112 sweet spot: 2 pinned + 6300 slots for Qwen4)
        assert!(cmd_set("hyprex_pinned_layers", "1").is_ok());
        assert!(cmd_set("hyprex_pinned_layers:Qwen4-35B-A3B-oQ6e-mtp", "2").is_ok());
        assert!(cmd_set("hyprex_arena_slots:qwen4-35b-a3b-oq6e-mtp", "6300").is_ok());
        assert!(cmd_set("hyprex_budget_gb:Qwen4-35B-A3B-oQ6e-mtp", "15.5").is_ok());

        let qwen_cfg =
            ServerConfig::from_env(None, None, Some(qwen_dir.clone()), None, false, false);
        let qwen_args = build_server_args(&qwen_cfg, &[]).unwrap_or_default();
        assert!(
            qwen_args
                .windows(2)
                .any(|w| w == ["--hyprex-pinned-layers", "2"])
        );
        assert!(
            qwen_args
                .windows(2)
                .any(|w| w == ["--hyprex-arena-slots", "6300"])
        );
        assert!(
            qwen_args
                .windows(2)
                .any(|w| w == ["--hyprex-budget-gb", "15.5"])
        );

        // Other model falls back to global (pinned=1, no slots/budget)
        let other_cfg = ServerConfig::from_env(None, None, Some(other_dir), None, false, false);
        let other_args = build_server_args(&other_cfg, &[]).unwrap_or_default();
        assert!(
            other_args
                .windows(2)
                .any(|w| w == ["--hyprex-pinned-layers", "1"])
        );
        assert!(!other_args.iter().any(|a| a == "--hyprex-arena-slots"));
        assert!(!other_args.iter().any(|a| a == "--hyprex-budget-gb"));

        // Env overrides per-model
        unsafe {
            std::env::set_var("OXIL_HYPREX_PINNED_LAYERS", "0");
        }
        let env_cfg =
            ServerConfig::from_env(None, None, Some(qwen_dir.clone()), None, false, false);
        let env_args = build_server_args(&env_cfg, &[]).unwrap_or_default();
        assert!(
            env_args
                .windows(2)
                .any(|w| w == ["--hyprex-pinned-layers", "0"])
        );
        unsafe {
            std::env::remove_var("OXIL_HYPREX_PINNED_LAYERS");
        }

        // Extra CLI args override without duplicates
        let cli_ov = build_server_args(
            &qwen_cfg,
            &["--hyprex-pinned-layers".to_owned(), "4".to_owned()],
        )
        .unwrap_or_default();
        assert_eq!(
            cli_ov
                .iter()
                .filter(|a| a.as_str() == "--hyprex-pinned-layers")
                .count(),
            1
        );

        // Unset cleans up empty per-model entry
        assert!(cmd_unset("hyprex_pinned_layers:Qwen4-35B-A3B-oQ6e-mtp").is_ok());
        assert!(cmd_unset("hyprex_arena_slots:Qwen4-35B-A3B-oQ6e-mtp").is_ok());
        assert!(cmd_unset("hyprex_budget_gb:Qwen4-35B-A3B-oQ6e-mtp").is_ok());
        assert!(user_config::load().hyprex_models.is_empty());

        let _ = fs::remove_dir_all(&root);
    }
}
