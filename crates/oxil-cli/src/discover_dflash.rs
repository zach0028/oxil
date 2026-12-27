use super::{
    checkpoint_roots, collect_checkpoints, dedup_paths, is_dflash_checkpoint, resolve_model_dir,
};
use crate::gguf_pull::{
    collect_glimmer_files, is_glimmer_draft, is_glimmer_file, matches_glimmer_base,
};
use std::fs;
use std::path::{Path, PathBuf};

/// Resolves an optional `DFlash2` companion checkpoint compatible with the active model.
pub fn resolve_dflash_dir(cfg: &crate::server::ServerConfig) -> Option<PathBuf> {
    if cfg.no_dflash {
        return None;
    }
    let model = resolve_model_dir(cfg).ok();
    let matches = |d: &Path| {
        model.as_deref().map_or_else(
            || is_dflash_dir(d),
            |m| crate::server::dflash_matches_model(d, m),
        )
    };
    if let Some(dir) = &cfg.dflash_dir
        && matches(dir)
    {
        return Some(dir.clone());
    }
    if let Some(base) = model.as_deref().filter(|m| is_glimmer_file(m)) {
        return find_glimmer_draft(base);
    }
    if cfg.dflash_dir.is_some() {
        return None;
    }
    list_dflash_checkpoints().into_iter().find(|d| matches(d))
}

fn find_glimmer_draft(base: &Path) -> Option<PathBuf> {
    if !matches_glimmer_base(base) {
        return None;
    }
    let mut siblings = Vec::new();
    collect_glimmer_files(base.parent()?, 0, &mut siblings, is_glimmer_draft);
    siblings.sort();
    siblings.into_iter().next().or_else(|| {
        list_dflash_checkpoints()
            .into_iter()
            .find(|p| is_glimmer_draft(p))
    })
}

/// Scans standard checkpoint roots for all `DFlash2` draft checkpoints.
pub fn list_dflash_checkpoints() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for root in checkpoint_roots() {
        collect_checkpoints(&root, 3, &mut found, is_dflash_checkpoint);
        collect_glimmer_files(&root, 3, &mut found, is_glimmer_draft);
    }
    found.sort();
    dedup_paths(found)
}

/// Returns true if `dir` is a valid `DFlash2` draft directory or matching GGUF file.
pub fn is_dflash_dir(dir: &Path) -> bool {
    if is_glimmer_draft(dir) {
        return true;
    }
    let Ok(raw) = fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(&raw).is_ok_and(|val| is_dflash_checkpoint(dir, &val))
}
