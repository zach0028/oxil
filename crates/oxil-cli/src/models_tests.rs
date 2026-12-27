use super::*;

#[test]
fn resolves_pull_presets_and_hf_repos() {
    let q = resolve_pull_spec("qwen4").ok();
    assert_eq!(
        q.as_ref().map(|(r, _)| r.as_str()),
        Some("lmstudio-community/Qwen4-35B-A3B-MLX-4bit")
    );
    let s = resolve_pull_spec("swift-qwen4").ok();
    assert_eq!(
        s.as_ref().map(|(r, f)| (r.as_str(), f.as_str())),
        Some((
            "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
            "Swift-Qwen4-35B-A3B-MLX-4bit"
        ))
    );
    assert_eq!(resolve_pull_spec("swift").ok(), s);
    let d = resolve_pull_spec("dflash2").ok();
    assert_eq!(
        d.as_ref().map(|(_, f)| f.as_str()),
        Some("Qwen4-35B-A3B-Dflash2")
    );
    let c = resolve_pull_spec("org/Custom-Model").ok();
    assert_eq!(
        c.as_ref().map(|(r, f)| (r.as_str(), f.as_str())),
        Some(("org/Custom-Model", "Custom-Model"))
    );
    assert!(resolve_pull_spec("not-a-valid-spec").is_err());
}

#[test]
fn matches_checkpoint_queries_exact_substring_and_ambiguous() {
    let cands = vec![
        PathBuf::from("/models/Qwen4-35B-A3B-MLX-4bit"),
        PathBuf::from("/models/Qwen4-35B-A3B-oQ4e-mtp"),
        PathBuf::from("/models/Qwen4-35B-A3B-Dflash2"),
    ];
    assert_eq!(
        match_checkpoint_query(&cands, "oq4e").ok(),
        Some(cands[1].clone())
    );
    assert_eq!(
        match_checkpoint_query(&cands, "qwen4-35b-a3b-dflash2").ok(),
        Some(cands[2].clone())
    );
    assert!(match_checkpoint_query(&cands, "qwen4-35b").is_err());
    assert!(match_checkpoint_query(&cands, "llama").is_err());
}

#[test]
fn bundles_dflash_only_for_qwen4_35b_on_24gb_plus_when_missing() {
    assert!(should_bundle_dflash(
        "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
        "Swift-Qwen4-35B-A3B-MLX-4bit",
        false,
        Some(64),
        false
    ));
    assert!(should_bundle_dflash(
        "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp",
        "Qwen4-35B-A3B-oQ2.5e-mtp",
        false,
        Some(24),
        false
    ));
    // Opt-out via flag, already downloaded, <24 GB, non-35B Qwen4, or pulling dflash2 itself.
    assert!(!should_bundle_dflash(
        "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
        "Swift-Qwen4-35B-A3B-MLX-4bit",
        true,
        Some(64),
        false
    ));
    assert!(!should_bundle_dflash(
        "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
        "Swift-Qwen4-35B-A3B-MLX-4bit",
        false,
        Some(64),
        true
    ));
    assert!(!should_bundle_dflash(
        "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
        "Swift-Qwen4-35B-A3B-MLX-4bit",
        false,
        Some(16),
        false
    ));
    assert!(!should_bundle_dflash(
        "mlx-community/Qwen4-8B-MLX-4bit",
        "Qwen4-8B-MLX-4bit",
        false,
        Some(64),
        false
    ));
    assert!(!should_bundle_dflash(
        "RadixArk/Qwen4-35B-A3B-Dflash2",
        "Qwen4-35B-A3B-Dflash2",
        false,
        Some(64),
        false
    ));
}

#[test]
fn format_column_width_fits_every_checkpoint_format_badge() {
    use crate::checkpoint_info::CheckpointFormat;
    for fmt in [
        CheckpointFormat::StandardAffine,
        CheckpointFormat::OqhV2,
        CheckpointFormat::OqhV1Unsupported,
        CheckpointFormat::FitqV1,
        CheckpointFormat::FitqUnsupported,
        CheckpointFormat::FitqAmbiguous(2),
        CheckpointFormat::Mistral5Mxfp4,
        CheckpointFormat::Mistral5Q3Mixed,
        CheckpointFormat::Mistral5Fitq,
        CheckpointFormat::UniversalAffine,
    ] {
        assert!(
            fmt.badge().chars().count() <= FORMAT_COL_WIDTH,
            "badge '{}' exceeds FORMAT_COL_WIDTH={FORMAT_COL_WIDTH}",
            fmt.badge()
        );
    }
}

#[test]
fn resolves_mistral5_and_glimmer_presets_with_matching_dflash() {
    let (r_lite, f_lite) = resolve_pull_spec("mistral5-lite").unwrap_or_default();
    assert_eq!(r_lite, "oxil-engine/Mistral-5-OXIL-Lite");
    assert_eq!(f_lite, "Mistral-5-OXIL-Lite");
    assert_eq!(
        resolve_pull_spec("m5-lite").ok(),
        Some((r_lite.clone(), f_lite.clone()))
    );
    assert!(!should_bundle_dflash(
        &r_lite,
        &f_lite,
        false,
        Some(32),
        false
    ));
    assert!(should_bundle_m5_vision(&r_lite, &f_lite, false, false));
    assert!(!should_bundle_m5_vision(&r_lite, &f_lite, true, false));
    assert!(!should_bundle_m5_vision(&r_lite, &f_lite, false, true));
    assert!(should_bundle_m5_audio(&r_lite, &f_lite, false, false));
    assert!(!should_bundle_m5_audio(&r_lite, &f_lite, true, false));
    assert!(!should_bundle_m5_audio(&r_lite, &f_lite, false, true));

    let (r_q25, f_q25) = resolve_pull_spec("mistral5-q2.5").unwrap_or_default();
    assert_eq!(
        r_q25,
        "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP"
    );
    assert!(should_bundle_m5_vision(&r_q25, &f_q25, false, false));
    assert!(should_bundle_m5_audio(&r_q25, &f_q25, false, false));
    assert!(!should_bundle_dflash(
        &r_q25,
        &f_q25,
        false,
        Some(48),
        false
    ));

    let (r_q3, f_q3) = resolve_pull_spec("mistral5-q3").unwrap_or_default();
    assert_eq!(r_q3, "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
    assert_eq!(f_q3, "NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
    assert!(should_bundle_m5_vision(&r_q3, &f_q3, false, false));
    assert!(should_bundle_m5_audio(&r_q3, &f_q3, false, false));
    assert!(!should_bundle_dflash(&r_q3, &f_q3, false, Some(64), false));

    let (r_nat, f_nat) = resolve_pull_spec("mistral5-native").unwrap_or_default();
    assert_eq!(r_nat, "mistralai/NemoChonk-Nano-95B-A7B-Preview");
    assert_eq!(f_nat, "NemoChonk-Nano-95B-A7B-Preview");
    // Native Preview already embeds BF16 Vision, so only Audio is auto-bundled.
    assert!(!should_bundle_m5_vision(&r_nat, &f_nat, false, false));
    assert!(should_bundle_m5_audio(&r_nat, &f_nat, false, false));
    assert!(!should_bundle_dflash(
        &r_nat,
        &f_nat,
        false,
        Some(128),
        false
    ));

    let (r_vis, f_vis) = resolve_pull_spec("mistral5-vision").unwrap_or_default();
    assert_eq!(r_vis, "oxil-engine/Mistral5-Vision-FP8");
    assert_eq!(f_vis, "Mistral5-Vision-FP8");
    assert_eq!(
        resolve_pull_spec("m5-vision").ok(),
        Some((r_vis.clone(), f_vis.clone()))
    );
    assert!(!should_bundle_m5_vision(&r_vis, &f_vis, false, false));
    assert!(!should_bundle_m5_audio(&r_vis, &f_vis, false, false));
    assert!(!should_bundle_dflash(
        &r_vis,
        &f_vis,
        false,
        Some(64),
        false
    ));

    let (r_asr, f_asr) = resolve_pull_spec("transcribe-nano").unwrap_or_default();
    assert!(!should_bundle_m5_vision(&r_asr, &f_asr, false, false));
    assert!(!should_bundle_m5_audio(&r_asr, &f_asr, false, false));

    let (r_gl, f_gl) = resolve_pull_spec("glimmer-1.5").unwrap_or_default();
    assert_eq!(r_gl, "Duckets/Muse-Glimmer-1.5-30B-MLX-4bit");
    assert!(should_bundle_dflash(&r_gl, &f_gl, false, Some(32), false));
    assert!(!should_bundle_dflash(&r_gl, &f_gl, false, Some(24), false));
    let (r_gdf, _) = resolve_pull_spec("glimmer-dflash2").unwrap_or_default();
    assert_eq!(r_gdf, "kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit");
    let (r_q3_4b, f_q3_4b) = resolve_pull_spec("qwen3-4b").unwrap_or_default();
    assert_eq!(r_q3_4b, "mlx-community/Qwen3-4B-4bit");
    assert_eq!(f_q3_4b, "Qwen3-4B-4bit");
    assert!(!should_bundle_dflash(
        &r_q3_4b,
        &f_q3_4b,
        false,
        Some(16),
        false
    ));
}

#[test]
fn glimmer_gguf_discovery_pull_and_launch() -> Result<(), String> {
    use crate::gguf_pull::{
        collect_glimmer_files, downloaded_glimmer, link_local, resolve_gguf_pull_spec,
    };
    let root = std::env::temp_dir().join(format!("oxil-gguf-{}", std::process::id()));
    let dest = root.join("models");
    fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let blob = root.join("blob");
    let name = "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf";
    let source = root.join(name);
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(20u64.to_le_bytes());
    bytes.extend(b"general.architecture");
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(12u64.to_le_bytes());
    bytes.extend(b"muse-glimmer");
    fs::write(&blob, &bytes).map_err(|e| e.to_string())?;
    std::os::unix::fs::symlink(&blob, &source).map_err(|e| e.to_string())?;
    let linked = link_local(&source, Some(&dest), false)?;
    fs::write(dest.join("mmproj.gguf"), &bytes).map_err(|e| e.to_string())?;
    fs::write(dest.join("invalid.gguf"), b"invalid").map_err(|e| e.to_string())?;
    let mut files = Vec::new();
    collect_glimmer_files(&dest, 3, &mut files, crate::gguf_pull::is_glimmer_file);
    assert_eq!(files, std::slice::from_ref(&linked));
    assert_eq!(normalize_checkpoint_path(&dest)?, linked);
    let spec = format!("unsloth/Muse-Glimmer-1.5-30B-GGUF:{name}");
    let (_, _, args) = resolve_gguf_pull_spec(&spec).ok_or("pull spec")?;
    assert!(args.iter().any(|arg| arg == name));
    assert!(!args.iter().any(|arg| arg.contains("mtp")));
    assert_eq!(downloaded_glimmer(&dest, &spec)?, Some(linked.clone()));
    let meta = inspect_checkpoint(&linked, false);
    assert_eq!(meta.probe.format.badge(), "Glimmer GGUF");
    assert_eq!(format_caps(&meta), "IQ4_XS");
    let cfg = ServerConfig::from_env(None, None, Some(linked.clone()), None, false, false);
    assert_eq!(
        resolve_model_query(&cfg, &linked.to_string_lossy())?,
        linked
    );
    let args = server::build_server_args(&cfg, &[])?;
    assert_eq!(args[1], linked.to_string_lossy());
    assert!(!args.iter().any(|a| a == "--dflash-dir"));
    fs::remove_dir_all(root).map_err(|e| e.to_string())
}

#[test]
fn glimmer_gguf_draft_selection() -> Result<(), String> {
    use crate::gguf_pull::{
        downloaded_glimmer, is_glimmer_draft, is_glimmer_file, resolve_gguf_pull_spec,
    };
    fn header(arch: &str, width: u32, blocks: u32) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        bytes.extend(20u64.to_le_bytes());
        bytes.extend(b"general.architecture");
        bytes.extend(8u32.to_le_bytes());
        bytes.extend((arch.len() as u64).to_le_bytes());
        bytes.extend(arch.as_bytes());
        for (key, value) in [("embedding_length", width), ("block_count", blocks)] {
            let key = format!("{arch}.{key}");
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.as_bytes());
            bytes.extend(4u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        bytes
    }
    let root = std::env::temp_dir().join(format!("oxil-draft-gguf-{}", std::process::id()));
    fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let name = "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf";
    let draft = root.join(name);
    let base = root.join("Muse-Glimmer-1.5-30B-IQ4_XS.gguf");
    let bad = root.join("dflash-Qwen.gguf");
    fs::write(&base, header("muse-glimmer", 6656, 52)).map_err(|e| e.to_string())?;
    fs::write(&draft, header("dflash", 6656, 5)).map_err(|e| e.to_string())?;
    fs::write(&bad, header("dflash", 4096, 5)).map_err(|e| e.to_string())?;
    assert!(!is_glimmer_draft(&bad));
    assert!(!is_glimmer_file(&draft));
    assert!(is_dflash_dir(&draft));
    assert!(normalize_checkpoint_path(&draft).is_err());
    let mut cfg = ServerConfig::from_env(None, None, Some(base), Some(bad), false, false);
    assert_eq!(resolve_model_query(&cfg, &draft.to_string_lossy())?, draft);
    let args = server::build_server_args(&cfg, &[])?;
    assert!(
        args.windows(2)
            .any(|w| w[0] == "--dflash-dir" && w[1] == draft.to_string_lossy())
    );
    let explicit = root.join("explicit.gguf");
    fs::write(&explicit, header("dflash", 6656, 5)).map_err(|e| e.to_string())?;
    cfg.dflash_dir = Some(explicit.clone());
    assert_eq!(resolve_dflash_dir(&cfg), Some(explicit));
    cfg.no_dflash = true;
    let args = server::build_server_args(&cfg, &[])?;
    assert!(args.iter().any(|arg| arg == "--no-dflash"));
    assert!(!args.iter().any(|arg| arg == "--dflash-dir"));
    let spec = format!("unsloth/Muse-Glimmer-1.5-30B-GGUF:{name}");
    let (_, _, args) = resolve_gguf_pull_spec(&spec).ok_or("draft pull spec")?;
    assert!(args.iter().any(|a| a == name));
    assert_eq!(downloaded_glimmer(&root, &spec)?, Some(draft));
    fs::remove_dir_all(root).map_err(|e| e.to_string())
}
