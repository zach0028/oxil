//! End-to-end conformance, security, architecture, pool, prefix-cache isolation, and Axum
//! HTTP integration tests for `oxil-mongrelkv`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::body::Bytes;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use mongrelkv::{
    BaseFingerprint, CascadeStatePage, KvQuantKind, MHSP_INDEXER_RING_ENTRIES, MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_KV,
    MemoryPageManifest, MkkvLayer, MkkvPage, MongrelKvScope, Qwen4StatePage, RopeStyle,
    encode_mkkv_v2_with_options, quantize_mkkv_tensor, rebase_rope_keys_f32, sha256_hex,
};
use oxil_mongrelkv::{
    CascadeCpuCache, CascadeTargetGeometry, HydratedPrefixPlan, HydrationDType,
    IsolatedPrefixCache, LayerAttentionKind, MongrelKvPageObject, MongrelKvPageSpec,
    MongrelKvProps, MongrelKvRequestInput, MongrelKvServerConfig, OxilMongrelKvError,
    OxilTargetArchitecture, Qwen4CpuCache, Qwen4TargetGeometry, SparseKvCpuPool,
    UniversalTargetGeometry, compute_system_prompt_sha256_from_openai_json,
    escape_standard_cache_key, extract_mhsp_raw_index_tail, f32_to_act_bytes_checked,
    handle_delete_page, handle_put_page, load_and_hydrate_pages, load_and_hydrate_pages_with_dtype,
    mongrel_kv_error_response, resolve_anthropic_mongrel_kv, resolve_mongrelkv_max_tokens,
    resolve_openai_mongrel_kv, trailing_ple_token_history,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "oxil_mongrelkv_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn conformance_dir_from_cargo_metadata() -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let output = std::process::Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--format-version",
            "1",
            "--offline",
            "--manifest-path",
        ])
        .arg(&manifest)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let meta: Value = serde_json::from_slice(&output.stdout).ok()?;
    let packages = meta.get("packages")?.as_array()?;
    for pkg in packages {
        if pkg.get("name").and_then(Value::as_str) == Some("mongrelkv") {
            let mp = pkg.get("manifest_path").and_then(Value::as_str)?;
            let candidate = Path::new(mp).parent()?.parent()?.join("conformance");
            if candidate.join("vectors.json").is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn conformance_dir() -> PathBuf {
    static RESOLVED: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    if let Ok(env_dir) = std::env::var("MONGRELKV_CONFORMANCE_DIR")
        && !env_dir.trim().is_empty()
    {
        return PathBuf::from(env_dir);
    }
    RESOLVED
        .get_or_init(|| {
            if let Some(dir) = conformance_dir_from_cargo_metadata() {
                return dir;
            }
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../mongrelkv/conformance")
        })
        .clone()
}

fn load_vectors_json() -> Result<(PathBuf, Value), Box<dyn std::error::Error>> {
    let dir = conformance_dir();
    let raw = fs::read_to_string(dir.join("vectors.json"))?;
    let val: Value = serde_json::from_str(&raw)?;
    Ok((dir, val))
}

fn f32_le_sha256(vals: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn htd_to_thd(htd: &[f32], n_kv: usize, n_tokens: usize, hd: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; htd.len()];
    for t in 0..n_tokens {
        for h in 0..n_kv {
            let src = (h * n_tokens + t) * hd;
            let dst = (t * n_kv + h) * hd;
            out[dst..dst + hd].copy_from_slice(&htd[src..src + hd]);
        }
    }
    out
}

fn read_f32_file(path: &Path) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("f32 fixture '{}' length not divisible by 4", path.display()).into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

#[test]
fn conformance_all_11_positive_vectors_hydrate_bit_exact() -> Result<(), Box<dyn std::error::Error>>
{
    let (conf_dir, vectors) = load_vectors_json()?;
    let positive = vectors["positive"]
        .as_array()
        .ok_or("missing positive array in vectors.json")?;
    assert_eq!(positive.len(), 11);

    let mut cfg = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir.clone()])?;
    cfg.strict_bolt_geometry = true;

    let mut mkkv_count = 0usize;
    let mut mhsp_count = 0usize;
    let mut chsp_count = 0usize;

    for entry in positive {
        let id = entry["id"].as_str().ok_or("missing id")?;
        let fmt = entry["format"].as_str().ok_or("missing format")?;
        let rel_path = entry["path"].as_str().ok_or("missing path")?;
        let expected_crc = u32::try_from(entry["crc32"].as_u64().ok_or("missing crc32")?)?;
        let expected_sha = entry["sha256"].as_str().ok_or("missing sha256")?.to_owned();

        let spec = MongrelKvPageSpec::Object(MongrelKvPageObject {
            path: rel_path.to_owned(),
            page_handle: None,
            manifest_path: None,
            raw_path: None,
            pos_offset: None,
            expected_crc32: Some(expected_crc),
            expected_sha256: Some(expected_sha),
            expected_system_prompt_sha256: None,
            expected_base_fingerprint: None,
            tenant_id: Some(format!("tenant-{id}")),
        });

        match fmt {
            "MKKV" => {
                mkkv_count += 1;
                let bolt = UniversalTargetGeometry::bolt_e4b_default();
                let target = OxilTargetArchitecture::Universal(bolt.clone());
                let plan = load_and_hydrate_pages(&cfg, &target, &[spec], None)?;
                let HydratedPrefixPlan::SparseMkkv(sparse) = plan else {
                    return Err(format!("{id}: expected SparseMkkv plan").into());
                };
                assert!(sparse.isolation.salt.starts_with("mongrelkv:"));
                assert!(sparse.isolation.bypass_prefix_cache);
                assert!(sparse.isolation.skip_cache_insert);
                assert!(sparse.isolation.skip_ssd_hypic);

                // Reassemble flat K then V across layers in [T, H, D] order to match vectors.json hash.
                let mut all_f32 = Vec::new();
                for layer in &sparse.layers {
                    let k_thd = htd_to_thd(
                        &layer.k_h_t_d,
                        usize::from(sparse.n_kv_heads),
                        sparse.total_tokens as usize,
                        usize::from(layer.head_dim),
                    );
                    let v_thd = htd_to_thd(
                        &layer.v_h_t_d,
                        usize::from(sparse.n_kv_heads),
                        sparse.total_tokens as usize,
                        usize::from(layer.head_dim),
                    );
                    all_f32.extend_from_slice(&k_thd);
                    all_f32.extend_from_slice(&v_thd);
                }
                let expected_dq_sha = entry["dequant_f32_le_sha256"]
                    .as_str()
                    .ok_or("missing dequant_f32_le_sha256")?;
                assert_eq!(
                    f32_le_sha256(&all_f32),
                    expected_dq_sha,
                    "{id}: dequantized f32 SHA-256 mismatch"
                );
                let first8 = entry["dequant_f32_first8"]
                    .as_array()
                    .ok_or("missing dequant_f32_first8")?;
                for (i, v) in first8.iter().enumerate() {
                    let exp = v.as_f64().ok_or("first8 not f64")?;
                    assert_eq!(
                        f64::from(all_f32[i]).to_bits(),
                        exp.to_bits(),
                        "{id}: first8[{i}] bit mismatch"
                    );
                }

                // Inject into SparseKvCpuPool and verify SWA non-pollution + zero-scrub.
                let mut pool = SparseKvCpuPool::new(&bolt);
                pool.inject_sparse(&sparse)?;
                assert_eq!(pool.logical_pos, sparse.total_tokens);
                assert_eq!(pool.swa_skip_tokens, sparse.total_tokens);
                if entry["scope"].as_str() == Some("fa_5_11_17_23") {
                    assert_eq!(sparse.unpopulated_swa_layers.len(), 20);
                    for &swa_id in &sparse.unpopulated_swa_layers {
                        let slot = &pool.layers[usize::from(swa_id)];
                        assert!(!slot.is_global);
                        assert_eq!(slot.populated_tokens, 0);
                        assert_eq!(slot.k.len(), 0);
                        assert_eq!(slot.v.len(), 0);
                    }
                    for &gid in &[5u16, 11, 17, 23] {
                        let slot = &pool.layers[usize::from(gid)];
                        assert!(slot.is_global);
                        assert_eq!(slot.populated_tokens, sparse.total_tokens);
                        assert_eq!(
                            slot.k.len(),
                            usize::from(sparse.n_kv_heads) * (sparse.total_tokens as usize) * 512
                        );
                    }
                }
                pool.scrub();
                assert_eq!(pool.logical_pos, 0);
                assert!(pool.layers.iter().all(|l| l.k.is_empty() && l.v.is_empty()));

                // Verify atomic two-phase staging: a corrupted NaN layer must leave pool unmodified.
                let mut bad_sparse = sparse.clone();
                bad_sparse.layers[0].k_h_t_d[0] = f32::NAN;
                assert!(pool.inject_sparse(&bad_sparse).is_err());
                assert_eq!(pool.logical_pos, 0);
                assert!(pool.layers.iter().all(|l| l.k.is_empty() && l.v.is_empty()));
            }
            "MHSP" => {
                mhsp_count += 1;
                let raw = fs::read(conf_dir.join(rel_path))?;
                let decoded = Qwen4StatePage::decode(&raw)?;
                let target =
                    OxilTargetArchitecture::Qwen4Moe(Qwen4TargetGeometry::from_mhsp_page(&decoded));
                let plan = load_and_hydrate_pages(&cfg, &target, &[spec], None)?;
                let HydratedPrefixPlan::Qwen4Mhsp(mhsp) = plan else {
                    return Err(format!("{id}: expected Qwen4Mhsp plan").into());
                };
                let mut kv_all = Vec::new();
                for q in &mhsp.qsa_layers {
                    let k_thd = htd_to_thd(
                        &q.k_h_t_d,
                        mhsp.n_kv_heads as usize,
                        mhsp.n_pos as usize,
                        mhsp.head_dim as usize,
                    );
                    let v_thd = htd_to_thd(
                        &q.v_h_t_d,
                        mhsp.n_kv_heads as usize,
                        mhsp.n_pos as usize,
                        mhsp.head_dim as usize,
                    );
                    kv_all.extend_from_slice(&k_thd);
                    kv_all.extend_from_slice(&v_thd);
                }
                let mut state_all = Vec::new();
                for g in &mhsp.gdn_layers {
                    if let Some(ref st) = g.recurrent_state {
                        state_all.extend_from_slice(st);
                    }
                }
                assert_eq!(
                    f32_le_sha256(&kv_all),
                    entry["decoded_kv_f32_le_sha256"]
                        .as_str()
                        .ok_or("missing kv sha")?,
                    "{id}: MHSP KV SHA-256 mismatch"
                );
                assert_eq!(
                    f32_le_sha256(&state_all),
                    entry["decoded_state_f32_le_sha256"]
                        .as_str()
                        .ok_or("missing state sha")?,
                    "{id}: MHSP GDN recurrent state SHA-256 mismatch"
                );
                assert_eq!(
                    f32_le_sha256(&mhsp.ple_conv),
                    entry["ple_conv_f32_le_sha256"]
                        .as_str()
                        .ok_or("missing ple sha")?,
                    "{id}: MHSP PLE conv SHA-256 mismatch"
                );

                let mut cache = Qwen4CpuCache::default();
                cache.hydrate_from_mhsp(&mhsp)?;
                assert_eq!(cache.offset, mhsp.n_pos);
                assert_eq!(cache.gdn_states.len(), mhsp.gdn_layers.len());
                assert_eq!(cache.qsa_states.len(), mhsp.qsa_layers.len());
                cache.scrub();
                assert_eq!(cache.offset, 0);
                assert!(cache.gdn_states.is_empty());
                assert!(cache.qsa_states.is_empty());
            }
            "CHSP" => {
                chsp_count += 1;
                let raw = fs::read(conf_dir.join(rel_path))?;
                let decoded = CascadeStatePage::decode(&raw)?;
                let target = OxilTargetArchitecture::Cascade3(
                    CascadeTargetGeometry::from_chsp_page(&decoded),
                );
                let plan = load_and_hydrate_pages(&cfg, &target, &[spec], None)?;
                let HydratedPrefixPlan::CascadeChsp(chsp) = plan else {
                    return Err(format!("{id}: expected CascadeChsp plan").into());
                };
                assert_eq!(
                    chsp.rope_dim, 0,
                    "{id}: pure-NoPE rope_dim=0 must be preserved"
                );
                let mut kv_all = Vec::new();
                for a in &chsp.attn_layers {
                    let k_thd = htd_to_thd(
                        &a.k_h_t_d,
                        chsp.n_kv_heads as usize,
                        chsp.n_pos as usize,
                        chsp.head_dim as usize,
                    );
                    let v_thd = htd_to_thd(
                        &a.v_h_t_d,
                        chsp.n_kv_heads as usize,
                        chsp.n_pos as usize,
                        chsp.head_dim as usize,
                    );
                    kv_all.extend_from_slice(&k_thd);
                    kv_all.extend_from_slice(&v_thd);
                }
                let mut ssm_all = Vec::new();
                for m in &chsp.mamba_layers {
                    ssm_all.extend_from_slice(&m.ssm_state);
                }
                assert_eq!(
                    f32_le_sha256(&kv_all),
                    entry["decoded_kv_f32_le_sha256"]
                        .as_str()
                        .ok_or("missing chsp kv sha")?,
                    "{id}: CHSP KV SHA-256 mismatch"
                );
                assert_eq!(
                    f32_le_sha256(&ssm_all),
                    entry["decoded_ssm_f32_le_sha256"]
                        .as_str()
                        .ok_or("missing chsp ssm sha")?,
                    "{id}: CHSP SSM SHA-256 mismatch"
                );
                assert_eq!(
                    f32_le_sha256(&chsp.last_hidden),
                    entry["last_hidden_f32_le_sha256"]
                        .as_str()
                        .ok_or("missing last_hidden sha")?,
                    "{id}: CHSP last_hidden SHA-256 mismatch"
                );

                let mut cache = CascadeCpuCache::default();
                cache.hydrate_from_chsp(&chsp)?;
                assert_eq!(cache.offset, chsp.n_pos);
                assert_eq!(cache.rope_dim, 0);
                assert_eq!(cache.mamba_states.len(), chsp.mamba_layers.len());
                cache.scrub();
                assert_eq!(cache.offset, 0);
                assert_eq!(cache.mamba_states.len(), 0);
            }
            other => return Err(format!("unexpected format {other}").into()),
        }
    }

    assert_eq!((mkkv_count, mhsp_count, chsp_count), (5, 3, 3));
    Ok(())
}

#[test]
fn conformance_all_24_negative_vectors_fail_closed() -> Result<(), Box<dyn std::error::Error>> {
    let (conf_dir, vectors) = load_vectors_json()?;
    let negative = vectors["negative"]
        .as_array()
        .ok_or("missing negative array in vectors.json")?;
    assert!(negative.len() >= 24);

    let mut cfg = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir.clone()])?;
    cfg.strict_bolt_geometry = true;

    let mhsp_ref = Qwen4StatePage::decode(&fs::read(conf_dir.join("positive/mhsp_v1.mhsp"))?)?;
    let chsp_ref = CascadeStatePage::decode(&fs::read(conf_dir.join("positive/chsp_v1.chsp"))?)?;
    let bolt_target =
        OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());
    let q4_target =
        OxilTargetArchitecture::Qwen4Moe(Qwen4TargetGeometry::from_mhsp_page(&mhsp_ref));
    let c3_target =
        OxilTargetArchitecture::Cascade3(CascadeTargetGeometry::from_chsp_page(&chsp_ref));

    for entry in negative {
        let id = entry["id"].as_str().ok_or("missing id")?;
        let fmt = entry["format"].as_str().ok_or("missing format")?;
        let rel_path = entry["path"].as_str().ok_or("missing path")?;
        let target = match fmt {
            "MHSP" => &q4_target,
            "CHSP" => &c3_target,
            _ => &bolt_target,
        };
        let spec = MongrelKvPageSpec::from_path(rel_path);
        let res = load_and_hydrate_pages(&cfg, target, &[spec], None);
        assert!(
            res.is_err(),
            "negative conformance vector '{id}' MUST fail closed"
        );
    }
    Ok(())
}

#[test]
fn conformance_rope_vectors_and_multipage_mkkv_rebasing() -> Result<(), Box<dyn std::error::Error>>
{
    let (conf_dir, vectors) = load_vectors_json()?;
    let rope_vecs = vectors["rope"]
        .as_array()
        .ok_or("missing rope array in vectors.json")?;
    assert_eq!(rope_vecs.len(), 3);

    for entry in rope_vecs {
        let id = entry["id"].as_str().ok_or("missing id")?;
        let input = read_f32_file(&conf_dir.join(entry["input_f32_path"].as_str().ok_or("in")?))?;
        let expected =
            read_f32_file(&conf_dir.join(entry["expected_f32_path"].as_str().ok_or("out")?))?;
        let head_dim = usize::try_from(entry["head_dim"].as_u64().ok_or("hd")?)?;
        let rope_dim = usize::try_from(entry["rope_dim"].as_u64().ok_or("rd")?)?;
        let delta_pos = i128::from(entry["delta_pos"].as_i64().ok_or("dp")?);
        let rope_base = entry["rope_base"].as_f64().ok_or("rb")?;
        let freq_scale = entry["freq_scale"].as_f64().ok_or("fs")?;
        let style = match entry["style"].as_str().ok_or("style")? {
            "gemma4_proportional" => RopeStyle::Gemma4Proportional,
            "neox" => RopeStyle::NeoX,
            "norm" => RopeStyle::Norm,
            other => return Err(format!("unknown rope style {other}").into()),
        };
        let actual = rebase_rope_keys_f32(
            &input, head_dim, delta_pos, rope_dim, rope_base, style, freq_scale, None, false, 0.0,
        )?;
        assert_eq!(
            f32_le_sha256(&actual),
            entry["expected_sha256"].as_str().ok_or("exp sha")?,
            "{id}: RoPE output SHA-256 mismatch"
        );
        assert_eq!(actual.len(), expected.len());
        let unrot = entry["unrotated_exact_ranges"]
            .as_array()
            .ok_or("missing unrotated_exact_ranges")?;
        for vec_idx in 0..(input.len() / head_dim) {
            let base = vec_idx * head_dim;
            for r in unrot {
                let s = usize::try_from(r[0].as_u64().ok_or("r0")?)?;
                let e = usize::try_from(r[1].as_u64().ok_or("r1")?)?;
                for d in s..e {
                    assert_eq!(
                        actual[base + d].to_bits(),
                        input[base + d].to_bits(),
                        "{id}: unrotated dim {d} modified"
                    );
                }
            }
        }
    }

    // Compose two sparse global-only mixed v2 pages sequentially ([0..4) + [4..8)).
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir])?;
    let bolt = UniversalTargetGeometry::bolt_e4b_default();
    let target = OxilTargetArchitecture::Universal(bolt.clone());
    let spec_a = MongrelKvPageSpec::from_path("positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    let spec_b = MongrelKvPageSpec::from_path("positive/mkkv_v2_mixed_l23q8_restq4.mkkv");

    let HydratedPrefixPlan::SparseMkkv(single) =
        load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec_a), None)?
    else {
        return Err("expected SparseMkkv".into());
    };
    let HydratedPrefixPlan::SparseMkkv(composed) =
        load_and_hydrate_pages(&cfg, &target, &[spec_a.clone(), spec_b.clone()], None)?
    else {
        return Err("expected composed SparseMkkv".into());
    };
    assert_eq!(composed.total_tokens, 8);
    assert_eq!(composed.unpopulated_swa_layers.len(), 20);

    // Check head 0, layer 0 (id=5): tokens [0..4) identical to single, tokens [4..8) RoPE-rebased
    // on rotated dims [0..64) and [256..320), bit-exact on unrotated dims [64..256) and [320..512).
    let hd = 512usize;
    let s_k = &single.layers[0].k_h_t_d;
    let c_k = &composed.layers[0].k_h_t_d;
    for t in 0..4 {
        assert_eq!(&c_k[t * hd..(t + 1) * hd], &s_k[t * hd..(t + 1) * hd]);
    }
    let mut rotated_diff = false;
    for d in 0..64 {
        if c_k[4 * hd + d].to_bits() != s_k[d].to_bits() {
            rotated_diff = true;
            break;
        }
    }
    assert!(
        rotated_diff,
        "second page rotated dims must be RoPE-rebased"
    );
    for d in 64..256 {
        assert_eq!(c_k[4 * hd + d].to_bits(), s_k[d].to_bits());
    }
    for d in 320..512 {
        assert_eq!(c_k[4 * hd + d].to_bits(), s_k[d].to_bits());
    }

    // Fail-closed: non-contiguous gap on page[1], local SWA layer rebasing, and K-norm-after-RoPE.
    let bad_gap = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "positive/mkkv_v2_mixed_l23q8_restq4.mkkv".to_owned(),
        page_handle: None,
        manifest_path: None,
        raw_path: None,
        pos_offset: Some(12),
        expected_crc32: None,
        expected_sha256: None,
        expected_system_prompt_sha256: None,
        expected_base_fingerprint: None,
        tenant_id: None,
    });
    assert!(load_and_hydrate_pages(&cfg, &target, &[spec_a, bad_gap], None).is_err());

    let local_shift = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "positive/mkkv_v1_fa_plus_22_int4.mkkv".to_owned(),
        page_handle: None,
        manifest_path: None,
        raw_path: None,
        pos_offset: Some(4),
        expected_crc32: None,
        expected_sha256: None,
        expected_system_prompt_sha256: None,
        expected_base_fingerprint: None,
        tenant_id: None,
    });
    assert!(load_and_hydrate_pages(&cfg, &target, &[local_shift], None).is_err());

    let mut knorm_bolt = bolt;
    knorm_bolt.has_k_norm_after_rope = true;
    let knorm_target = OxilTargetArchitecture::Universal(knorm_bolt);
    assert!(load_and_hydrate_pages(&cfg, &knorm_target, &[spec_b.clone(), spec_b], None).is_err());
    Ok(())
}

#[test]
fn conformance_security_bound_bundle_and_all_5_negative_security_checks()
-> Result<(), Box<dyn std::error::Error>> {
    let (conf_dir, vectors) = load_vectors_json()?;
    let security_section = &vectors["security"];

    // 1. Golden HMAC-SHA256 verification.
    let golden = &security_section["hmac_golden"];
    let golden_raw = fs::read(conf_dir.join(golden["manifest_path"].as_str().ok_or("mp")?))?;
    let golden_m: MemoryPageManifest = serde_json::from_slice(&golden_raw)?;
    assert_eq!(
        golden_m.manifest_hmac_hex.as_deref(),
        golden["expected_hmac_hex"].as_str()
    );
    golden_m.verify_hmac(
        golden["hmac_key_utf8"]
            .as_str()
            .ok_or("hmac_key_utf8")?
            .as_bytes(),
    )?;

    // 2. Full bound bundle via MongrelKvServerConfig + auto model_dir base_fingerprint load.
    let bb = &security_section["bound_bundle"];
    let mut cfg = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir.clone()])?;
    cfg.set_manifest_hmac_key(
        bb["hmac_key_utf8"]
            .as_str()
            .ok_or("key")?
            .as_bytes()
            .to_vec(),
    )?;
    cfg.require_manifest = true;
    cfg.require_checksum = true;
    cfg.require_system_prompt_sha256 = true;
    cfg.require_base_fingerprint = true;
    let loaded_fp = cfg.load_model_dir_base_fingerprint(&conf_dir.join("security"))?;
    assert!(loaded_fp.is_some());
    assert_eq!(
        cfg.expected_base_fingerprint.as_deref(),
        bb["expected_vo_basis_sha256"].as_str()
    );
    assert_eq!(cfg.expected_is_oscar_rv_folded, Some(true));

    let sys_sha = bb["expected_system_prompt_sha256"]
        .as_str()
        .ok_or("sys_sha")?;
    let vo_sha = bb["expected_vo_basis_sha256"].as_str().ok_or("vo_sha")?;
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());
    let spec = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: bb["page_path"].as_str().ok_or("pp")?.to_owned(),
        page_handle: None,
        manifest_path: Some(bb["manifest_path"].as_str().ok_or("mp")?.to_owned()),
        raw_path: Some(bb["raw_path"].as_str().ok_or("rp")?.to_owned()),
        pos_offset: Some(0),
        expected_crc32: Some(u32::try_from(bb["expected_crc32"].as_u64().ok_or("crc")?)?),
        expected_sha256: Some(
            bb["expected_page_sha256"]
                .as_str()
                .ok_or("psha")?
                .to_owned(),
        ),
        expected_system_prompt_sha256: Some(sys_sha.to_owned()),
        expected_base_fingerprint: Some(vo_sha.to_owned()),
        tenant_id: Some("bound-tenant".to_owned()),
    });
    let plan = load_and_hydrate_pages(&cfg, &target, &[spec], Some(sys_sha))?;
    assert_eq!(plan.prefix_tokens(), 4);

    // 3. All 5 negative security checks from vectors.json MUST fail closed.
    let neg_sec = vectors["negative_security"]
        .as_array()
        .ok_or("missing negative_security")?;
    assert!(neg_sec.len() >= 5);
    for entry in neg_sec {
        let id = entry["id"].as_str().ok_or("id")?;
        match id {
            "corrupt_crc32" => {
                let c = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir.clone()])?;
                let bad = MongrelKvPageSpec::Object(MongrelKvPageObject {
                    path: entry["page_path"].as_str().ok_or("pp")?.to_owned(),
                    page_handle: None,
                    manifest_path: None,
                    raw_path: None,
                    pos_offset: None,
                    expected_crc32: Some(u32::try_from(
                        entry["expected_crc32"].as_u64().ok_or("crc")?,
                    )?),
                    expected_sha256: None,
                    expected_system_prompt_sha256: None,
                    expected_base_fingerprint: None,
                    tenant_id: None,
                });
                assert!(load_and_hydrate_pages(&c, &target, &[bad], None).is_err());
            }
            "wrong_hmac_key" => {
                let raw = fs::read(conf_dir.join(entry["manifest_path"].as_str().ok_or("mp")?))?;
                let m: MemoryPageManifest = serde_json::from_slice(&raw)?;
                assert!(
                    m.verify_hmac(
                        entry["wrong_hmac_key_utf8"]
                            .as_str()
                            .ok_or("wk")?
                            .as_bytes()
                    )
                    .is_err()
                );
            }
            "system_prompt_sha256_mismatch" => {
                let wrong_sys = entry["wrong_system_prompt_sha256"].as_str().ok_or("ws")?;
                let s = MongrelKvPageSpec::Object(MongrelKvPageObject {
                    path: entry["page_path"].as_str().ok_or("pp")?.to_owned(),
                    page_handle: None,
                    manifest_path: Some(entry["manifest_path"].as_str().ok_or("mp")?.to_owned()),
                    raw_path: Some(entry["raw_path"].as_str().ok_or("rp")?.to_owned()),
                    pos_offset: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    expected_system_prompt_sha256: None,
                    expected_base_fingerprint: None,
                    tenant_id: None,
                });
                assert!(load_and_hydrate_pages(&cfg, &target, &[s], Some(wrong_sys)).is_err());
            }
            "base_fingerprint_mismatch" => {
                let mut bad_cfg = cfg.clone();
                bad_cfg.expected_base_fingerprint = Some(
                    entry["wrong_vo_basis_sha256"]
                        .as_str()
                        .ok_or("wb")?
                        .to_owned(),
                );
                let s = MongrelKvPageSpec::Object(MongrelKvPageObject {
                    path: entry["page_path"].as_str().ok_or("pp")?.to_owned(),
                    page_handle: None,
                    manifest_path: Some(entry["manifest_path"].as_str().ok_or("mp")?.to_owned()),
                    raw_path: Some(entry["raw_path"].as_str().ok_or("rp")?.to_owned()),
                    pos_offset: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    expected_system_prompt_sha256: None,
                    expected_base_fingerprint: None,
                    tenant_id: None,
                });
                assert!(load_and_hydrate_pages(&bad_cfg, &target, &[s], Some(sys_sha)).is_err());
            }
            "manifest_less_provenance_bypass" => {
                // Copy bound_page.mkkv into an isolated temp dir WITHOUT its manifest sidecar.
                let tmp = TempDirGuard::new("manifestless")?;
                fs::copy(
                    conf_dir.join(entry["page_path"].as_str().ok_or("pp")?),
                    tmp.path().join("orphan.mkkv"),
                )?;
                let mut c =
                    MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
                c.expected_system_prompt_sha256 = Some(
                    entry["expected_system_prompt_sha256"]
                        .as_str()
                        .ok_or("es")?
                        .to_owned(),
                );
                c.expected_base_fingerprint = Some(
                    entry["expected_vo_basis_sha256"]
                        .as_str()
                        .ok_or("ev")?
                        .to_owned(),
                );
                let s = MongrelKvPageSpec::from_path("orphan.mkkv");
                assert!(
                    load_and_hydrate_pages(&c, &target, &[s], Some(sys_sha)).is_err(),
                    "manifest-less provenance bypass MUST fail closed"
                );
            }
            "unbound_hmac_manifest" => {
                let mut c = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir.clone()])?;
                c.set_manifest_hmac_key(
                    entry["hmac_key_utf8"]
                        .as_str()
                        .ok_or("hk")?
                        .as_bytes()
                        .to_vec(),
                )?;
                let s = MongrelKvPageSpec::Object(MongrelKvPageObject {
                    path: entry["page_path"].as_str().ok_or("pp")?.to_owned(),
                    page_handle: None,
                    manifest_path: Some(entry["manifest_path"].as_str().ok_or("mp")?.to_owned()),
                    raw_path: Some(entry["raw_path"].as_str().ok_or("rp")?.to_owned()),
                    ..MongrelKvPageObject::default()
                });
                assert!(load_and_hydrate_pages(&c, &target, &[s], None).is_err());
            }
            "unknown_field_manifest" | "duplicate_key_manifest" => {
                let raw = fs::read(conf_dir.join(entry["manifest_path"].as_str().ok_or("mp")?))?;
                assert!(mongrelkv::parse_manifest_json(&raw).is_err());
            }
            other => return Err(format!("unexpected negative_security id {other}").into()),
        }
    }
    Ok(())
}

#[test]
fn unsupported_architecture_matrix_fails_closed() -> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir.clone()])?;

    let mhsp_ref = Qwen4StatePage::decode(&fs::read(conf_dir.join("positive/mhsp_v1.mhsp"))?)?;
    let chsp_ref = CascadeStatePage::decode(&fs::read(conf_dir.join("positive/chsp_v1.chsp"))?)?;

    let bolt = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());
    let q4 = OxilTargetArchitecture::Qwen4Moe(Qwen4TargetGeometry::from_mhsp_page(&mhsp_ref));
    let c3 = OxilTargetArchitecture::Cascade3(CascadeTargetGeometry::from_chsp_page(&chsp_ref));
    let m5 = OxilTargetArchitecture::Mistral5 {
        model_id: "Mistral-5-NemoChonk".to_owned(),
    };

    let mkkv = MongrelKvPageSpec::from_path("positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    let mhsp = MongrelKvPageSpec::from_path("positive/mhsp_v2_int8_g32.mhsp");
    let chsp = MongrelKvPageSpec::from_path("positive/chsp_v2_int8_g32.chsp");

    // CHSP MUST fail closed UnsupportedArchitecture on Qwen4, Universal, and Mistral5.
    for target in [&q4, &bolt, &m5] {
        let err = load_and_hydrate_pages(&cfg, target, std::slice::from_ref(&chsp), None);
        assert!(matches!(
            err,
            Err(OxilMongrelKvError::UnsupportedArchitecture(_))
        ));
    }
    // MHSP MUST fail closed UnsupportedArchitecture on Universal, Mistral5, and Cascade3.
    for target in [&bolt, &m5, &c3] {
        let err = load_and_hydrate_pages(&cfg, target, std::slice::from_ref(&mhsp), None);
        assert!(matches!(
            err,
            Err(OxilMongrelKvError::UnsupportedArchitecture(_))
        ));
    }
    // MKKV MUST fail closed UnsupportedArchitecture on Qwen4, Mistral5, and Cascade3.
    for target in [&q4, &m5, &c3] {
        let err = load_and_hydrate_pages(&cfg, target, std::slice::from_ref(&mkkv), None);
        assert!(matches!(
            err,
            Err(OxilMongrelKvError::UnsupportedArchitecture(_))
        ));
    }
    // Multi-page MHSP / CHSP and non-zero pos_offset on MHSP / CHSP MUST fail closed.
    assert!(load_and_hydrate_pages(&cfg, &q4, &[mhsp.clone(), mhsp], None).is_err());
    assert!(load_and_hydrate_pages(&cfg, &c3, &[chsp.clone(), chsp], None).is_err());
    let shifted_mhsp = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "positive/mhsp_v1.mhsp".to_owned(),
        page_handle: None,
        manifest_path: None,
        raw_path: None,
        pos_offset: Some(8),
        expected_crc32: None,
        expected_sha256: None,
        expected_system_prompt_sha256: None,
        expected_base_fingerprint: None,
        tenant_id: None,
    });
    assert!(load_and_hydrate_pages(&cfg, &q4, &[shifted_mhsp], None).is_err());
    Ok(())
}

#[cfg(unix)]
#[test]
fn filesystem_security_rejects_traversal_symlinks_and_fifos_without_blocking()
-> Result<(), Box<dyn std::error::Error>> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::symlink;

    let conf_dir = conformance_dir();
    let root = TempDirGuard::new("fs_sec")?;
    let allowed = root.path().join("allowed");
    let outside = root.path().join("outside");
    fs::create_dir_all(&allowed)?;
    fs::create_dir_all(&outside)?;

    let valid_src = conf_dir.join("positive/mkkv_v1_bf16.mkkv");
    let outside_page = outside.join("secret.mkkv");
    fs::copy(&valid_src, &outside_page)?;

    // 1. Direct symlink inside allowed pointing outside.
    symlink(&outside_page, allowed.join("link_escape.mkkv"))?;
    // 2. Intermediate directory symlink inside allowed pointing outside.
    symlink(&outside, allowed.join("sub_escape"))?;
    // 3. Valid page paired with a symlinked manifest sidecar.
    fs::copy(&valid_src, allowed.join("with_bad_manifest.mkkv"))?;
    fs::write(outside.join("bad.manifest.json"), b"{}")?;
    symlink(
        outside.join("bad.manifest.json"),
        allowed.join("with_bad_manifest.mkkv.manifest.json"),
    )?;
    // 4. Non-regular FIFO named pipe inside allowed (O_NONBLOCK must fail without hanging!).
    let fifo_path = allowed.join("hang.mkkv");
    let c_fifo = CString::new(fifo_path.as_os_str().as_bytes())?;
    #[allow(unsafe_code)]
    let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
    assert_eq!(rc, 0, "mkfifo failed");

    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![allowed])?;
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());

    for bad_path in [
        "../outside/secret.mkkv",
        outside_page.to_str().ok_or("utf8")?,
        "link_escape.mkkv",
        "sub_escape/secret.mkkv",
        "with_bad_manifest.mkkv",
        "hang.mkkv",
        "bad\0name.mkkv",
    ] {
        let res = load_and_hydrate_pages(
            &cfg,
            &target,
            &[MongrelKvPageSpec::from_path(bad_path)],
            None,
        );
        assert!(
            matches!(res, Err(OxilMongrelKvError::Security(_))),
            "path '{bad_path}' MUST fail closed with Security error (got {res:?})"
        );
    }
    Ok(())
}

#[test]
fn prefix_cache_isolation_and_spoofing_resistance() -> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir])?;
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());

    let spec_a = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "positive/mkkv_v2_mixed_l23q8_restq4.mkkv".to_owned(),
        page_handle: None,
        manifest_path: None,
        raw_path: None,
        pos_offset: None,
        expected_crc32: None,
        expected_sha256: None,
        expected_system_prompt_sha256: None,
        expected_base_fingerprint: None,
        tenant_id: Some("tenant-alpha".to_owned()),
    });
    let spec_b = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "positive/mkkv_v2_mixed_l23q8_restq4.mkkv".to_owned(),
        page_handle: None,
        manifest_path: None,
        raw_path: None,
        pos_offset: None,
        expected_crc32: None,
        expected_sha256: None,
        expected_system_prompt_sha256: None,
        expected_base_fingerprint: None,
        tenant_id: Some("tenant-beta".to_owned()),
    });
    let plan_a = load_and_hydrate_pages(&cfg, &target, &[spec_a], None)?;
    let plan_b = load_and_hydrate_pages(&cfg, &target, &[spec_b], None)?;
    assert_ne!(plan_a.isolation().salt, plan_b.isolation().salt);

    let tokens = vec![101u32, 202, 303, 404];
    let mut cache = IsolatedPrefixCache::default();
    cache.insert_standard("default", tokens.clone(), "standard-session".to_owned());
    // Attempting to spoof a `mongrelkv:` salt on a standard request is escaped to `standard:mongrelkv:...`.
    let spoofed = escape_standard_cache_key(&plan_a.isolation().salt);
    assert!(spoofed.starts_with("standard:mongrelkv:"));
    cache.insert_standard(
        &plan_a.isolation().salt,
        tokens.clone(),
        "spoofed-standard".to_owned(),
    );
    assert_eq!(cache.standard_len(), 2);
    assert_eq!(cache.lookup_mongrelkv(plan_a.isolation(), &tokens), None);
    cache.insert_mongrelkv(plan_a.isolation(), tokens.clone(), "injected".to_owned());
    assert_eq!(cache.mongrelkv_len(), 0);
    assert_eq!(cache.standard_len(), 2);
    assert_eq!(
        cache.lookup_standard("default", &tokens),
        Some("standard-session")
    );
    Ok(())
}

struct TestHttpState {
    config: Option<MongrelKvServerConfig>,
    target: OxilTargetArchitecture,
}

fn parse_mk_input(body: &Value) -> Result<MongrelKvRequestInput, OxilMongrelKvError> {
    let mongrel_kv_page = match body.get("mongrel_kv_page") {
        Some(v) if !v.is_null() => Some(
            serde_json::from_value(v.clone())
                .map_err(|e| OxilMongrelKvError::InvalidRequest(e.to_string()))?,
        ),
        _ => None,
    };
    let mongrel_kv_pages = match body.get("mongrel_kv_pages") {
        Some(v) if !v.is_null() => Some(
            serde_json::from_value(v.clone())
                .map_err(|e| OxilMongrelKvError::InvalidRequest(e.to_string()))?,
        ),
        _ => None,
    };
    Ok(MongrelKvRequestInput {
        mongrel_kv_page,
        mongrel_kv_pages,
    })
}

async fn openai_test_handler(
    State(st): State<Arc<TestHttpState>>,
    Json(body): Json<Value>,
) -> Response {
    let input: MongrelKvRequestInput = match parse_mk_input(&body) {
        Ok(i) => i,
        Err(e) => return mongrel_kv_error_response(&e),
    };
    let msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    match resolve_openai_mongrel_kv(st.config.as_ref(), &st.target, &input, &msgs) {
        Ok(Some(plan)) => (
            StatusCode::OK,
            Json(json!({
                "injected": true,
                "prefix_tokens": plan.prefix_tokens(),
                "isolation_salt": plan.isolation().salt,
            })),
        )
            .into_response(),
        Ok(None) => (StatusCode::OK, Json(json!({ "injected": false }))).into_response(),
        Err(err) => mongrel_kv_error_response(&err),
    }
}

async fn anthropic_test_handler(
    State(st): State<Arc<TestHttpState>>,
    Json(body): Json<Value>,
) -> Response {
    let input: MongrelKvRequestInput = match parse_mk_input(&body) {
        Ok(i) => i,
        Err(e) => return mongrel_kv_error_response(&e),
    };
    let msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    match resolve_anthropic_mongrel_kv(
        st.config.as_ref(),
        &st.target,
        &input,
        body.get("system"),
        &msgs,
    ) {
        Ok(Some(plan)) => (
            StatusCode::OK,
            Json(json!({
                "injected": true,
                "prefix_tokens": plan.prefix_tokens(),
                "isolation_salt": plan.isolation().salt,
            })),
        )
            .into_response(),
        Ok(None) => (StatusCode::OK, Json(json!({ "injected": false }))).into_response(),
        Err(err) => mongrel_kv_error_response(&err),
    }
}

async fn post_json(
    addr: std::net::SocketAddr,
    path: &str,
    payload: &Value,
) -> Result<(u16, Value), Box<dyn std::error::Error>> {
    let body = serde_json::to_string(payload)?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut stream = TcpStream::connect(addr).await?;
    stream.write_all(req.as_bytes()).await?;
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await?;
    let text = String::from_utf8(resp)?;
    let (head, raw_body) = text
        .split_once("\r\n\r\n")
        .ok_or("malformed HTTP response")?;
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .ok_or("missing HTTP status code")?;
    let parsed: Value = serde_json::from_str(raw_body)?;
    Ok((status, parsed))
}

#[tokio::test]
async fn axum_http_routes_enforce_disabled_security_and_system_prompt_binding()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());

    // 1. Disabled server (`config = None`): standard requests pass (200), MongrelKV fails closed (400).
    let disabled_state = Arc::new(TestHttpState {
        config: None,
        target: target.clone(),
    });
    let disabled_router = Router::new()
        .route("/v1/chat/completions", post(openai_test_handler))
        .route("/v1/messages", post(anthropic_test_handler))
        .with_state(disabled_state);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let disabled_addr = listener.local_addr()?;
    let srv_disabled = tokio::spawn(async move {
        let _ = axum::serve(listener, disabled_router).await;
    });

    let (st_ok, body_ok) = post_json(
        disabled_addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": "hello" }] }),
    )
    .await?;
    assert_eq!(st_ok, 200);
    assert_eq!(body_ok["injected"], false);

    let (st_dis, body_dis) = post_json(
        disabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "user", "content": "hello" }],
            "mongrel_kv_page": "positive/mkkv_v1_bf16.mkkv"
        }),
    )
    .await?;
    assert_eq!(st_dis, 400);
    assert_eq!(body_dis["error"]["code"], "mongrel_kv_disabled");
    srv_disabled.abort();

    // 2. Enabled server with a temp bound page tied to a known system prompt text.
    let tmp = TempDirGuard::new("axum_http")?;
    let page_bytes = fs::read(conf_dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv"))?;
    let raw_bytes = b"synthetic raw memory payload".to_vec();
    fs::write(tmp.path().join("mem.mkkv"), &page_bytes)?;
    fs::write(tmp.path().join("mem.raw"), &raw_bytes)?;

    let sys_text = "You are OXIL assistant.";
    let sys_sha = compute_system_prompt_sha256_from_openai_json(&[json!({
        "role": "system",
        "content": sys_text
    })])?;
    let mut manifest = MemoryPageManifest {
        content_hash: sha256_hex(&raw_bytes),
        checksum: mongrelkv::compute_combined_page_checksum(&raw_bytes, Some(&page_bytes)),
        system_prompt_sha256: Some(sys_sha.clone()),
        layer_set: vec![5, 11, 17, 23],
        quantization: "mixed_v2".to_owned(),
        payload_reference: "mem.mkkv".to_owned(),
        ..MemoryPageManifest::default()
    };
    manifest.sign_hmac(b"test-axum-hmac-key")?;
    fs::write(
        tmp.path().join("mem.mkkv.manifest.json"),
        serde_json::to_vec(&manifest)?,
    )?;
    // Also copy a CHSP page into the allowlisted dir to test HTTP 400 UnsupportedArchitecture.
    fs::copy(
        conf_dir.join("positive/chsp_v1.chsp"),
        tmp.path().join("cascade.chsp"),
    )?;

    let mut cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    cfg.set_manifest_hmac_key(b"test-axum-hmac-key".to_vec())?;
    cfg.require_manifest = true;
    cfg.require_checksum = true;
    cfg.require_system_prompt_sha256 = true;

    let enabled_state = Arc::new(TestHttpState {
        config: Some(cfg),
        target,
    });
    let enabled_router = Router::new()
        .route("/v1/chat/completions", post(openai_test_handler))
        .route("/v1/messages", post(anthropic_test_handler))
        .route("/v1/responses", post(responses_test_handler))
        .with_state(enabled_state);
    let listener2 = TcpListener::bind("127.0.0.1:0").await?;
    let enabled_addr = listener2.local_addr()?;
    let srv_enabled = tokio::spawn(async move {
        let _ = axum::serve(listener2, enabled_router).await;
    });

    // Valid OpenAI request with matching system prompt -> 200.
    let (status_openai, payload_openai) = post_json(
        enabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [
                { "role": "system", "content": sys_text },
                { "role": "user", "content": "What did we discuss?" }
            ],
            "mongrel_kv_page": "mem.mkkv"
        }),
    )
    .await?;
    assert_eq!(status_openai, 200);
    assert_eq!(payload_openai["injected"], true);
    assert_eq!(payload_openai["prefix_tokens"], 4);

    // Valid Anthropic request with matching system blocks -> 200.
    let (st_an, body_an) = post_json(
        enabled_addr,
        "/v1/messages",
        &json!({
            "system": [{ "type": "text", "text": sys_text }],
            "messages": [{ "role": "user", "content": "What did we discuss?" }],
            "mongrel_kv_page": "mem.mkkv"
        }),
    )
    .await?;
    assert_eq!(st_an, 200);
    assert_eq!(body_an["injected"], true);

    // Mismatched system prompt -> 400.
    let (st_bad_sys, _) = post_json(
        enabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [
                { "role": "system", "content": "Tampered system prompt" },
                { "role": "user", "content": "hi" }
            ],
            "mongrel_kv_page": "mem.mkkv"
        }),
    )
    .await?;
    assert_eq!(st_bad_sys, 400);

    // Omitted system prompt (hashes empty string) -> 400.
    let (st_empty_sys, _) = post_json(
        enabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "mongrel_kv_page": "mem.mkkv"
        }),
    )
    .await?;
    assert_eq!(st_empty_sys, 400);

    // Non-text part inside system message (OpenAI & Anthropic) -> 400.
    let (st_nontext_oa, _) = post_json(
        enabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [
                { "role": "system", "content": [{ "type": "image_url", "image_url": { "url": "data:image/png;base64,AA==" } }] },
                { "role": "user", "content": "hi" }
            ],
            "mongrel_kv_page": "mem.mkkv"
        }),
    )
    .await?;
    assert_eq!(st_nontext_oa, 400);

    let (st_nontext_an, _) = post_json(
        enabled_addr,
        "/v1/messages",
        &json!({
            "system": [{ "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AA==" } }],
            "messages": [{ "role": "user", "content": "hi" }],
            "mongrel_kv_page": "mem.mkkv"
        }),
    )
    .await?;
    assert_eq!(st_nontext_an, 400);

    // Unknown field in mongrel_kv_page object (`deny_unknown_fields`) -> 400.
    let (st_unk, _) = post_json(
        enabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "system", "content": sys_text }, { "role": "user", "content": "hi" }],
            "mongrel_kv_page": { "path": "mem.mkkv", "expected_system_prompt_hash": sys_sha }
        }),
    )
    .await?;
    assert_eq!(st_unk, 400);

    // Path traversal -> 400.
    let (st_trav, body_trav) = post_json(
        enabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "system", "content": sys_text }, { "role": "user", "content": "hi" }],
            "mongrel_kv_page": "../escape.mkkv"
        }),
    )
    .await?;
    assert_eq!(st_trav, 400);
    assert_eq!(body_trav["error"]["code"], "mongrel_kv_security_error");

    // CHSP sent to Universal target -> 400 UnsupportedArchitecture.
    let (st_arch, body_arch) = post_json(
        enabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "system", "content": sys_text }, { "role": "user", "content": "hi" }],
            "mongrel_kv_page": "cascade.chsp"
        }),
    )
    .await?;
    assert_eq!(st_arch, 400);
    assert_eq!(
        body_arch["error"]["code"],
        "unsupported_mongrel_kv_architecture"
    );

    // Client-smuggled expected_system_prompt_sha256 conflicting with actual request prompt -> 400.
    let (st_smuggle, _) = post_json(
        enabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "system", "content": "Different prompt" }, { "role": "user", "content": "hi" }],
            "mongrel_kv_page": {
                "path": "mem.mkkv",
                "expected_system_prompt_sha256": sys_sha
            }
        }),
    )
    .await?;
    assert_eq!(st_smuggle, 400);

    // Mutually exclusive mongrel_kv_page + mongrel_kv_pages -> 400.
    let (st_both, body_both) = post_json(
        enabled_addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "system", "content": sys_text }, { "role": "user", "content": "hi" }],
            "mongrel_kv_page": "mem.mkkv",
            "mongrel_kv_pages": ["mem.mkkv"]
        }),
    )
    .await?;
    assert_eq!(st_both, 400);
    assert_eq!(body_both["error"]["code"], "invalid_mongrel_kv_request");

    // Valid /v1/responses request using `instructions` as system prompt -> 200.
    let (st_resp, body_resp) = post_json(
        enabled_addr,
        "/v1/responses",
        &json!({
            "instructions": sys_text,
            "input": "Summarize the page.",
            "mongrel_kv_page": "mem.mkkv"
        }),
    )
    .await?;
    assert_eq!(st_resp, 200);
    assert_eq!(body_resp["injected"], true);

    srv_enabled.abort();
    Ok(())
}

async fn responses_test_handler(
    State(st): State<Arc<TestHttpState>>,
    Json(body): Json<Value>,
) -> Response {
    let input: MongrelKvRequestInput = match parse_mk_input(&body) {
        Ok(i) => i,
        Err(e) => return mongrel_kv_error_response(&e),
    };
    let mut msgs = Vec::new();
    if let Some(instr) = body.get("instructions").and_then(Value::as_str)
        && !instr.is_empty()
    {
        msgs.push(json!({ "role": "system", "content": instr }));
    }
    match resolve_openai_mongrel_kv(st.config.as_ref(), &st.target, &input, &msgs) {
        Ok(Some(plan)) => (
            StatusCode::OK,
            Json(json!({
                "injected": true,
                "prefix_tokens": plan.prefix_tokens(),
                "isolation_salt": plan.isolation().salt,
            })),
        )
            .into_response(),
        Ok(None) => (StatusCode::OK, Json(json!({ "injected": false }))).into_response(),
        Err(err) => mongrel_kv_error_response(&err),
    }
}

#[test]
fn mhsp_circular_indexer_ring_and_ple_history_window_regression()
-> Result<(), Box<dyn std::error::Error>> {
    // Build a 64-entry circular indexer ring with unique values per slot (idx_hd = 2).
    let idx_hd = 2usize;
    let mut ring = vec![0.0_f32; MHSP_INDEXER_RING_ENTRIES * idx_hd];
    for slot in 0..MHSP_INDEXER_RING_ENTRIES {
        #[allow(clippy::cast_precision_loss)]
        let base = (slot as f32) * 10.0;
        ring[slot * idx_hd] = base + 1.0;
        ring[slot * idx_hd + 1] = base + 2.0;
    }

    // n_pos = 10, stride = 4 -> rem = 2, unpooled positions 8 and 9 live at ring slots 8 and 9.
    let tail_10 = extract_mhsp_raw_index_tail(&ring, 10, 4, idx_hd)?;
    assert_eq!(tail_10, vec![81.0, 82.0, 91.0, 92.0]);

    // n_pos = 65, stride = 4 -> rem = 1, unpooled position 64 wraps around to ring slot 0.
    let tail_65 = extract_mhsp_raw_index_tail(&ring, 65, 4, idx_hd)?;
    assert_eq!(tail_65, vec![1.0, 2.0]);

    // n_pos = 8, stride = 4 -> rem = 0, empty tail.
    let tail_8 = extract_mhsp_raw_index_tail(&ring, 8, 4, idx_hd)?;
    assert_eq!(tail_8, Vec::<f32>::new());

    // PLE token history must ALWAYS match context_len = ngram_size - 1.
    let eos = 248_044_i64;
    assert_eq!(
        trailing_ple_token_history(&[10, 20, 30, 40, 50], 3, eos),
        vec![40, 50]
    );
    assert_eq!(trailing_ple_token_history(&[99], 3, eos), vec![eos, 99]);
    assert_eq!(trailing_ple_token_history(&[], 3, eos), vec![eos, eos]);

    // Verify Qwen4CpuCache applies exact circular ring extraction & PLE window.
    let conf_dir = conformance_dir();
    let raw = fs::read(conf_dir.join("positive/mhsp_v1.mhsp"))?;
    let page = Qwen4StatePage::decode(&raw)?;
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir])?;
    let target = OxilTargetArchitecture::Qwen4Moe(Qwen4TargetGeometry::from_mhsp_page(&page));
    let plan = load_and_hydrate_pages(
        &cfg,
        &target,
        &[MongrelKvPageSpec::Path("positive/mhsp_v1.mhsp".to_owned())],
        None,
    )?;
    let HydratedPrefixPlan::Qwen4Mhsp(mut mhsp) = plan else {
        return Err("expected Qwen4Mhsp".into());
    };
    mhsp.n_pos = 65;
    mhsp.idx_hd = 2;
    mhsp.ple_ngram = 3;
    mhsp.ple_token_history = vec![101, 102, 103, 104];
    mhsp.qsa_layers[0].pool_stride = 4;
    mhsp.qsa_layers[0].indexer_ring = Some(ring);
    let mut cpu_cache = Qwen4CpuCache::default();
    cpu_cache.hydrate_from_mhsp_with_eos(&mhsp, eos)?;
    assert_eq!(cpu_cache.ple_token_history, vec![103, 104]);
    let qsa_slot = &cpu_cache.qsa_states[&mhsp.qsa_layers[0].layer_id];
    assert_eq!(qsa_slot.raw_index_tail_len, 1);
    assert_eq!(qsa_slot.raw_index_tail, vec![1.0, 2.0]);
    Ok(())
}

#[test]
fn mkkv_captured_token_origin_rope_rebasing_and_swa_reject()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let tmp = TempDirGuard::new("mkkv_p_orig")?;
    let fa_bytes = fs::read(conf_dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv"))?;
    let full_bytes = fs::read(conf_dir.join("positive/mkkv_v1_fa_plus_22_int4.mkkv"))?;
    fs::write(tmp.path().join("fa.mkkv"), &fa_bytes)?;
    fs::write(tmp.path().join("full.mkkv"), &full_bytes)?;

    let manifest = MemoryPageManifest {
        captured_token_origin: Some(64),
        ..MemoryPageManifest::default()
    };
    fs::write(
        tmp.path().join("fa.mkkv.manifest.json"),
        serde_json::to_vec(&manifest)?,
    )?;
    fs::write(
        tmp.path().join("full.mkkv.manifest.json"),
        serde_json::to_vec(&manifest)?,
    )?;

    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    let bolt = UniversalTargetGeometry::bolt_e4b_default();
    let target = OxilTargetArchitecture::Universal(bolt.clone());

    // Baseline without P_orig (captured at 0, injected at 0 -> delta = 0).
    let cfg_conf = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir])?;
    let HydratedPrefixPlan::SparseMkkv(base_zero) = load_and_hydrate_pages(
        &cfg_conf,
        &target,
        &[MongrelKvPageSpec::Path(
            "positive/mkkv_v2_mixed_l23q8_restq4.mkkv".to_owned(),
        )],
        None,
    )?
    else {
        return Err("expected SparseMkkv".into());
    };

    // P_orig = 64, pos_offset = 64 -> delta_pos = 0 (NO double rotation; bit-exact with base_zero).
    let HydratedPrefixPlan::SparseMkkv(same_origin) = load_and_hydrate_pages(
        &cfg,
        &target,
        &[MongrelKvPageSpec::Object(MongrelKvPageObject {
            path: "fa.mkkv".to_owned(),
            page_handle: None,
            manifest_path: None,
            raw_path: None,
            pos_offset: Some(64),
            expected_crc32: None,
            expected_sha256: None,
            expected_system_prompt_sha256: None,
            expected_base_fingerprint: None,
            tenant_id: None,
        })],
        None,
    )?
    else {
        return Err("expected SparseMkkv".into());
    };
    assert_eq!(same_origin.layers[0].k_h_t_d, base_zero.layers[0].k_h_t_d);

    // P_orig = 64, pos_offset = 0 -> delta_pos = -64 (negative RoPE rebasing).
    let HydratedPrefixPlan::SparseMkkv(neg_shift) = load_and_hydrate_pages(
        &cfg,
        &target,
        &[MongrelKvPageSpec::Object(MongrelKvPageObject {
            path: "fa.mkkv".to_owned(),
            page_handle: None,
            manifest_path: None,
            raw_path: None,
            pos_offset: Some(0),
            expected_crc32: None,
            expected_sha256: None,
            expected_system_prompt_sha256: None,
            expected_base_fingerprint: None,
            tenant_id: None,
        })],
        None,
    )?
    else {
        return Err("expected SparseMkkv".into());
    };
    let n_kv = usize::from(base_zero.n_kv_heads);
    let n_tok = base_zero.total_tokens as usize;
    let hd = usize::from(base_zero.layers[0].head_dim);
    let base_thd = htd_to_thd(&base_zero.layers[0].k_h_t_d, n_kv, n_tok, hd);
    let expected_neg_thd = rebase_rope_keys_f32(
        &base_thd,
        hd,
        -64,
        bolt.global_rope_dim,
        bolt.global_rope_base,
        bolt.rope_style,
        1.0,
        None,
        false,
        0.0,
    )?;
    let actual_neg_thd = htd_to_thd(&neg_shift.layers[0].k_h_t_d, n_kv, n_tok, hd);
    assert_eq!(actual_neg_thd, expected_neg_thd);
    assert_ne!(actual_neg_thd, base_thd);

    // P_orig = 64, pos_offset = 0 on a Full0To23 page with local SWA layers -> delta_pos = -64 FAILS CLOSED.
    let swa_res = load_and_hydrate_pages(
        &cfg,
        &target,
        &[MongrelKvPageSpec::Path("full.mkkv".to_owned())],
        None,
    );
    assert!(matches!(swa_res, Err(OxilMongrelKvError::Validation(_))));
    Ok(())
}

#[test]
fn mhsp_partial_layers_and_act_narrowing_overflow_fail_closed()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let base = Qwen4StatePage::decode(&fs::read(conf_dir.join("positive/mhsp_v1.mhsp"))?)?;
    let target = OxilTargetArchitecture::Qwen4Moe(Qwen4TargetGeometry::from_mhsp_page(&base));
    let tmp = TempDirGuard::new("mhsp_partial")?;

    // 1. QSA layer missing INDEXER on n_pos > 0 must fail closed.
    let mut no_idx = base.clone();
    for layer in &mut no_idx.layers {
        if layer.row.layer_type == MHSP_LAYER_TYPE_QSA {
            layer.row.presence = MHSP_PRESENCE_KV;
            layer.indexer = None;
        }
    }
    fs::write(tmp.path().join("no_idx.mhsp"), no_idx.encode()?)?;

    // 2. GDN layer missing CONV state on n_pos > 0 must fail closed.
    let mut no_conv = base.clone();
    for layer in &mut no_conv.layers {
        if layer.row.layer_type == MHSP_LAYER_TYPE_GDN {
            layer.row.presence = MHSP_PRESENCE_GDN;
            if let Some(g) = layer.gdn.as_mut() {
                g.conv_state = None;
            }
        }
    }
    fs::write(tmp.path().join("no_conv.mhsp"), no_conv.encode()?)?;

    // 3. GDN layer missing recurrent state on n_pos > 0 must fail closed.
    let mut no_rec = base;
    for layer in &mut no_rec.layers {
        if layer.row.layer_type == MHSP_LAYER_TYPE_GDN {
            layer.row.presence = MHSP_PRESENCE_CONV;
            if let Some(g) = layer.gdn.as_mut() {
                g.state = None;
            }
        }
    }
    fs::write(tmp.path().join("no_rec.mhsp"), no_rec.encode()?)?;

    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    for name in ["no_idx.mhsp", "no_conv.mhsp", "no_rec.mhsp"] {
        let res = load_and_hydrate_pages(
            &cfg,
            &target,
            &[MongrelKvPageSpec::Path(name.to_owned())],
            None,
        );
        assert!(matches!(res, Err(OxilMongrelKvError::Validation(_))));
    }

    // 4. FP16 narrowing overflow (> 65504) and non-finite inputs fail closed.
    assert!(f32_to_act_bytes_checked(&[70_000.0_f32], true).is_err());
    assert!(f32_to_act_bytes_checked(&[-70_000.0_f32], true).is_err());
    assert!(f32_to_act_bytes_checked(&[f32::NAN], false).is_err());
    assert!(f32_to_act_bytes_checked(&[f32::INFINITY], false).is_err());
    assert_eq!(f32_to_act_bytes_checked(&[1.5, -2.25], true)?.len(), 4);
    assert_eq!(f32_to_act_bytes_checked(&[1.5, -2.25], false)?.len(), 4);
    Ok(())
}

#[test]
fn mkkv_cross_tenant_manifest_salt_and_multimodal_reject() -> Result<(), Box<dyn std::error::Error>>
{
    let conf_dir = conformance_dir();
    let tmp = TempDirGuard::new("mkkv_p1_4")?;
    let fa_bytes = fs::read(conf_dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv"))?;
    fs::write(tmp.path().join("p1.mkkv"), &fa_bytes)?;
    fs::write(tmp.path().join("p2.mkkv"), &fa_bytes)?;

    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());

    // 1. Cross-tenant multi-page composition MUST fail closed.
    let res_tenant = load_and_hydrate_pages(
        &cfg,
        &target,
        &[
            MongrelKvPageSpec::Object(MongrelKvPageObject {
                path: "p1.mkkv".to_owned(),
                page_handle: None,
                manifest_path: None,
                raw_path: None,
                pos_offset: Some(0),
                expected_crc32: None,
                expected_sha256: None,
                expected_system_prompt_sha256: None,
                expected_base_fingerprint: None,
                tenant_id: Some("tenant-a".to_owned()),
            }),
            MongrelKvPageSpec::Object(MongrelKvPageObject {
                path: "p2.mkkv".to_owned(),
                page_handle: None,
                manifest_path: None,
                raw_path: None,
                pos_offset: None,
                expected_crc32: None,
                expected_sha256: None,
                expected_system_prompt_sha256: None,
                expected_base_fingerprint: None,
                tenant_id: Some("tenant-b".to_owned()),
            }),
        ],
        None,
    );
    assert!(matches!(res_tenant, Err(OxilMongrelKvError::Security(_))));

    // 2. Manifest-backed base_fingerprint / system_prompt_sha256 enter isolation salt.
    let m1 = MemoryPageManifest {
        base_fingerprint: Some(BaseFingerprint {
            vo_basis_sha256: Some("a".repeat(64)),
            ..BaseFingerprint::default()
        }),
        ..MemoryPageManifest::default()
    };
    let m2 = MemoryPageManifest {
        base_fingerprint: Some(BaseFingerprint {
            vo_basis_sha256: Some("b".repeat(64)),
            ..BaseFingerprint::default()
        }),
        ..MemoryPageManifest::default()
    };
    fs::write(
        tmp.path().join("p1.mkkv.manifest.json"),
        serde_json::to_vec(&m1)?,
    )?;
    fs::write(
        tmp.path().join("p2.mkkv.manifest.json"),
        serde_json::to_vec(&m2)?,
    )?;
    let plan1 = load_and_hydrate_pages(
        &cfg,
        &target,
        &[MongrelKvPageSpec::Path("p1.mkkv".to_owned())],
        None,
    )?;
    let plan2 = load_and_hydrate_pages(
        &cfg,
        &target,
        &[MongrelKvPageSpec::Path("p2.mkkv".to_owned())],
        None,
    )?;
    assert_ne!(plan1.isolation().salt, plan2.isolation().salt);

    // 3. Multimodal + MongrelKV fails closed on both OpenAI and Anthropic helpers.
    let input = MongrelKvRequestInput {
        mongrel_kv_page: Some(MongrelKvPageSpec::Path("p1.mkkv".to_owned())),
        mongrel_kv_pages: None,
    };
    let mm_openai = vec![json!({
        "role": "user",
        "content": [
            { "type": "text", "text": "describe" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,AA==" } }
        ]
    })];
    let res_mm_oai = resolve_openai_mongrel_kv(Some(&cfg), &target, &input, &mm_openai);
    assert!(matches!(
        res_mm_oai,
        Err(OxilMongrelKvError::InvalidRequest(_))
    ));

    let mm_anth = vec![json!({
        "role": "user",
        "content": [
            { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AA==" } }
        ]
    })];
    let res_mm_anth = resolve_anthropic_mongrel_kv(Some(&cfg), &target, &input, None, &mm_anth);
    assert!(matches!(
        res_mm_anth,
        Err(OxilMongrelKvError::InvalidRequest(_))
    ));
    Ok(())
}

fn encode_base64_for_test(input: &[u8]) -> String {
    const ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHA[((triple >> 18) & 0x3f) as usize] as char);
        out.push(ALPHA[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(ALPHA[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ALPHA[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[test]
fn non_bolt_mkkv_coverage_duplicates_and_local_swa_stacking_guards()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = TempDirGuard::new("non_bolt_guards")?;
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;

    // 1. Non-Bolt 24-layer model with n_kv_heads=4, global_head_dim=128, local_head_dim=64.
    let mut non_bolt_kinds = vec![LayerAttentionKind::SlidingWindow { window: 256 }; 24];
    for lid in [5usize, 11, 17, 23] {
        non_bolt_kinds[lid] = LayerAttentionKind::Global;
    }
    let non_bolt_geom = UniversalTargetGeometry {
        family: "custom_gemma_4h_128d".to_owned(),
        num_layers: 24,
        num_kv_heads: 4,
        global_head_dim: 128,
        local_head_dim: 64,
        global_rope_dim: 64,
        global_rope_base: 100_000.0,
        rope_style: RopeStyle::NeoX,
        layer_kinds: non_bolt_kinds,
        has_k_norm_after_rope: false,
        max_context_tokens: 8192,
    };
    let non_bolt_target = OxilTargetArchitecture::Universal(non_bolt_geom.clone());

    let n_tokens = 2u32;
    let n_kv_heads = 4u16;
    let hd = 128u16;
    let elems = (n_tokens as usize) * usize::from(n_kv_heads) * usize::from(hd);
    let mut non_bolt_layers = Vec::new();
    for lid in [5u16, 11, 17, 23] {
        let k: Vec<f32> = (0..elems)
            .map(|i| f32::from(u16::try_from((i + usize::from(lid)) % 1024).unwrap_or(0)) * 0.001)
            .collect();
        let v: Vec<f32> = (0..elems)
            .map(|i| -f32::from(u16::try_from((i + usize::from(lid)) % 1024).unwrap_or(0)) * 0.001)
            .collect();
        let (k_data, k_scales_f16) = quantize_mkkv_tensor(&k, KvQuantKind::Int8Group32)?;
        let (v_data, v_scales_f16) = quantize_mkkv_tensor(&v, KvQuantKind::Int8Group32)?;
        non_bolt_layers.push(MkkvLayer {
            layer_id: lid,
            head_dim: hd,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        });
    }
    let non_bolt_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 0,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: non_bolt_layers.clone(),
    };
    let valid_blob = encode_mkkv_v2_with_options(&non_bolt_page, false)?;
    fs::write(tmp.path().join("custom_valid.mkkv"), &valid_blob)?;
    let plan = load_and_hydrate_pages(
        &cfg,
        &non_bolt_target,
        &[MongrelKvPageSpec::Path("custom_valid.mkkv".to_owned())],
        None,
    )?;
    let HydratedPrefixPlan::SparseMkkv(mkkv) = plan else {
        return Err("expected SparseMkkv".into());
    };
    assert_eq!(mkkv.total_tokens, 2);
    assert_eq!(mkkv.n_kv_heads, 4);
    assert_eq!(mkkv.unpopulated_swa_layers.len(), 20);

    // 2. Incomplete global coverage (only 3 of 4 global layers) MUST fail closed!
    let partial_global = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: non_bolt_layers[..3].to_vec(),
    };
    assert!(matches!(
        non_bolt_geom.validate_mkkv_page(&partial_global, 0),
        Err(OxilMongrelKvError::UnsupportedArchitecture(_))
    ));

    // 3. Duplicate layer_id MUST fail closed!
    let dup_layer = non_bolt_layers[0].clone();
    let dup_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![dup_layer.clone(), dup_layer],
    };
    assert!(matches!(
        non_bolt_geom.validate_mkkv_page(&dup_page, 0),
        Err(OxilMongrelKvError::Validation(_))
    ));

    // 4. Multi-page stacking with local SWA layers MUST fail closed!
    let conf_dir = conformance_dir();
    let swa_bytes = fs::read(conf_dir.join("positive/mkkv_v1_fa_plus_22_int4.mkkv"))?;
    fs::write(tmp.path().join("swa1.mkkv"), &swa_bytes)?;
    fs::write(tmp.path().join("swa2.mkkv"), &swa_bytes)?;
    let bolt_target =
        OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());
    let res_swa_stack = load_and_hydrate_pages(
        &cfg,
        &bolt_target,
        &[
            MongrelKvPageSpec::Path("swa1.mkkv".to_owned()),
            MongrelKvPageSpec::Path("swa2.mkkv".to_owned()),
        ],
        None,
    );
    assert!(matches!(
        res_swa_stack,
        Err(OxilMongrelKvError::Validation(_))
    ));
    Ok(())
}

#[test]
fn hybrid_captured_token_origin_and_non_ascending_mhsp_validation()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let tmp = TempDirGuard::new("hybrid_origin")?;
    let mhsp_bytes = fs::read(conf_dir.join("positive/mhsp_v2_int8_g32.mhsp"))?;
    let chsp_bytes = fs::read(conf_dir.join("positive/chsp_v2_int8_g32.chsp"))?;

    let mut mhsp = Qwen4StatePage::decode(&mhsp_bytes)?;
    mhsp.layers.reverse();
    let q4_geom = Qwen4TargetGeometry::from_mhsp_page(&mhsp);
    // Reversed layer table must still reconstruct exact indexed layer_types and validate!
    q4_geom.validate_mhsp_page(&mhsp)?;

    // Reject captured_token_origin != 0 on MHSP and CHSP!
    fs::write(tmp.path().join("q4.mhsp"), &mhsp_bytes)?;
    fs::write(tmp.path().join("c3.chsp"), &chsp_bytes)?;
    let bad_manifest = MemoryPageManifest {
        captured_token_origin: Some(4),
        ..MemoryPageManifest::default()
    };
    fs::write(
        tmp.path().join("q4.mhsp.manifest.json"),
        serde_json::to_vec(&bad_manifest)?,
    )?;
    fs::write(
        tmp.path().join("c3.chsp.manifest.json"),
        serde_json::to_vec(&bad_manifest)?,
    )?;
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    let q4_target = OxilTargetArchitecture::Qwen4Moe(q4_geom);
    let chsp = CascadeStatePage::decode(&chsp_bytes)?;
    let c3_target = OxilTargetArchitecture::Cascade3(CascadeTargetGeometry::from_chsp_page(&chsp));

    assert!(matches!(
        load_and_hydrate_pages(
            &cfg,
            &q4_target,
            &[MongrelKvPageSpec::Path("q4.mhsp".to_owned())],
            None,
        ),
        Err(OxilMongrelKvError::Validation(_))
    ));
    assert!(matches!(
        load_and_hydrate_pages(
            &cfg,
            &c3_target,
            &[MongrelKvPageSpec::Path("c3.chsp".to_owned())],
            None,
        ),
        Err(OxilMongrelKvError::Validation(_))
    ));
    Ok(())
}

#[tokio::test]
async fn page_cache_put_delete_props_and_tenant_isolated_handle_hydration()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let tmp = TempDirGuard::new("page_cache_http")?;
    let cfg = Arc::new(MongrelKvServerConfig::from_allowed_dirs(vec![
        tmp.path().to_path_buf(),
    ])?);
    let bolt_target =
        OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());

    // 1. /props reflects disabled vs enabled capability flags accurately.
    let props_disabled =
        MongrelKvProps::for_target(Some("bolt-e4b".to_owned()), Some(&bolt_target), None);
    assert!(!props_disabled.supports_mongrel_kv);
    assert_eq!(props_disabled.mongrel_kv_format, "none");

    let props_enabled = MongrelKvProps::for_target(
        Some("bolt-e4b".to_owned()),
        Some(&bolt_target),
        Some(cfg.as_ref()),
    );
    assert!(props_enabled.supports_mongrel_kv);
    assert!(props_enabled.supports_mongrel_kv_v2);
    assert!(props_enabled.supports_mongrel_kv_page_cache);
    assert!(props_enabled.supports_mongrel_kv_binary_put);
    assert!(props_enabled.supports_mongrel_kv_kv_min_pos);
    assert!(!props_enabled.supports_mongrel_kv_hybrid);
    assert_eq!(props_enabled.mongrel_kv_format, "mkkv");

    // 2. Binary PUT + JSON PUT + tenant-isolated handle hydration + DELETE over real Axum handlers.
    let mkkv_bytes = fs::read(conf_dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv"))?;
    let mut bin_headers = HeaderMap::new();
    bin_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    bin_headers.insert("x-tenant-id", HeaderValue::from_static("tenant-alpha"));
    bin_headers.insert("x-mongrelkv-handle", HeaderValue::from_static("handle-bin"));

    // Disabled config fails closed with 400.
    let disabled_resp = handle_put_page(
        None,
        Some(&bolt_target),
        &bin_headers,
        &Bytes::from(mkkv_bytes.clone()),
    );
    assert_eq!(disabled_resp.status(), StatusCode::BAD_REQUEST);

    // Enabled binary PUT succeeds (200) and stores in tenant-alpha.
    let ok_resp = handle_put_page(
        Some(cfg.as_ref()),
        Some(&bolt_target),
        &bin_headers,
        &Bytes::from(mkkv_bytes.clone()),
    );
    assert_eq!(ok_resp.status(), StatusCode::OK);
    assert_eq!(cfg.page_store().len(), 1);

    // Hydrating handle-bin as tenant-alpha succeeds; hydrating as tenant-beta fails closed!
    let spec_alpha = MongrelKvPageSpec::Object(MongrelKvPageObject {
        page_handle: Some("handle-bin".to_owned()),
        tenant_id: Some("tenant-alpha".to_owned()),
        ..MongrelKvPageObject::default()
    });
    let plan = load_and_hydrate_pages(&cfg, &bolt_target, &[spec_alpha], None)?;
    assert_eq!(plan.prefix_tokens(), 4);

    let spec_beta = MongrelKvPageSpec::Object(MongrelKvPageObject {
        page_handle: Some("handle-bin".to_owned()),
        tenant_id: Some("tenant-beta".to_owned()),
        ..MongrelKvPageObject::default()
    });
    assert!(matches!(
        load_and_hydrate_pages(&cfg, &bolt_target, &[spec_beta], None),
        Err(OxilMongrelKvError::InvalidRequest(_))
    ));

    // JSON PUT with base64 payload succeeds and registers under tenant-beta.
    let json_body = serde_json::to_vec(&json!({
        "page_handle": "handle-json",
        "tenant_id": "tenant-beta",
        "mongrel_kv_v2_b64": encode_base64_for_test(&mkkv_bytes),
    }))?;
    let mut json_headers = HeaderMap::new();
    json_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let json_resp = handle_put_page(
        Some(cfg.as_ref()),
        Some(&bolt_target),
        &json_headers,
        &Bytes::from(json_body),
    );
    assert_eq!(json_resp.status(), StatusCode::OK);
    assert_eq!(cfg.page_store().len(), 2);

    // Cross-tenant DELETE returns 404; owning-tenant DELETE returns 200 and evicts!
    let mut beta_headers = HeaderMap::new();
    beta_headers.insert("x-tenant-id", HeaderValue::from_static("tenant-beta"));
    let del_wrong = handle_delete_page(Some(cfg.as_ref()), &beta_headers, "handle-bin");
    assert_eq!(del_wrong.status(), StatusCode::NOT_FOUND);

    let del_ok = handle_delete_page(Some(cfg.as_ref()), &bin_headers, "handle-bin");
    assert_eq!(del_ok.status(), StatusCode::OK);
    assert_eq!(cfg.page_store().len(), 1);

    // Verify Axum Router mount for /props, POST /v1/mongrelkv/pages, DELETE /v1/mongrelkv/pages/{handle}.
    let state = Arc::new((cfg, bolt_target));
    let app =
        Router::new()
            .route(
                "/props",
                get(
                    |State(st): State<
                        Arc<(Arc<MongrelKvServerConfig>, OxilTargetArchitecture)>,
                    >| async move {
                        Json(MongrelKvProps::for_target(
                            Some("bolt-e4b".to_owned()),
                            Some(&st.1),
                            Some(st.0.as_ref()),
                        ))
                    },
                ),
            )
            .route(
                "/v1/mongrelkv/pages",
                post(
                    |State(st): State<
                        Arc<(Arc<MongrelKvServerConfig>, OxilTargetArchitecture)>,
                    >,
                     headers: HeaderMap,
                     body: Bytes| async move {
                        handle_put_page(Some(st.0.as_ref()), Some(&st.1), &headers, &body)
                    },
                ),
            )
            .route(
                "/v1/mongrelkv/pages/{handle}",
                delete(
                    |State(st): State<
                        Arc<(Arc<MongrelKvServerConfig>, OxilTargetArchitecture)>,
                    >,
                     headers: HeaderMap,
                     AxumPath(h): AxumPath<String>| async move {
                        handle_delete_page(Some(st.0.as_ref()), &headers, &h)
                    },
                ),
            )
            .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let mut stream = TcpStream::connect(addr).await?;
    stream
        .write_all(b"GET /props HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await?;
    let mut resp_bytes = Vec::new();
    stream.read_to_end(&mut resp_bytes).await?;
    let resp_str = String::from_utf8(resp_bytes)?;
    assert!(resp_str.starts_with("HTTP/1.1 200 OK"));
    assert!(resp_str.contains("\"supports_mongrel_kv\":true"));
    assert!(resp_str.contains("\"mongrel_kv_format\":\"mkkv\""));
    handle.abort();
    Ok(())
}

#[test]
fn mhsp_pool_stride_mismatch_against_target_idx_kpool_fails_closed()
-> Result<(), Box<dyn std::error::Error>> {
    let raw = fs::read(conformance_dir().join("positive/mhsp_v2_int8_g32.mhsp"))?;
    let mut page = Qwen4StatePage::decode(&raw)?;
    let target = Qwen4TargetGeometry::from_mhsp_page(&page);
    target.validate_mhsp_page(&page)?;

    // Mutate a QSA row's pool_stride so it disagrees with header/target idx_kpool.
    let Some(qsa_row) = page
        .layers
        .iter_mut()
        .find(|l| (l.row.presence & mongrelkv::MHSP_PRESENCE_INDEXER) != 0)
    else {
        return Err("positive MHSP fixture missing QSA indexer layer".into());
    };
    qsa_row.row.pool_stride = if target.idx_kpool == 4 { 2 } else { 4 };
    let Err(err) = target.validate_mhsp_page(&page) else {
        return Err("pool_stride != idx_kpool must fail closed".into());
    };
    assert!(matches!(
        err,
        OxilMongrelKvError::UnsupportedArchitecture(_)
    ));
    Ok(())
}

#[test]
fn manifest_validity_window_enforced_by_default() -> Result<(), Box<dyn std::error::Error>> {
    let guard = TempDirGuard::new("valid_ts")?;
    let dir = &guard.0;
    let raw = fs::read(conformance_dir().join("positive/mkkv_v1_bf16.mkkv"))?;
    let page_path = dir.join("ts.mkkv");
    fs::write(&page_path, &raw)?;
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![dir.clone()])?;
    assert!(cfg.enforce_validity_window);
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());
    let spec = MongrelKvPageSpec::from_path(page_path.to_string_lossy().into_owned());

    let make_mf = |vfrom: i64, vto: i64| {
        format!(
            r#"{{"memory_id":1,"revision_id":1,"parent_id":null,"lineage_id":1,"principal_scope":[1,1],"policy_generation":1,"transaction_generation":1,"valid_from_ts":{vfrom},"valid_to_ts":{vto},"content_hash":"","source_byte_ranges":[[0,1]],"tokenizer_fingerprint":"tok","token_ids":[1],"byte_token_map":[[0,0]],"embedder_fingerprint":"none","representation_kind":"mongrel_kv","model_fingerprint":"mod","adapter_fingerprint":null,"layer_set":[5,11,17,23],"shape":[1,1,1],"dtype":"bf16","quantization":"bf16","position_contract":"rope_delta","payload_reference":"ts.mkkv","checksum":""}}"#
        )
    };
    let mf_path = dir.join("ts.manifest.json");
    // Expired manifest (valid_to_ts in the past) must fail closed.
    fs::write(&mf_path, make_mf(1, 1_000))?;
    assert!(load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec), None).is_err());
    // Not-yet-valid manifest (valid_from_ts in the future) must fail closed.
    fs::write(&mf_path, make_mf(4_102_444_800, 0))?;
    assert!(load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec), None).is_err());
    // Unbounded window (valid_to_ts == 0) must succeed.
    fs::write(&mf_path, make_mf(1, 0))?;
    let _ = load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec), None)?;
    Ok(())
}

#[test]
fn conformance_dir_resolves_from_cargo_metadata_without_sibling_repo()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = conformance_dir_from_cargo_metadata()
        .ok_or("cargo metadata must resolve mongrelkv conformance directory offline")?;
    assert!(
        dir.join("vectors.json").is_file(),
        "resolved conformance dir '{}' missing vectors.json",
        dir.display()
    );
    let sibling = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../mongrelkv/conformance");
    assert_ne!(
        dir, sibling,
        "resolved conformance dir must come from Cargo's pinned mongrelkv checkout, not a sibling repo"
    );
    Ok(())
}

#[test]
fn mongrelkv_max_tokens_clamps_against_n_pos_and_fails_closed_on_overflow() {
    // 1. Default/large max_tokens (32_768) clamps cleanly to remaining context budget.
    assert_eq!(
        resolve_mongrelkv_max_tokens(240_000, 200, 32_768, 262_144),
        Ok(21_944)
    );
    // 2. Zero or negative generation headroom fails closed with total_input.
    assert_eq!(
        resolve_mongrelkv_max_tokens(262_100, 44, 16, 262_144),
        Err(262_144)
    );
    assert_eq!(
        resolve_mongrelkv_max_tokens(262_144, 1, 16, 262_144),
        Err(262_145)
    );
    // 3. Unclamped when within budget, and floor of 1 token when requested == 0.
    assert_eq!(resolve_mongrelkv_max_tokens(100, 50, 512, 262_144), Ok(512));
    assert_eq!(resolve_mongrelkv_max_tokens(100, 50, 0, 262_144), Ok(1));
    // 4. Overflow-safe saturating addition fails closed instead of wrapping.
    assert_eq!(
        resolve_mongrelkv_max_tokens(usize::MAX, 10, 32_768, 262_144),
        Err(usize::MAX)
    );
}

#[test]
fn auto_generated_page_handle_never_overwrites_or_aliases_explicit_handle()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let tmp = TempDirGuard::new("auto_handle_collision")?;
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());

    let blob_a = fs::read(conf_dir.join("positive/mkkv_v1_bf16.mkkv"))?;
    let blob_b = fs::read(conf_dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv"))?;
    let sha_a = sha256_hex(&blob_a);
    let sha_b = sha256_hex(&blob_b);
    assert_ne!(sha_a, sha_b);

    // 1. Explicitly register blob_a under the auto handle that blob_b would generate.
    let colliding_handle = format!("mk_{}", &sha_b[..24]);
    let exp_summary = cfg.page_store().put_validated(
        "tenant-1",
        Some(&colliding_handle),
        blob_a.clone(),
        Some(&target),
        false,
    )?;
    assert_eq!(exp_summary.page_handle, colliding_handle);

    // Auto-register blob_b in the same tenant: must disambiguate to `_1` and preserve blob_a.
    let auto_b =
        cfg.page_store()
            .put_validated("tenant-1", None, blob_b.clone(), Some(&target), false)?;
    assert_eq!(auto_b.page_handle, format!("{colliding_handle}_1"));
    assert_eq!(
        cfg.page_store()
            .get("tenant-1", &colliding_handle)?
            .0
            .as_ref(),
        blob_a.as_slice()
    );
    assert_eq!(
        cfg.page_store()
            .get("tenant-1", &auto_b.page_handle)?
            .0
            .as_ref(),
        blob_b.as_slice()
    );

    // 2. Explicitly register blob_a under its own auto-handle name, then auto-register blob_a:
    // must disambiguate so deleting the auto handle cannot delete the explicit handle.
    let own_handle = format!("mk_{}", &sha_a[..24]);
    let _ = cfg.page_store().put_validated(
        "tenant-2",
        Some(&own_handle),
        blob_a.clone(),
        Some(&target),
        false,
    )?;
    let auto_a =
        cfg.page_store()
            .put_validated("tenant-2", None, blob_a.clone(), Some(&target), false)?;
    assert_eq!(auto_a.page_handle, format!("{own_handle}_1"));
    assert!(cfg.page_store().delete("tenant-2", &auto_a.page_handle)?);
    assert_eq!(
        cfg.page_store().get("tenant-2", &own_handle)?.0.as_ref(),
        blob_a.as_slice()
    );

    // 3. Pure auto-generated upload of identical blob_b twice idempotently reuses the same handle.
    let first =
        cfg.page_store()
            .put_validated("tenant-3", None, blob_b.clone(), Some(&target), false)?;
    let count_before = cfg.page_store().len();
    let second = cfg
        .page_store()
        .put_validated("tenant-3", None, blob_b, Some(&target), false)?;
    assert_eq!(first.page_handle, second.page_handle);
    assert_eq!(cfg.page_store().len(), count_before);
    Ok(())
}

#[test]
fn page_store_isolates_anonymous_from_default_tenant_and_rejects_conflicting_headers()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let tmp = TempDirGuard::new("anon_default_headers")?;
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());
    let blob = fs::read(conf_dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv"))?;

    // 1. Upload under explicit X-Tenant-Id: default.
    let mut default_headers = HeaderMap::new();
    default_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    default_headers.insert("x-tenant-id", HeaderValue::from_static("default"));
    default_headers.insert(
        "x-mongrelkv-handle",
        HeaderValue::from_static("shared-name"),
    );
    let resp_def = handle_put_page(
        Some(&cfg),
        Some(&target),
        &default_headers,
        &Bytes::from(blob.clone()),
    );
    assert_eq!(resp_def.status(), StatusCode::OK);

    // Anonymous caller (omitting X-Tenant-Id / tenant_id) must NOT read or delete "default"'s page.
    let anon_spec_shared = MongrelKvPageSpec::Object(MongrelKvPageObject {
        page_handle: Some("shared-name".to_owned()),
        tenant_id: None,
        ..MongrelKvPageObject::default()
    });
    assert!(matches!(
        load_and_hydrate_pages(&cfg, &target, &[anon_spec_shared], None),
        Err(OxilMongrelKvError::InvalidRequest(_))
    ));
    let anon_headers = HeaderMap::new();
    assert_eq!(
        handle_delete_page(Some(&cfg), &anon_headers, "shared-name").status(),
        StatusCode::NOT_FOUND
    );

    // Explicit tenant_id: "default" CAN hydrate its own page.
    let def_spec_shared = MongrelKvPageSpec::Object(MongrelKvPageObject {
        page_handle: Some("shared-name".to_owned()),
        tenant_id: Some("default".to_owned()),
        ..MongrelKvPageObject::default()
    });
    assert_eq!(
        load_and_hydrate_pages(&cfg, &target, &[def_spec_shared], None)?.prefix_tokens(),
        4
    );

    // 2. Upload anonymously (no X-Tenant-Id); explicit "default" cannot read or delete it.
    let mut anon_put_headers = HeaderMap::new();
    anon_put_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    anon_put_headers.insert("x-mongrelkv-handle", HeaderValue::from_static("anon-page"));
    assert_eq!(
        handle_put_page(
            Some(&cfg),
            Some(&target),
            &anon_put_headers,
            &Bytes::from(blob.clone()),
        )
        .status(),
        StatusCode::OK
    );
    let def_spec_anon = MongrelKvPageSpec::Object(MongrelKvPageObject {
        page_handle: Some("anon-page".to_owned()),
        tenant_id: Some("default".to_owned()),
        ..MongrelKvPageObject::default()
    });
    assert!(matches!(
        load_and_hydrate_pages(&cfg, &target, &[def_spec_anon], None),
        Err(OxilMongrelKvError::InvalidRequest(_))
    ));
    assert_eq!(
        handle_delete_page(Some(&cfg), &default_headers, "anon-page").status(),
        StatusCode::NOT_FOUND
    );
    let anon_spec_ok = MongrelKvPageSpec::Object(MongrelKvPageObject {
        page_handle: Some("anon-page".to_owned()),
        tenant_id: None,
        ..MongrelKvPageObject::default()
    });
    assert_eq!(
        load_and_hydrate_pages(&cfg, &target, &[anon_spec_ok], None)?.prefix_tokens(),
        4
    );
    assert_eq!(
        handle_delete_page(Some(&cfg), &anon_headers, "anon-page").status(),
        StatusCode::OK
    );

    // 3. Duplicate conflicting X-Tenant-Id headers fail closed with HTTP 400 on PUT and DELETE.
    let mut dup_tenant = HeaderMap::new();
    dup_tenant.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    dup_tenant.append("x-tenant-id", HeaderValue::from_static("tenant-a"));
    dup_tenant.append("x-tenant-id", HeaderValue::from_static("tenant-b"));
    assert_eq!(
        handle_put_page(
            Some(&cfg),
            Some(&target),
            &dup_tenant,
            &Bytes::from(blob.clone()),
        )
        .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        handle_delete_page(Some(&cfg), &dup_tenant, "shared-name").status(),
        StatusCode::BAD_REQUEST
    );

    // 4. Conflicting X-MongrelKV-Handle vs X-MongrelKV-Page-Id headers fail closed with HTTP 400.
    let mut dup_handle = HeaderMap::new();
    dup_handle.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    dup_handle.insert("x-mongrelkv-handle", HeaderValue::from_static("h1"));
    dup_handle.insert("x-mongrelkv-page-id", HeaderValue::from_static("h2"));
    assert_eq!(
        handle_put_page(
            Some(&cfg),
            Some(&target),
            &dup_handle,
            &Bytes::from(blob.clone()),
        )
        .status(),
        StatusCode::BAD_REQUEST
    );

    // 5. Conflicting JSON body tenant_id/page_handle vs headers fail closed with HTTP 400.
    let b64 = encode_base64_for_test(&blob);
    let mut conflict_json_headers = HeaderMap::new();
    conflict_json_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    conflict_json_headers.insert("x-tenant-id", HeaderValue::from_static("header-tenant"));
    let body_bad_tenant = serde_json::to_vec(&json!({
        "tenant_id": "body-tenant",
        "mongrel_kv_v2_b64": b64,
    }))?;
    assert_eq!(
        handle_put_page(
            Some(&cfg),
            Some(&target),
            &conflict_json_headers,
            &Bytes::from(body_bad_tenant),
        )
        .status(),
        StatusCode::BAD_REQUEST
    );

    let mut conflict_handle_headers = HeaderMap::new();
    conflict_handle_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    conflict_handle_headers.insert("x-mongrelkv-handle", HeaderValue::from_static("hdr-h"));
    let body_bad_handle = serde_json::to_vec(&json!({
        "page_handle": "body-h",
        "mongrel_kv_v2_b64": b64,
    }))?;
    assert_eq!(
        handle_put_page(
            Some(&cfg),
            Some(&target),
            &conflict_handle_headers,
            &Bytes::from(body_bad_handle),
        )
        .status(),
        StatusCode::BAD_REQUEST
    );

    // 6. Untrusted tenant_id containing a NUL byte fails closed instead of panicking.
    fs::write(tmp.path().join("nul_test.mkkv"), &blob)?;
    let nul_spec = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "nul_test.mkkv".to_owned(),
        tenant_id: Some("bad\0tenant".to_owned()),
        ..MongrelKvPageObject::default()
    });
    assert!(matches!(
        load_and_hydrate_pages(&cfg, &target, &[nul_spec], None),
        Err(OxilMongrelKvError::Security(_))
    ));
    Ok(())
}

#[test]
fn page_store_get_is_zero_copy_arc_and_rejects_corrupt_numerics()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let tmp = TempDirGuard::new("arc_zero_copy")?;
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());

    let blob = fs::read(conf_dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv"))?;
    let summary = cfg.page_store().put_validated(
        "tenant-z",
        Some("p0"),
        blob.clone(),
        Some(&target),
        true,
    )?;
    let (a, sha_a) = cfg.page_store().get("tenant-z", &summary.page_handle)?;
    let (b, sha_b) = cfg.page_store().get("tenant-z", &summary.page_handle)?;
    assert!(
        Arc::ptr_eq(&a, &b),
        "MongrelKvPageStore::get() must return shared zero-copy Arc<[u8]>"
    );
    assert_eq!(sha_a, sha_b);
    assert_eq!(a.as_ref(), blob.as_slice());

    // Corrupt a BF16 element inside a valid BF16 MKKV page to NaN (0x7FC0) and verify PUT rejects it.
    let mut bad_bf16 = fs::read(conf_dir.join("positive/mkkv_v1_bf16.mkkv"))?;
    let header_plus_desc = 20 + 22;
    bad_bf16[header_plus_desc] = 0xC0;
    bad_bf16[header_plus_desc + 1] = 0x7F;
    assert!(
        cfg.page_store()
            .put_validated("tenant-z", Some("bad"), bad_bf16, Some(&target), true)
            .is_err(),
        "corrupt BF16 NaN payload must be rejected by page_store.put_validated"
    );
    Ok(())
}

#[test]
fn direct_target_dtype_hydration_bit_exact_across_all_11_positive_vectors()
-> Result<(), Box<dyn std::error::Error>> {
    let (conf_dir, vectors) = load_vectors_json()?;
    let positive = vectors["positive"]
        .as_array()
        .ok_or("missing positive array in vectors.json")?;
    let mut cfg = MongrelKvServerConfig::from_allowed_dirs(vec![conf_dir.clone()])?;
    cfg.strict_bolt_geometry = true;

    for entry in positive {
        let id = entry["id"].as_str().ok_or("missing id")?;
        let fmt = entry["format"].as_str().ok_or("missing format")?;
        let rel_path = entry["path"].as_str().ok_or("missing path")?;
        let expected_sha = entry["sha256"].as_str().ok_or("missing sha256")?.to_owned();
        let spec = MongrelKvPageSpec::Object(MongrelKvPageObject {
            path: rel_path.to_owned(),
            expected_sha256: Some(expected_sha),
            ..MongrelKvPageObject::default()
        });

        let target = match fmt {
            "MKKV" => {
                OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default())
            }
            "MHSP" => {
                let raw = fs::read(conf_dir.join(rel_path))?;
                let decoded = Qwen4StatePage::decode(&raw)?;
                OxilTargetArchitecture::Qwen4Moe(Qwen4TargetGeometry::from_mhsp_page(&decoded))
            }
            "CHSP" => {
                let raw = fs::read(conf_dir.join(rel_path))?;
                let decoded = CascadeStatePage::decode(&raw)?;
                OxilTargetArchitecture::Cascade3(CascadeTargetGeometry::from_chsp_page(&decoded))
            }
            other => return Err(format!("unexpected format {other}").into()),
        };

        let ref_plan = load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec), None)?;
        for (dtype, act_is_f16) in [(HydrationDType::F16, true), (HydrationDType::Bf16, false)] {
            let direct_plan = load_and_hydrate_pages_with_dtype(
                &cfg,
                &target,
                std::slice::from_ref(&spec),
                None,
                dtype,
            )?;
            assert_eq!(ref_plan.isolation(), direct_plan.isolation());
            match (&ref_plan, &direct_plan) {
                (HydratedPrefixPlan::SparseMkkv(r), HydratedPrefixPlan::SparseMkkv(d)) => {
                    assert_eq!(r.layers.len(), d.layers.len());
                    for (rl, dl) in r.layers.iter().zip(d.layers.iter()) {
                        assert_eq!(dl.kv_dtype, dtype);
                        assert!(dl.k_h_t_d.is_empty() && dl.v_h_t_d.is_empty());
                        let exp_k = f32_to_act_bytes_checked(&rl.k_h_t_d, act_is_f16)?;
                        let exp_v = f32_to_act_bytes_checked(&rl.v_h_t_d, act_is_f16)?;
                        assert_eq!(
                            dl.k_act_bytes.as_deref(),
                            Some(exp_k.as_slice()),
                            "{id}: MKKV layer {} K {dtype:?} parity mismatch",
                            rl.layer_id
                        );
                        assert_eq!(
                            dl.v_act_bytes.as_deref(),
                            Some(exp_v.as_slice()),
                            "{id}: MKKV layer {} V {dtype:?} parity mismatch",
                            rl.layer_id
                        );
                    }
                    // CPU FP32 reference pool must fail closed on compact non-FP32 plans.
                    let mut pool =
                        SparseKvCpuPool::new(&UniversalTargetGeometry::bolt_e4b_default());
                    assert!(pool.inject_sparse(d).is_err());
                }
                (HydratedPrefixPlan::Qwen4Mhsp(r), HydratedPrefixPlan::Qwen4Mhsp(d)) => {
                    assert_eq!(r.gdn_layers, d.gdn_layers, "{id}: GDN layers must match");
                    assert_eq!(r.ple_conv, d.ple_conv, "{id}: ple_conv must match");
                    assert_eq!(r.ple_token_history, d.ple_token_history);
                    assert_eq!(r.last_h_nextn, d.last_h_nextn);
                    for (rq, dq) in r.qsa_layers.iter().zip(d.qsa_layers.iter()) {
                        assert_eq!(dq.kv_dtype, dtype);
                        assert!(dq.k_h_t_d.is_empty() && dq.v_h_t_d.is_empty());
                        assert_eq!(rq.indexer_ring, dq.indexer_ring);
                        assert_eq!(rq.pooled_index_keys, dq.pooled_index_keys);
                        let exp_k = f32_to_act_bytes_checked(&rq.k_h_t_d, act_is_f16)?;
                        let exp_v = f32_to_act_bytes_checked(&rq.v_h_t_d, act_is_f16)?;
                        assert_eq!(
                            dq.k_act_bytes.as_deref(),
                            Some(exp_k.as_slice()),
                            "{id}: MHSP layer {} K {dtype:?} parity mismatch",
                            rq.layer_id
                        );
                        assert_eq!(
                            dq.v_act_bytes.as_deref(),
                            Some(exp_v.as_slice()),
                            "{id}: MHSP layer {} V {dtype:?} parity mismatch",
                            rq.layer_id
                        );
                    }
                    let mut cache = Qwen4CpuCache::default();
                    assert!(cache.hydrate_from_mhsp(d).is_err());
                }
                (HydratedPrefixPlan::CascadeChsp(r), HydratedPrefixPlan::CascadeChsp(d)) => {
                    assert_eq!(r.mamba_layers, d.mamba_layers);
                    assert_eq!(r.last_hidden, d.last_hidden);
                    for (ra, da) in r.attn_layers.iter().zip(d.attn_layers.iter()) {
                        assert_eq!(da.kv_dtype, dtype);
                        assert!(da.k_h_t_d.is_empty() && da.v_h_t_d.is_empty());
                        let exp_k = f32_to_act_bytes_checked(&ra.k_h_t_d, act_is_f16)?;
                        let exp_v = f32_to_act_bytes_checked(&ra.v_h_t_d, act_is_f16)?;
                        assert_eq!(
                            da.k_act_bytes.as_deref(),
                            Some(exp_k.as_slice()),
                            "{id}: CHSP attn {} K {dtype:?} parity mismatch",
                            ra.attn_idx
                        );
                        assert_eq!(
                            da.v_act_bytes.as_deref(),
                            Some(exp_v.as_slice()),
                            "{id}: CHSP attn {} V {dtype:?} parity mismatch",
                            ra.attn_idx
                        );
                    }
                    let mut cache = CascadeCpuCache::default();
                    assert!(cache.hydrate_from_chsp(d).is_err());
                }
                _ => return Err(format!("{id}: plan variant mismatch").into()),
            }
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::similar_names)]
fn parallel_large_mkkv_rope_and_overflow_fail_closed_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = TempDirGuard::new("parallel_parity")?;
    let n_tokens = 1024u32;
    let n_kv = 2u16;
    let hd = 512u16;
    let n_el = (n_tokens as usize) * usize::from(n_kv) * usize::from(hd);
    let k_vals: Vec<f32> = (0..n_el)
        .map(|i| (((i * 37) % 1000) as f32 - 500.0) * 0.004)
        .collect();
    let v_vals: Vec<f32> = (0..n_el)
        .map(|i| (((i * 53) % 1000) as f32 - 500.0) * 0.004)
        .collect();
    let (k_bf16, ks_bf16) = quantize_mkkv_tensor(&k_vals, KvQuantKind::Bf16)?;
    let (v_bf16, vs_bf16) = quantize_mkkv_tensor(&v_vals, KvQuantKind::Bf16)?;
    let (k_q8, ks_q8) = quantize_mkkv_tensor(&k_vals, KvQuantKind::Int8Group32)?;
    let (v_q8, vs_q8) = quantize_mkkv_tensor(&v_vals, KvQuantKind::Int8Group32)?;
    let (k_q4, ks_q4) = quantize_mkkv_tensor(&k_vals, KvQuantKind::Int4Group32)?;
    let (v_q4, vs_q4) = quantize_mkkv_tensor(&v_vals, KvQuantKind::Int4Group32)?;

    let layers = vec![
        MkkvLayer {
            layer_id: 5,
            head_dim: hd,
            is_global: true,
            quant: Some(KvQuantKind::Bf16),
            k_data: k_bf16,
            v_data: v_bf16,
            k_scales_f16: ks_bf16,
            v_scales_f16: vs_bf16,
        },
        MkkvLayer {
            layer_id: 11,
            head_dim: hd,
            is_global: true,
            quant: Some(KvQuantKind::Int4Group32),
            k_data: k_q4.clone(),
            v_data: v_q4.clone(),
            k_scales_f16: ks_q4.clone(),
            v_scales_f16: vs_q4.clone(),
        },
        MkkvLayer {
            layer_id: 17,
            head_dim: hd,
            is_global: true,
            quant: Some(KvQuantKind::Int4Group32),
            k_data: k_q4,
            v_data: v_q4,
            k_scales_f16: ks_q4,
            v_scales_f16: vs_q4,
        },
        MkkvLayer {
            layer_id: 23,
            head_dim: hd,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: k_q8,
            v_data: v_q8,
            k_scales_f16: ks_q8,
            v_scales_f16: vs_q8,
        },
    ];
    let page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens,
        n_kv_heads: n_kv,
        is_mixed_v2: true,
        layers,
    };
    let wire = encode_mkkv_v2_with_options(&page, true)?;
    fs::write(tmp.path().join("large_mixed.mkkv"), &wire)?;

    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());

    // Verify bit-exact parity for both pos_offset=0 AND pos_offset=512 (RoPE rebasing)
    // across parallel multi-threaded F32, F16, and BF16 paths!
    for pos_off in [0u32, 512u32] {
        let spec = MongrelKvPageSpec::Object(MongrelKvPageObject {
            path: "large_mixed.mkkv".to_owned(),
            pos_offset: Some(pos_off),
            expected_sha256: Some(sha256_hex(&wire)),
            ..MongrelKvPageObject::default()
        });
        let HydratedPrefixPlan::SparseMkkv(f32_plan) =
            load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec), None)?
        else {
            return Err("expected SparseMkkv".into());
        };
        // Cross-check FP32 output directly against canonical mongrelkv::dequantize_mkkv_layer_to_f32
        // + rebase_rope_keys_f32!
        let canonical = mongrelkv::decode_mkkv_with_options(&wire, true)?;
        for (l_idx, layer) in canonical.layers.iter().enumerate() {
            let (mut ref_k_thd, ref_v_thd) = mongrelkv::dequantize_mkkv_layer_to_f32(
                layer,
                canonical.quant,
                canonical.n_tokens,
                canonical.n_kv_heads,
            )?;
            if pos_off > 0 {
                ref_k_thd = rebase_rope_keys_f32(
                    &ref_k_thd,
                    usize::from(hd),
                    i128::from(pos_off),
                    128,
                    1_000_000.0,
                    RopeStyle::Gemma4Proportional,
                    1.0,
                    None,
                    false,
                    0.0,
                )?;
            }
            let got_k_thd = htd_to_thd(
                &f32_plan.layers[l_idx].k_h_t_d,
                usize::from(n_kv),
                n_tokens as usize,
                usize::from(hd),
            );
            let got_v_thd = htd_to_thd(
                &f32_plan.layers[l_idx].v_h_t_d,
                usize::from(n_kv),
                n_tokens as usize,
                usize::from(hd),
            );
            assert_eq!(got_k_thd.len(), ref_k_thd.len());
            for i in 0..ref_k_thd.len() {
                assert_eq!(
                    got_k_thd[i].to_bits(),
                    ref_k_thd[i].to_bits(),
                    "pos_off={pos_off} layer {l_idx} K[{i}] FP32 bit mismatch"
                );
                assert_eq!(
                    got_v_thd[i].to_bits(),
                    ref_v_thd[i].to_bits(),
                    "pos_off={pos_off} layer {l_idx} V[{i}] FP32 bit mismatch"
                );
            }
        }

        // Cross-check direct F16 & BF16 paths bit-for-bit against f32_to_act_bytes_checked.
        for (dtype, act_is_f16) in [(HydrationDType::F16, true), (HydrationDType::Bf16, false)] {
            let HydratedPrefixPlan::SparseMkkv(compact) = load_and_hydrate_pages_with_dtype(
                &cfg,
                &target,
                std::slice::from_ref(&spec),
                None,
                dtype,
            )?
            else {
                return Err("expected SparseMkkv".into());
            };
            for (rl, dl) in f32_plan.layers.iter().zip(compact.layers.iter()) {
                assert_eq!(
                    dl.k_act_bytes.as_deref(),
                    Some(f32_to_act_bytes_checked(&rl.k_h_t_d, act_is_f16)?.as_slice()),
                    "pos_off={pos_off} layer {} K {dtype:?} mismatch",
                    rl.layer_id
                );
                assert_eq!(
                    dl.v_act_bytes.as_deref(),
                    Some(f32_to_act_bytes_checked(&rl.v_h_t_d, act_is_f16)?.as_slice()),
                    "pos_off={pos_off} layer {} V {dtype:?} mismatch",
                    rl.layer_id
                );
            }
        }
    }

    // Fail-closed test: BF16 value 100_000.0 succeeds in F32 & BF16, but MUST fail closed in F16!
    let mut big_k = vec![1.0_f32; 4 * usize::from(n_kv) * usize::from(hd)];
    big_k[7] = 100_000.0;
    let big_v = vec![1.0_f32; 4 * usize::from(n_kv) * usize::from(hd)];
    let (bk, bks) = quantize_mkkv_tensor(&big_k, KvQuantKind::Bf16)?;
    let (bv, bvs) = quantize_mkkv_tensor(&big_v, KvQuantKind::Bf16)?;
    let big_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens: 4,
        n_kv_heads: n_kv,
        is_mixed_v2: false,
        layers: [5u16, 11, 17, 23]
            .into_iter()
            .map(|lid| MkkvLayer {
                layer_id: lid,
                head_dim: hd,
                is_global: true,
                quant: None,
                k_data: bk.clone(),
                v_data: bv.clone(),
                k_scales_f16: bks.clone(),
                v_scales_f16: bvs.clone(),
            })
            .collect(),
    };
    let big_wire = mongrelkv::encode_mkkv_v1_with_options(&big_page, true)?;
    fs::write(tmp.path().join("big_bf16.mkkv"), &big_wire)?;
    let big_spec = MongrelKvPageSpec::from_path("big_bf16.mkkv");
    assert!(
        load_and_hydrate_pages_with_dtype(
            &cfg,
            &target,
            std::slice::from_ref(&big_spec),
            None,
            HydrationDType::Bf16,
        )
        .is_ok(),
        "100_000.0 is finite in BF16"
    );
    assert!(
        load_and_hydrate_pages_with_dtype(&cfg, &target, &[big_spec], None, HydrationDType::F16,)
            .is_err(),
        "100_000.0 overflows F16 and MUST fail closed in direct F16 hydration"
    );

    // Fail-closed test: MKKV INT8_G32 non-canonical -128 in wire bytes rejected in all dtypes!
    let (mut q8_k, q8_ks) = quantize_mkkv_tensor(&big_v, KvQuantKind::Int8Group32)?;
    let (q8_v, q8_vs) = quantize_mkkv_tensor(&big_v, KvQuantKind::Int8Group32)?;
    let valid_q8_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 4,
        n_kv_heads: n_kv,
        is_mixed_v2: false,
        layers: [5u16, 11, 17, 23]
            .into_iter()
            .map(|lid| MkkvLayer {
                layer_id: lid,
                head_dim: hd,
                is_global: true,
                quant: None,
                k_data: q8_k.clone(),
                v_data: q8_v.clone(),
                k_scales_f16: q8_ks.clone(),
                v_scales_f16: q8_vs.clone(),
            })
            .collect(),
    };
    let mut bad_q8_wire = mongrelkv::encode_mkkv_v1_with_options(&valid_q8_page, true)?;
    // Corrupt first byte of layer 5 k_data (offset 20 header + 22 v1 desc) to -128 (0x80).
    q8_k[0] = 0x80;
    bad_q8_wire[20 + 22] = q8_k[0];
    fs::write(tmp.path().join("bad_i8_min.mkkv"), &bad_q8_wire)?;
    let bad_q8_spec = MongrelKvPageSpec::from_path("bad_i8_min.mkkv");
    for dtype in [
        HydrationDType::F32,
        HydrationDType::F16,
        HydrationDType::Bf16,
    ] {
        assert!(
            load_and_hydrate_pages_with_dtype(
                &cfg,
                &target,
                std::slice::from_ref(&bad_q8_spec),
                None,
                dtype,
            )
            .is_err(),
            "non-canonical INT8 -128 MUST fail closed for {dtype:?}"
        );
    }

    // Parallel f32_to_act_bytes_checked parity & non-finite fail-closed test (> 65_536 elems).
    let large_f32: Vec<f32> = (0..100_000)
        .map(|i| (((i * 29) % 1000) as f32 - 500.0) * 0.01)
        .collect();
    let f16_bytes = f32_to_act_bytes_checked(&large_f32, true)?;
    let bf16_bytes = f32_to_act_bytes_checked(&large_f32, false)?;
    assert_eq!(f16_bytes.len(), large_f32.len() * 2);
    assert_eq!(bf16_bytes.len(), large_f32.len() * 2);
    for (i, &v) in large_f32.iter().enumerate() {
        assert_eq!(
            u16::from_le_bytes([f16_bytes[2 * i], f16_bytes[2 * i + 1]]),
            mongrelkv::f32_to_f16(v)
        );
        assert_eq!(
            u16::from_le_bytes([bf16_bytes[2 * i], bf16_bytes[2 * i + 1]]),
            mongrelkv::f32_to_bf16(v)
        );
    }
    let mut bad_large = large_f32;
    bad_large[77_777] = f32::NAN;
    assert!(f32_to_act_bytes_checked(&bad_large, true).is_err());
    assert!(f32_to_act_bytes_checked(&bad_large, false).is_err());
    bad_large[77_777] = 70_000.0;
    assert!(f32_to_act_bytes_checked(&bad_large, true).is_err());
    assert!(f32_to_act_bytes_checked(&bad_large, false).is_ok());

    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::similar_names)]
fn parallel_large_mhsp_and_chsp_direct_dtype_bit_exact_and_fail_closed()
-> Result<(), Box<dyn std::error::Error>> {
    use mongrelkv::{
        CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage,
        HybridEnvelope, HybridFamily, HybridRecurrentQuant, MHSP_INDEXER_RING_ENTRIES,
        MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN,
        MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV, Qwen4GdnState, Qwen4Header, Qwen4IndexerState,
        Qwen4KvType, Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage, quantize_f32_to_f16_bytes,
        quantize_f32_to_q8_0_bytes,
    };

    let tmp = TempDirGuard::new("parallel_hybrid_parity")?;
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;

    // 1. Large parallel MHSP v2 (> 1 MiB payload => exercises multi-threaded branch)
    //    for BOTH F16 and Q8_0 KV, and BOTH Int8Group32 and Bf16 recurrent states!
    let n_pos = 512u32;
    for (kv_type, rec_quant, tag) in [
        (
            Qwen4KvType::F16,
            HybridRecurrentQuant::Int8Group32,
            "f16_i8",
        ),
        (Qwen4KvType::Q8_0, HybridRecurrentQuant::Bf16, "q8_bf16"),
    ] {
        let tok_hist: Vec<i32> = (0..n_pos).map(|i| (i % 500).cast_signed() + 1).collect();
        let mut tok_le = Vec::with_capacity((n_pos as usize) * 4);
        for &t in &tok_hist {
            tok_le.extend_from_slice(&t.to_le_bytes());
        }
        let header = Qwen4Header {
            hidden: 128,
            n_layers: 8,
            n_qsa: 4,
            n_gdn: 4,
            n_kv_heads: 2,
            head_dim: 256,
            idx_hd: 32,
            idx_kpool: 16,
            ple_index: 0,
            hc: 2,
            gdn_nk: 4,
            gdn_nv: 8,
            gdn_dk: 32,
            gdn_dv: 32,
            gdn_dconv: 4,
            ple_conv_k: 3,
            ple_ngram: 4,
            vocab: 4096,
            kv_type,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        };
        let kv_el = (n_pos as usize) * 2 * 256;
        let k_f32: Vec<f32> = (0..kv_el)
            .map(|i| (((i * 19) % 400) as f32 - 200.0) * 0.005)
            .collect();
        let v_f32: Vec<f32> = (0..kv_el)
            .map(|i| (((i * 31) % 400) as f32 - 200.0) * 0.005)
            .collect();
        let (k_wire, v_wire) = match kv_type {
            Qwen4KvType::F16 => (
                quantize_f32_to_f16_bytes(&k_f32, "k")?,
                quantize_f32_to_f16_bytes(&v_f32, "v")?,
            ),
            Qwen4KvType::Q8_0 => (
                quantize_f32_to_q8_0_bytes(&k_f32, "k")?,
                quantize_f32_to_q8_0_bytes(&v_f32, "v")?,
            ),
        };
        let ring = vec![0.125_f32; MHSP_INDEXER_RING_ENTRIES * 32];
        let n_pool = n_pos / 16;
        let pooled = vec![-0.25_f32; (n_pool as usize) * 32];
        let conv = vec![0.5_f32; header.gdn_conv_elements()?];
        let rec: Vec<f32> = (0..header.gdn_state_elements()?)
            .map(|i| (((i * 11) % 200) as f32 - 100.0) * 0.01)
            .collect();
        let mut layers = Vec::new();
        for lid in 0..8u16 {
            if lid % 2 == 1 {
                layers.push(Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: lid,
                        layer_type: MHSP_LAYER_TYPE_QSA,
                        presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride: 16,
                        n_pool,
                        reserved: 0,
                    },
                    k_bytes: Some(k_wire.clone()),
                    v_bytes: Some(v_wire.clone()),
                    indexer: Some(Qwen4IndexerState {
                        ring: ring.clone(),
                        pooled_keys: pooled.clone(),
                    }),
                    gdn: None,
                });
            } else {
                layers.push(Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: lid,
                        layer_type: MHSP_LAYER_TYPE_GDN,
                        presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                        pool_stride: 16,
                        n_pool,
                        reserved: 0,
                    },
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                    gdn: Some(Qwen4GdnState {
                        conv_state: Some(conv.clone()),
                        state: Some(rec.clone()),
                    }),
                });
            }
        }
        let page = Qwen4StatePage {
            envelope: HybridEnvelope::new_with_quant(
                HybridFamily::Qwen4,
                n_pos,
                n_pos * 2,
                [1u8; 32],
                [2u8; 32],
                [0u8; 32],
                mongrelkv::sha256_bytes(&tok_le),
                rec_quant,
            ),
            header: header.clone(),
            layers,
            ple_conv: vec![0.1_f32; header.ple_conv_elements()?],
            tok_hist,
            last_h_nextn: vec![0.2_f32; header.nextn_elements()?],
        };
        let target = OxilTargetArchitecture::Qwen4Moe(Qwen4TargetGeometry::from_mhsp_page(&page));
        let wire = page.encode_with_quant(rec_quant)?;
        let fname = format!("par_mhsp_{tag}.mhsp");
        fs::write(tmp.path().join(&fname), &wire)?;
        let spec = MongrelKvPageSpec::Object(MongrelKvPageObject {
            path: fname,
            expected_sha256: Some(sha256_hex(&wire)),
            ..MongrelKvPageObject::default()
        });

        let HydratedPrefixPlan::Qwen4Mhsp(f32_mhsp) =
            load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec), None)?
        else {
            return Err("expected Qwen4Mhsp".into());
        };
        // Cross-check FP32 hydration against canonical mongrelkv::Qwen4StatePage::decode!
        let canonical = Qwen4StatePage::decode(&wire)?;
        let mut qsa_i = 0usize;
        let mut gdn_i = 0usize;
        for cl in &canonical.layers {
            if cl.row.layer_type == MHSP_LAYER_TYPE_QSA {
                let ref_k_thd = mongrelkv::dequantize_hybrid_kv_to_f32(
                    cl.k_bytes.as_deref().ok_or("missing canonical K")?,
                    header.kv_type.is_q8_0(),
                    n_pos,
                    header.n_kv_heads,
                    header.head_dim,
                    "MHSP K",
                )?;
                let got_k_thd = htd_to_thd(
                    &f32_mhsp.qsa_layers[qsa_i].k_h_t_d,
                    header.n_kv_heads as usize,
                    n_pos as usize,
                    header.head_dim as usize,
                );
                assert_eq!(got_k_thd.len(), ref_k_thd.len());
                for i in 0..ref_k_thd.len() {
                    assert_eq!(got_k_thd[i].to_bits(), ref_k_thd[i].to_bits());
                }
                qsa_i += 1;
            } else {
                let ref_gdn = cl.gdn.as_ref().ok_or("missing canonical gdn")?;
                assert_eq!(
                    f32_mhsp.gdn_layers[gdn_i].recurrent_state.as_deref(),
                    ref_gdn.state.as_deref()
                );
                gdn_i += 1;
            }
        }
        // Cross-check direct F16 & BF16 paths bit-exact against reference narrowing.
        for (dtype, act_is_f16) in [(HydrationDType::F16, true), (HydrationDType::Bf16, false)] {
            let HydratedPrefixPlan::Qwen4Mhsp(compact) = load_and_hydrate_pages_with_dtype(
                &cfg,
                &target,
                std::slice::from_ref(&spec),
                None,
                dtype,
            )?
            else {
                return Err("expected Qwen4Mhsp".into());
            };
            for (rq, dq) in f32_mhsp.qsa_layers.iter().zip(compact.qsa_layers.iter()) {
                assert_eq!(
                    dq.k_act_bytes.as_deref(),
                    Some(f32_to_act_bytes_checked(&rq.k_h_t_d, act_is_f16)?.as_slice()),
                    "MHSP {tag} layer {} K {dtype:?} mismatch",
                    rq.layer_id
                );
                assert_eq!(
                    dq.v_act_bytes.as_deref(),
                    Some(f32_to_act_bytes_checked(&rq.v_h_t_d, act_is_f16)?.as_slice()),
                    "MHSP {tag} layer {} V {dtype:?} mismatch",
                    rq.layer_id
                );
            }
        }
    }

    // 2. Large parallel CHSP v2 (> 1 MiB payload) for F16 and Q8_0 KV.
    for (kv_type, rec_quant, tag) in [
        (
            CascadeKvType::F16,
            HybridRecurrentQuant::Int8Group32,
            "f16_i8",
        ),
        (CascadeKvType::Q8_0, HybridRecurrentQuant::Bf16, "q8_bf16"),
    ] {
        let header = CascadeHeader {
            hidden: 128,
            n_mamba: 4,
            n_attn: 4,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 256,
            rope_dim: 0,
            ssm_conv_kernel: 4,
            ssm_inner_size: 256,
            ssm_n_groups: 2,
            ssm_state_size: 32,
            ssm_n_heads: 4,
            ssm_head_dim: 64,
            kv_type,
            last_hidden_valid: 1,
            position_contract: b"nope_v1".to_vec(),
            layer_pattern: b"MAMAMAMA".to_vec(),
        };
        let kv_el = (n_pos as usize) * 2 * 256;
        let k_f32: Vec<f32> = (0..kv_el)
            .map(|i| (((i * 23) % 400) as f32 - 200.0) * 0.005)
            .collect();
        let v_f32: Vec<f32> = (0..kv_el)
            .map(|i| (((i * 43) % 400) as f32 - 200.0) * 0.005)
            .collect();
        let (k_wire, v_wire) = match kv_type {
            CascadeKvType::F16 => (
                quantize_f32_to_f16_bytes(&k_f32, "k")?,
                quantize_f32_to_f16_bytes(&v_f32, "v")?,
            ),
            CascadeKvType::Q8_0 => (
                quantize_f32_to_q8_0_bytes(&k_f32, "k")?,
                quantize_f32_to_q8_0_bytes(&v_f32, "v")?,
            ),
        };
        let page = CascadeStatePage {
            envelope: HybridEnvelope::new_with_quant(
                HybridFamily::Cascade,
                n_pos,
                n_pos * 2,
                [3u8; 32],
                [4u8; 32],
                [0u8; 32],
                [5u8; 32],
                rec_quant,
            ),
            header: header.clone(),
            mamba_layers: (0..4)
                .map(|_| CascadeMambaLayer {
                    conv_state: vec![0.25_f32; header.conv_elements().unwrap_or(0)],
                    ssm_state: vec![-0.125_f32; header.ssm_elements().unwrap_or(0)],
                })
                .collect(),
            attn_layers: (0..4)
                .map(|_| CascadeAttnLayer {
                    k_bytes: k_wire.clone(),
                    v_bytes: v_wire.clone(),
                })
                .collect(),
            last_hidden: vec![0.5_f32; 128],
        };
        let target = OxilTargetArchitecture::Cascade3(CascadeTargetGeometry::from_chsp_page(&page));
        let wire = page.encode_with_quant(rec_quant)?;
        let fname = format!("par_chsp_{tag}.chsp");
        fs::write(tmp.path().join(&fname), &wire)?;
        let spec = MongrelKvPageSpec::from_path(fname);

        let HydratedPrefixPlan::CascadeChsp(f32_chsp) =
            load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec), None)?
        else {
            return Err("expected CascadeChsp".into());
        };
        for (dtype, act_is_f16) in [(HydrationDType::F16, true), (HydrationDType::Bf16, false)] {
            let HydratedPrefixPlan::CascadeChsp(compact) = load_and_hydrate_pages_with_dtype(
                &cfg,
                &target,
                std::slice::from_ref(&spec),
                None,
                dtype,
            )?
            else {
                return Err("expected CascadeChsp".into());
            };
            for (ra, da) in f32_chsp.attn_layers.iter().zip(compact.attn_layers.iter()) {
                assert_eq!(
                    da.k_act_bytes.as_deref(),
                    Some(f32_to_act_bytes_checked(&ra.k_h_t_d, act_is_f16)?.as_slice()),
                    "CHSP {tag} attn {} K {dtype:?} mismatch",
                    ra.attn_idx
                );
                assert_eq!(
                    da.v_act_bytes.as_deref(),
                    Some(f32_to_act_bytes_checked(&ra.v_h_t_d, act_is_f16)?.as_slice()),
                    "CHSP {tag} attn {} V {dtype:?} mismatch",
                    ra.attn_idx
                );
            }
        }
    }

    Ok(())
}

#[test]
fn gemma4_30l_60l_e2b_generic_global_scope8_and_fail_closed()
-> Result<(), Box<dyn std::error::Error>> {
    fn build_scope8_bf16(
        ver: u16,
        nkv: u16,
        ntok: u32,
        lids: &[u16],
        hd: u16,
        v1_is_glob: u8,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"MKKV");
        out.extend_from_slice(&ver.to_le_bytes());
        out.push(8u8);
        out.push(if ver == 1 { 0u8 } else { 0xFFu8 });
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&nkv.to_le_bytes());
        out.extend_from_slice(&ntok.to_le_bytes());
        out.extend_from_slice(&u16::try_from(lids.len()).unwrap_or(0).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let dlen = ntok * u32::from(nkv) * u32::from(hd) * 2;
        for &lid in lids {
            out.extend_from_slice(&lid.to_le_bytes());
            out.extend_from_slice(&hd.to_le_bytes());
            if ver == 1 {
                out.push(v1_is_glob);
                out.push(0u8);
            } else {
                out.push(1u8);
                out.push(0u8);
                out.push(0u8);
                out.push(0u8);
            }
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for _ in 0..(dlen) {
                out.extend_from_slice(&0x3F80u16.to_le_bytes());
            }
        }
        out
    }

    fn make_gemma4_target(
        family: &str,
        num_layers: u16,
        global_lids: &[u16],
        global_kv_heads: u16,
    ) -> UniversalTargetGeometry {
        let layer_kinds = (0..num_layers)
            .map(|lid| {
                if global_lids.contains(&lid) {
                    oxil_mongrelkv::LayerAttentionKind::Global
                } else {
                    oxil_mongrelkv::LayerAttentionKind::SlidingWindow { window: 512 }
                }
            })
            .collect();
        UniversalTargetGeometry {
            family: family.to_owned(),
            num_layers,
            num_kv_heads: global_kv_heads,
            global_head_dim: 512,
            local_head_dim: 256,
            global_rope_dim: 128,
            global_rope_base: 1_000_000.0,
            rope_style: RopeStyle::Gemma4Proportional,
            layer_kinds,
            has_k_norm_after_rope: false,
            max_context_tokens: 131_072,
        }
    }

    let tmp = TempDirGuard::new("gemma4_scope8")?;
    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;

    // 1. Gemma 4 30L (global [5,11,17,23,29], 2 KV heads) v2 + non-zero RoPE pos_offset
    let g30 = make_gemma4_target("gemma4_26b_a4b", 30, &[5, 11, 17, 23, 29], 2);
    let wire30 = build_scope8_bf16(2, 2, 4, &[5, 11, 17, 23, 29], 512, 1);
    fs::write(tmp.path().join("g30.mkkv"), &wire30)?;
    let spec30 = MongrelKvPageSpec::Object(oxil_mongrelkv::MongrelKvPageObject {
        path: "g30.mkkv".to_owned(),
        pos_offset: Some(16),
        ..Default::default()
    });
    let HydratedPrefixPlan::SparseMkkv(plan30) = load_and_hydrate_pages(
        &cfg,
        &OxilTargetArchitecture::Universal(g30.clone()),
        &[spec30],
        None,
    )?
    else {
        return Err("expected SparseMkkv for 30L".into());
    };
    assert_eq!(plan30.scope, None);
    assert_eq!(plan30.scope_id, 8);
    assert_eq!(plan30.layers.len(), 5);
    assert_eq!(plan30.unpopulated_swa_layers.len(), 25);
    let mut pool30 = SparseKvCpuPool::new(&g30);
    pool30.inject_sparse(&plan30)?;
    let mut partial30 = plan30.clone();
    partial30.layers.pop();
    let mut pool30_partial = SparseKvCpuPool::new(&g30);
    assert!(pool30_partial.inject_sparse(&partial30).is_err());

    // 2. Gemma 4 60L (global [5,11,...,59], 4 KV heads) v1
    let lids60 = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59];
    let g60 = make_gemma4_target("gemma4_31b", 60, &lids60, 4);
    let wire60 = build_scope8_bf16(1, 4, 2, &lids60, 512, 1);
    fs::write(tmp.path().join("g60.mkkv"), &wire60)?;
    let HydratedPrefixPlan::SparseMkkv(plan60) = load_and_hydrate_pages(
        &cfg,
        &OxilTargetArchitecture::Universal(g60.clone()),
        &[MongrelKvPageSpec::from_path("g60.mkkv")],
        None,
    )?
    else {
        return Err("expected SparseMkkv for 60L".into());
    };
    assert_eq!(plan60.scope_id, 8);
    assert_eq!(plan60.layers.len(), 10);

    // 3. Gemma 4 E2B ([4,9,14], 1 KV head) v2
    let ge2b = make_gemma4_target("gemma4_e2b", 15, &[4, 9, 14], 1);
    let wire_e2b = build_scope8_bf16(2, 1, 3, &[4, 9, 14], 512, 1);
    fs::write(tmp.path().join("ge2b.mkkv"), &wire_e2b)?;
    let HydratedPrefixPlan::SparseMkkv(plan_e2b) = load_and_hydrate_pages(
        &cfg,
        &OxilTargetArchitecture::Universal(ge2b),
        &[MongrelKvPageSpec::from_path("ge2b.mkkv")],
        None,
    )?
    else {
        return Err("expected SparseMkkv for E2B".into());
    };
    assert_eq!(plan_e2b.scope_id, 8);
    assert_eq!(plan_e2b.layers.len(), 3);

    // 4. 24L fa_5_11_17_23 page MUST fail closed on 30L and 60L Gemma 4!
    let mut layers24 = Vec::new();
    for lid in [5u16, 11, 17, 23] {
        let data = [0x80u8, 0x3Fu8].repeat(2 * 2 * 512);
        layers24.push(MkkvLayer {
            layer_id: lid,
            head_dim: 512,
            is_global: true,
            quant: None,
            k_data: data.clone(),
            v_data: data,
            k_scales_f16: Vec::new(),
            v_scales_f16: Vec::new(),
        });
    }
    let page24 = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens: 2,
        n_kv_heads: 2,
        is_mixed_v2: false,
        layers: layers24,
    };
    let wire24 = mongrelkv::encode_mkkv_v1_with_options(&page24, false)?;
    fs::write(tmp.path().join("p24.mkkv"), &wire24)?;
    assert!(
        load_and_hydrate_pages(
            &cfg,
            &OxilTargetArchitecture::Universal(g30.clone()),
            &[MongrelKvPageSpec::from_path("p24.mkkv")],
            None,
        )
        .is_err(),
        "24L page must fail closed on 30L Gemma 4"
    );
    assert!(
        load_and_hydrate_pages(
            &cfg,
            &OxilTargetArchitecture::Universal(g60),
            &[MongrelKvPageSpec::from_path("p24.mkkv")],
            None,
        )
        .is_err(),
        "24L page must fail closed on 60L Gemma 4"
    );

    // 5. strict_bolt_geometry=true rejects scope_id=8; negative wire forms fail closed
    let mut strict_cfg = cfg.clone();
    strict_cfg.strict_bolt_geometry = true;
    assert!(
        load_and_hydrate_pages(
            &strict_cfg,
            &OxilTargetArchitecture::Universal(g30.clone()),
            &[MongrelKvPageSpec::from_path("g30.mkkv")],
            None,
        )
        .is_err(),
        "strict_bolt_geometry must reject scope_id=8"
    );
    for (name, bad) in [
        ("nonasc.mkkv", build_scope8_bf16(2, 2, 1, &[11, 5], 64, 1)),
        ("dup.mkkv", build_scope8_bf16(2, 2, 1, &[5, 5], 64, 1)),
        ("v1loc.mkkv", build_scope8_bf16(1, 2, 1, &[5, 11], 64, 0)),
        ("empty.mkkv", build_scope8_bf16(2, 2, 1, &[], 64, 1)),
        (
            "too_many.mkkv",
            build_scope8_bf16(2, 1, 1, &(0u16..65).collect::<Vec<_>>(), 32, 1),
        ),
    ] {
        fs::write(tmp.path().join(name), &bad)?;
        assert!(
            load_and_hydrate_pages(
                &cfg,
                &OxilTargetArchitecture::Universal(g30.clone()),
                &[MongrelKvPageSpec::from_path(name)],
                None,
            )
            .is_err(),
            "negative scope_id=8 case {name} must fail closed"
        );
    }

    Ok(())
}

#[test]
fn page_store_true_lru_promotes_on_get_and_bumps_generation()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let blob = fs::read(conf_dir.join("positive/mkkv_v1_bf16.mkkv"))?;
    let store = oxil_mongrelkv::MongrelKvPageStore::with_limits(2, 64 * 1024 * 1024);
    assert_eq!(store.generation(), 0);

    store.put_validated("t1", Some("a"), blob.as_slice(), None, false)?;
    store.put_validated("t1", Some("b"), blob.as_slice(), None, false)?;
    assert_eq!(store.generation(), 2);

    // Touch "a" via get(): under true LRU, "a" moves to MRU so "b" is now LRU!
    let _ = store.get("t1", "a")?;
    // Inserting "c" must evict "b", NOT "a".
    store.put_validated("t1", Some("c"), blob.as_slice(), None, false)?;
    assert_eq!(store.len(), 2);
    assert!(
        store.get("t1", "a").is_ok(),
        "touched MRU entry 'a' must survive"
    );
    assert!(
        store.get("t1", "c").is_ok(),
        "new entry 'c' must be present"
    );
    assert!(
        store.get("t1", "b").is_err(),
        "untouched LRU entry 'b' must be evicted"
    );

    assert!(store.delete("t1", "a")?);
    assert_eq!(store.generation(), 4);
    Ok(())
}

#[test]
fn toctou_digest_cache_and_opt_in_immutable_path_cache_enforce_security()
-> Result<(), Box<dyn std::error::Error>> {
    let conf_dir = conformance_dir();
    let tmp = TempDirGuard::new("wave2_cache")?;
    let page_a = fs::read(conf_dir.join("positive/mkkv_v1_bf16.mkkv"))?;
    let page_b = fs::read(conf_dir.join("positive/mkkv_v1_int8_g32.mkkv"))?;
    let target = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());

    let page_path = tmp.path().join("mutable.mkkv");
    fs::write(&page_path, &page_a)?;

    // 1. Default (`immutable_page_cache = false`): TOCTOU-safe digest cache reuses hydration on
    // identical bytes, and detects in-place file overwrites immediately.
    let mut cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    assert!(!cfg.immutable_page_cache);

    let spec_t1 = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "mutable.mkkv".to_owned(),
        tenant_id: Some("tenant-a".to_owned()),
        ..MongrelKvPageObject::default()
    });
    let plan1 = load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec_t1), None)?;
    assert_eq!(cfg.cache_stats().digest_misses, 1);
    assert_eq!(cfg.cache_stats().digest_hits, 0);
    assert_eq!(cfg.cache_stats().immutable_path_hits, 0);

    // Second request with same bytes hits digest cache, and different tenant gets distinct salt.
    let spec_t2 = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "mutable.mkkv".to_owned(),
        tenant_id: Some("tenant-b".to_owned()),
        ..MongrelKvPageObject::default()
    });
    let plan2 = load_and_hydrate_pages(&cfg, &target, &[spec_t2], None)?;
    assert_eq!(cfg.cache_stats().digest_hits, 1);
    assert_ne!(plan1.isolation().salt, plan2.isolation().salt);

    // Per-request CRC32/SHA-256 pins are still enforced on digest cache hits.
    let bad_pin = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "mutable.mkkv".to_owned(),
        expected_crc32: Some(0xDEAD_BEEF),
        ..MongrelKvPageObject::default()
    });
    assert!(load_and_hydrate_pages(&cfg, &target, &[bad_pin], None).is_err());

    // Overwrite file in-place: default mode MUST re-read & miss digest cache (TOCTOU-safe).
    fs::write(&page_path, &page_b)?;
    let _plan_b = load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec_t1), None)?;
    assert_eq!(cfg.cache_stats().digest_misses, 2);

    // Overwrite with corrupt bytes: default mode MUST fail closed.
    fs::write(&page_path, b"NOT_A_VALID_PAGE")?;
    assert!(load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec_t1), None).is_err());

    // 2. Opt-in `immutable_page_cache = true`: warm path hits without touching disk, still
    // enforces per-request constraints, and `invalidate_immutable_page_cache()` clears cleanly.
    fs::write(&page_path, &page_a)?;
    cfg.immutable_page_cache = true;
    let _ = load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec_t1), None)?;
    let hits_before = cfg.cache_stats().immutable_path_hits;

    // Remove underlying file: immutable path cache serves without disk I/O.
    fs::remove_file(&page_path)?;
    let _ = load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec_t1), None)?;
    assert_eq!(cfg.cache_stats().immutable_path_hits, hits_before + 1);

    // Wrong expected_sha256 STILL fails closed on immutable path cache hit.
    let bad_sha = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "mutable.mkkv".to_owned(),
        tenant_id: Some("tenant-a".to_owned()),
        expected_sha256: Some("0".repeat(64)),
        ..MongrelKvPageObject::default()
    });
    assert!(load_and_hydrate_pages(&cfg, &target, &[bad_sha], None).is_err());

    // Explicit invalidation forces reload from disk (which now fails since file was removed).
    cfg.invalidate_immutable_page_cache();
    assert!(load_and_hydrate_pages(&cfg, &target, std::slice::from_ref(&spec_t1), None).is_err());
    Ok(())
}

#[test]
fn scope8_bf16_accepts_none_manifest_quant_alias_via_single_dirfd_bundle()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = TempDirGuard::new("scope8_none_alias")?;
    let mut g30_kinds = Vec::with_capacity(30);
    for l in 0..30 {
        if (l + 1) % 6 == 0 {
            g30_kinds.push(LayerAttentionKind::Global);
        } else {
            g30_kinds.push(LayerAttentionKind::SlidingWindow { window: 1024 });
        }
    }
    let g30 = UniversalTargetGeometry {
        family: "gemma4".to_owned(),
        num_layers: 30,
        num_kv_heads: 2,
        global_head_dim: 64,
        local_head_dim: 64,
        global_rope_dim: 64,
        global_rope_base: 1_000_000.0,
        rope_style: RopeStyle::Gemma4Proportional,
        layer_kinds: g30_kinds,
        has_k_norm_after_rope: false,
        max_context_tokens: 4096,
    };

    // Build a valid scope_id=8 v1 BF16 page for 30L Gemma 4 global layers [5, 11, 17, 23, 29].
    let lids = [5u16, 11, 17, 23, 29];
    let n_tokens = 2u32;
    let n_kv = 2u16;
    let hd = 64u16;
    let dlen = n_tokens * u32::from(n_kv) * u32::from(hd) * 2;
    let mut wire = Vec::new();
    wire.extend_from_slice(b"MKKV");
    wire.extend_from_slice(&1u16.to_le_bytes());
    wire.push(8u8); // generic_global
    wire.push(0u8); // bf16
    wire.extend_from_slice(&0u16.to_le_bytes());
    wire.extend_from_slice(&n_kv.to_le_bytes());
    wire.extend_from_slice(&n_tokens.to_le_bytes());
    wire.extend_from_slice(&u16::try_from(lids.len()).unwrap_or(0).to_le_bytes());
    wire.extend_from_slice(&0u16.to_le_bytes());
    let plane = [0x80u8, 0x3Fu8].repeat(usize::from(n_kv) * (n_tokens as usize) * usize::from(hd));
    for &lid in &lids {
        wire.extend_from_slice(&lid.to_le_bytes());
        wire.extend_from_slice(&hd.to_le_bytes());
        wire.push(1u8);
        wire.push(0u8);
        wire.extend_from_slice(&dlen.to_le_bytes());
        wire.extend_from_slice(&dlen.to_le_bytes());
        wire.extend_from_slice(&0u32.to_le_bytes());
        wire.extend_from_slice(&0u32.to_le_bytes());
        wire.extend_from_slice(&plane);
        wire.extend_from_slice(&plane);
    }

    fs::write(tmp.path().join("g30_none.mkkv"), &wire)?;
    let golden_raw = fs::read(conformance_dir().join("security/golden_manifest.json"))?;
    let mut manifest: MemoryPageManifest = serde_json::from_slice(&golden_raw)?;
    manifest.quantization = "none".to_owned();
    manifest.layer_set = vec![5, 11, 17, 23, 29];
    manifest.content_hash.clear();
    manifest.checksum.clear();
    manifest.manifest_hmac_hex = None;
    manifest.valid_from_ts = 0;
    manifest.valid_to_ts = 0;
    manifest.system_prompt_sha256 = None;
    manifest.base_fingerprint = None;
    fs::write(
        tmp.path().join("g30_none.manifest.json"),
        serde_json::to_vec(&manifest)?,
    )?;

    let mut cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    cfg.require_manifest = true;
    let plan = load_and_hydrate_pages(
        &cfg,
        &OxilTargetArchitecture::Universal(g30),
        &[MongrelKvPageSpec::from_path("g30_none.mkkv")],
        None,
    )?;
    let HydratedPrefixPlan::SparseMkkv(m) = plan else {
        return Err("expected SparseMkkv".into());
    };
    assert_eq!(m.scope_id, 8);
    assert_eq!(m.layers.len(), 5);
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn qwen4_gdn_v_head_mod_hk_permutation_matches_gguf_layout_and_fails_closed()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Exact parity with `oxil-models/src/qwen4/gdn.rs::layout_tests` (`HK=2, HV=6`).
    let (hk, hv, dk, dv, dconv_minus_1) = (2usize, 6usize, 4usize, 3usize, 3usize);
    let qk_dim = 2 * hk * dk;
    let conv_dim = qk_dim + hv * dv;
    let mut conv_hf = vec![0.0_f32; dconv_minus_1 * conv_dim];
    for row in 0..dconv_minus_1 {
        let base = row * conv_dim;
        for c in 0..qk_dim {
            conv_hf[base + c] = 1000.0 * (row as f32) + (c as f32) + 0.5;
        }
        for h in 0..hv {
            for d in 0..dv {
                conv_hf[base + qk_dim + h * dv + d] =
                    10_000.0 * (row as f32) + 100.0 * (h as f32) + (d as f32);
            }
        }
    }
    let conv_gguf = oxil_mongrelkv::permute_qwen4_gdn_conv_v_head_mod_hk(
        &conv_hf,
        dconv_minus_1,
        hk,
        hv,
        dk,
        dv,
    )?;
    // Canonical `gguf_idx = g * HK + kh` <- `hf_idx = kh * v_per_k + g` for HK=2, HV=6:
    let expected_perm = [0usize, 3, 1, 4, 2, 5];
    for row in 0..dconv_minus_1 {
        let base = row * conv_dim;
        assert_eq!(
            &conv_gguf[base..base + qk_dim],
            &conv_hf[base..base + qk_dim]
        );
        for (hv_g, &hv_hf) in expected_perm.iter().enumerate() {
            let g_off = base + qk_dim + hv_g * dv;
            let hf_off = base + qk_dim + hv_hf * dv;
            assert_eq!(&conv_gguf[g_off..g_off + dv], &conv_hf[hf_off..hf_off + dv]);
        }
    }

    let head_elems = dv * dk;
    let mut rec_hf = vec![0.0_f32; hv * head_elems];
    for h in 0..hv {
        for e in 0..head_elems {
            rec_hf[h * head_elems + e] = 100.0 * (h as f32) + (e as f32);
        }
    }
    let rec_gguf =
        oxil_mongrelkv::permute_qwen4_gdn_recurrent_v_head_mod_hk(&rec_hf, hk, hv, dv, dk)?;
    for (hv_g, &hv_hf) in expected_perm.iter().enumerate() {
        let g_off = hv_g * head_elems;
        let hf_off = hv_hf * head_elems;
        assert_eq!(
            &rec_gguf[g_off..g_off + head_elems],
            &rec_hf[hf_off..hf_off + head_elems]
        );
    }

    // 2. Qwen4-35B-A3B production head ratio (`HK=16, HV=32`, `v_per_k=2`):
    //    first 16 GGUF heads take even HF heads (0, 2, ..., 30); next 16 take odd HF heads (1, 3, ..., 31).
    let rec32_hf: Vec<f32> = (0..(32 * 4)).map(|i| (i / 4) as f32).collect();
    let rec32_gguf =
        oxil_mongrelkv::permute_qwen4_gdn_recurrent_v_head_mod_hk(&rec32_hf, 16, 32, 2, 2)?;
    for hv_g in 0..32usize {
        let expected_hf = if hv_g < 16 {
            2 * hv_g
        } else {
            2 * (hv_g - 16) + 1
        };
        assert_eq!(
            rec32_gguf[hv_g * 4].to_bits(),
            (expected_hf as f32).to_bits()
        );
    }

    // 3. Fail closed on non-divisible head ratios and mismatched buffer lengths.
    assert!(matches!(
        oxil_mongrelkv::permute_qwen4_gdn_conv_v_head_mod_hk(&conv_hf, dconv_minus_1, 4, 6, dk, dv),
        Err(OxilMongrelKvError::Validation(_))
    ));
    assert!(matches!(
        oxil_mongrelkv::permute_qwen4_gdn_conv_v_head_mod_hk(
            &conv_hf[..conv_hf.len() - 1],
            dconv_minus_1,
            hk,
            hv,
            dk,
            dv
        ),
        Err(OxilMongrelKvError::Validation(_))
    ));
    assert!(matches!(
        oxil_mongrelkv::permute_qwen4_gdn_recurrent_v_head_mod_hk(&rec_hf, 0, hv, dv, dk),
        Err(OxilMongrelKvError::Validation(_))
    ));
    assert!(matches!(
        oxil_mongrelkv::permute_qwen4_gdn_recurrent_v_head_mod_hk(
            &rec_hf[..rec_hf.len() - 1],
            hk,
            hv,
            dv,
            dk
        ),
        Err(OxilMongrelKvError::Validation(_))
    ));
    Ok(())
}

#[test]
fn base_fingerprint_auto_loads_sibling_for_direct_gguf_file_path()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = TempDirGuard::new("gguf_fp")?;
    let gguf_path = tmp.path().join("Qwen4-35B-A3B-Q4_K_M.gguf");
    fs::write(&gguf_path, b"GGUF")?;
    let expected_vo = "a".repeat(64);
    let fp_json = format!(
        r#"{{"schema":"mindfall.base_vo_fingerprint.v2","vo_basis_sha256":"{expected_vo}","is_oscar_rv_folded":true}}"#
    );
    fs::write(tmp.path().join("mindfall_base_fingerprint.json"), fp_json)?;

    let mut cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    let loaded = cfg.load_model_dir_base_fingerprint(&gguf_path)?;
    assert!(loaded.is_some());
    assert_eq!(
        cfg.expected_base_fingerprint.as_deref(),
        Some(expected_vo.as_str())
    );
    assert_eq!(cfg.expected_is_oscar_rv_folded, Some(true));

    // Explicit conflicting fingerprint must still fail closed when loading via direct `.gguf` file.
    let mut conflict_cfg =
        MongrelKvServerConfig::from_allowed_dirs(vec![tmp.path().to_path_buf()])?;
    conflict_cfg.expected_base_fingerprint = Some("b".repeat(64));
    assert!(matches!(
        conflict_cfg.load_model_dir_base_fingerprint(&gguf_path),
        Err(OxilMongrelKvError::Security(_))
    ));
    Ok(())
}
