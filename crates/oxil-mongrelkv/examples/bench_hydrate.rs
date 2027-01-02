//! Microbenchmark measuring host-side MongrelKV page cache lookup, verification, and hydration.
#![allow(clippy::cast_precision_loss, clippy::similar_names)]

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use mongrelkv::{
    CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage,
    HybridEnvelope, HybridFamily, HybridRecurrentQuant, KvQuantKind, MHSP_INDEXER_RING_ENTRIES,
    MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV, MkkvLayer, MkkvPage, MongrelKvScope, Qwen4GdnState,
    Qwen4Header, Qwen4IndexerState, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage,
    encode_mkkv_v1_with_options, encode_mkkv_v2_with_options, quantize_f32_to_f16_bytes,
    quantize_f32_to_q8_0_bytes, quantize_mkkv_tensor, sha256_bytes, sha256_hex,
};
use oxil_mongrelkv::{
    CascadeTargetGeometry, HydratedPrefixPlan, HydrationDType, MongrelKvPageObject,
    MongrelKvPageSpec, MongrelKvServerConfig, OxilTargetArchitecture, Qwen4TargetGeometry,
    UniversalTargetGeometry, load_and_hydrate_pages_with_dtype,
};

fn make_mkkv_v2_page(n_tokens: u32) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let n_kv: u16 = 2;
    let hd: u16 = 512;
    let n_el = (n_tokens as usize) * usize::from(n_kv) * usize::from(hd);
    let k_vals: Vec<f32> = (0..n_el)
        .map(|i| (((i * 37) % 1000) as f32 - 500.0) * 0.004)
        .collect();
    let v_vals: Vec<f32> = (0..n_el)
        .map(|i| (((i * 53) % 1000) as f32 - 500.0) * 0.004)
        .collect();
    let (k_q4, ks_q4) = quantize_mkkv_tensor(&k_vals, KvQuantKind::Int4Group32)?;
    let (v_q4, vs_q4) = quantize_mkkv_tensor(&v_vals, KvQuantKind::Int4Group32)?;
    let (k_q8, ks_q8) = quantize_mkkv_tensor(&k_vals, KvQuantKind::Int8Group32)?;
    let (v_q8, vs_q8) = quantize_mkkv_tensor(&v_vals, KvQuantKind::Int8Group32)?;
    let layers = [5u16, 11, 17, 23]
        .into_iter()
        .map(|lid| {
            let is_q8 = lid == 23;
            MkkvLayer {
                layer_id: lid,
                head_dim: hd,
                is_global: true,
                quant: Some(if is_q8 {
                    KvQuantKind::Int8Group32
                } else {
                    KvQuantKind::Int4Group32
                }),
                k_data: if is_q8 { k_q8.clone() } else { k_q4.clone() },
                v_data: if is_q8 { v_q8.clone() } else { v_q4.clone() },
                k_scales_f16: if is_q8 { ks_q8.clone() } else { ks_q4.clone() },
                v_scales_f16: if is_q8 { vs_q8.clone() } else { vs_q4.clone() },
            }
        })
        .collect();
    let page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens,
        n_kv_heads: n_kv,
        is_mixed_v2: true,
        layers,
    };
    Ok(encode_mkkv_v2_with_options(&page, true)?)
}

fn make_mkkv_bf16_page(n_tokens: u32) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let n_kv: u16 = 2;
    let hd: u16 = 512;
    let n_el = (n_tokens as usize) * usize::from(n_kv) * usize::from(hd);
    let k_vals: Vec<f32> = (0..n_el)
        .map(|i| (((i * 29) % 1000) as f32 - 500.0) * 0.004)
        .collect();
    let v_vals: Vec<f32> = (0..n_el)
        .map(|i| (((i * 41) % 1000) as f32 - 500.0) * 0.004)
        .collect();
    let (k_b, ks_b) = quantize_mkkv_tensor(&k_vals, KvQuantKind::Bf16)?;
    let (v_b, vs_b) = quantize_mkkv_tensor(&v_vals, KvQuantKind::Bf16)?;
    let layers = [5u16, 11, 17, 23]
        .into_iter()
        .map(|lid| MkkvLayer {
            layer_id: lid,
            head_dim: hd,
            is_global: true,
            quant: None,
            k_data: k_b.clone(),
            v_data: v_b.clone(),
            k_scales_f16: ks_b.clone(),
            v_scales_f16: vs_b.clone(),
        })
        .collect();
    let page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens,
        n_kv_heads: n_kv,
        is_mixed_v2: false,
        layers,
    };
    Ok(encode_mkkv_v1_with_options(&page, true)?)
}

fn make_mhsp_v2_page(
    n_pos: u32,
    kv_type: Qwen4KvType,
) -> Result<(Vec<u8>, Qwen4TargetGeometry), Box<dyn std::error::Error>> {
    let n_layers = 16u32;
    let n_qsa = 4u32;
    let n_gdn = 12u32;
    let n_kv = 2u32;
    let hd = 256u32;
    let idx_hd = 64u32;
    let idx_kpool = 16u32;
    let gdn_nv = 16u32;
    let gdn_dv = 64u32;
    let gdn_dk = 64u32;
    let gdn_nk = 8u32;
    let gdn_dconv = 4u32;
    let hidden = 256u32;
    let hc = 2u32;
    let ple_conv_k = 3u32;
    let ple_ngram = 4u32;
    let vocab = 32_768u32;

    let tok_hist: Vec<i32> = (0..n_pos).map(|i| (i % 1000).cast_signed() + 1).collect();
    let mut tok_le = Vec::with_capacity((n_pos as usize) * 4);
    for &t in &tok_hist {
        tok_le.extend_from_slice(&t.to_le_bytes());
    }
    let prefix_sha = sha256_bytes(&tok_le);

    let header = Qwen4Header {
        hidden,
        n_layers,
        n_qsa,
        n_gdn,
        n_kv_heads: n_kv,
        head_dim: hd,
        idx_hd,
        idx_kpool,
        ple_index: 0,
        hc,
        gdn_nk,
        gdn_nv,
        gdn_dk,
        gdn_dv,
        gdn_dconv,
        ple_conv_k,
        ple_ngram,
        vocab,
        kv_type,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let kv_el = (n_pos as usize) * (n_kv as usize) * (hd as usize);
    let k_f32: Vec<f32> = (0..kv_el)
        .map(|i| (((i * 19) % 500) as f32 - 250.0) * 0.005)
        .collect();
    let v_f32: Vec<f32> = (0..kv_el)
        .map(|i| (((i * 23) % 500) as f32 - 250.0) * 0.005)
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
    let conv_el = header.gdn_conv_elements()?;
    let state_el = header.gdn_state_elements()?;
    let conv_vec = vec![0.125_f32; conv_el];
    let state_vec: Vec<f32> = (0..state_el)
        .map(|i| (((i * 31) % 250) as f32 - 125.0) * 0.003)
        .collect();
    let ring_vec = vec![0.25_f32; MHSP_INDEXER_RING_ENTRIES * (idx_hd as usize)];
    let n_pool = n_pos / idx_kpool;
    let pooled_vec = vec![0.5_f32; (n_pool as usize) * (idx_hd as usize)];

    let mut layers = Vec::with_capacity(n_layers as usize);
    for lid in 0..n_layers {
        if lid % 4 == 3 {
            layers.push(Qwen4LayerState {
                row: Qwen4LayerRow {
                    layer_id: u16::try_from(lid)?,
                    layer_type: MHSP_LAYER_TYPE_QSA,
                    presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    pool_stride: idx_kpool,
                    n_pool,
                    reserved: 0,
                },
                k_bytes: Some(k_wire.clone()),
                v_bytes: Some(v_wire.clone()),
                indexer: Some(Qwen4IndexerState {
                    ring: ring_vec.clone(),
                    pooled_keys: pooled_vec.clone(),
                }),
                gdn: None,
            });
        } else {
            layers.push(Qwen4LayerState {
                row: Qwen4LayerRow {
                    layer_id: u16::try_from(lid)?,
                    layer_type: MHSP_LAYER_TYPE_GDN,
                    presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride: idx_kpool,
                    n_pool,
                    reserved: 0,
                },
                k_bytes: None,
                v_bytes: None,
                indexer: None,
                gdn: Some(Qwen4GdnState {
                    conv_state: Some(conv_vec.clone()),
                    state: Some(state_vec.clone()),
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
            prefix_sha,
            HybridRecurrentQuant::Int8Group32,
        ),
        header: header.clone(),
        layers,
        ple_conv: vec![0.1_f32; header.ple_conv_elements()?],
        tok_hist,
        last_h_nextn: vec![0.2_f32; header.nextn_elements()?],
    };
    let geom = Qwen4TargetGeometry::from_mhsp_page(&page);
    let encoded = page.encode_with_quant(HybridRecurrentQuant::Int8Group32)?;
    Ok((encoded, geom))
}

fn make_chsp_v2_page(
    n_pos: u32,
    kv_type: CascadeKvType,
) -> Result<(Vec<u8>, CascadeTargetGeometry), Box<dyn std::error::Error>> {
    let n_mamba = 8u32;
    let n_attn = 4u32;
    let n_kv = 2u32;
    let hd = 256u32;
    let header = CascadeHeader {
        hidden: 256,
        n_mamba,
        n_attn,
        n_heads: 4,
        n_kv_heads: n_kv,
        head_dim: hd,
        rope_dim: 0,
        ssm_conv_kernel: 4,
        ssm_inner_size: 512,
        ssm_n_groups: 4,
        ssm_state_size: 64,
        ssm_n_heads: 8,
        ssm_head_dim: 64,
        kv_type,
        last_hidden_valid: 1,
        position_contract: b"nope_v1".to_vec(),
        layer_pattern: b"MMAMMAMMAMMA".to_vec(),
    };
    let kv_el = (n_pos as usize) * (n_kv as usize) * (hd as usize);
    let k_f32: Vec<f32> = (0..kv_el)
        .map(|i| (((i * 17) % 500) as f32 - 250.0) * 0.005)
        .collect();
    let v_f32: Vec<f32> = (0..kv_el)
        .map(|i| (((i * 29) % 500) as f32 - 250.0) * 0.005)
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
    let conv_vec = vec![0.125_f32; header.conv_elements()?];
    let ssm_vec: Vec<f32> = (0..header.ssm_elements()?)
        .map(|i| (((i * 13) % 250) as f32 - 125.0) * 0.004)
        .collect();
    let page = CascadeStatePage {
        envelope: HybridEnvelope::new_with_quant(
            HybridFamily::Cascade,
            n_pos,
            n_pos * 2,
            [3u8; 32],
            [4u8; 32],
            [0u8; 32],
            [5u8; 32],
            HybridRecurrentQuant::Int8Group32,
        ),
        header: header.clone(),
        mamba_layers: (0..n_mamba)
            .map(|_| CascadeMambaLayer {
                conv_state: conv_vec.clone(),
                ssm_state: ssm_vec.clone(),
            })
            .collect(),
        attn_layers: (0..n_attn)
            .map(|_| CascadeAttnLayer {
                k_bytes: k_wire.clone(),
                v_bytes: v_wire.clone(),
            })
            .collect(),
        last_hidden: vec![0.25_f32; header.hidden as usize],
    };
    let geom = CascadeTargetGeometry::from_chsp_page(&page);
    let encoded = page.encode_with_quant(HybridRecurrentQuant::Int8Group32)?;
    Ok((encoded, geom))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tmp_dir = PathBuf::from(format!("/tmp/oxil_mk_bench_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir)?;

    let mkkv_v2 = make_mkkv_v2_page(4096)?;
    let mkkv_bf16 = make_mkkv_bf16_page(4096)?;
    let (mhsp_f16, q4_geom_f16) = make_mhsp_v2_page(4096, Qwen4KvType::F16)?;
    let (mhsp_q8, q4_geom_q8) = make_mhsp_v2_page(4096, Qwen4KvType::Q8_0)?;
    let (chsp_f16, c3_geom_f16) = make_chsp_v2_page(4096, CascadeKvType::F16)?;

    fs::write(tmp_dir.join("mkkv_v2.mkkv"), &mkkv_v2)?;
    fs::write(tmp_dir.join("mkkv_bf16.mkkv"), &mkkv_bf16)?;
    fs::write(tmp_dir.join("mhsp_f16.mhsp"), &mhsp_f16)?;
    fs::write(tmp_dir.join("mhsp_q8.mhsp"), &mhsp_q8)?;
    fs::write(tmp_dir.join("chsp_f16.chsp"), &chsp_f16)?;

    let cfg = MongrelKvServerConfig::from_allowed_dirs(vec![tmp_dir.clone()])?;
    let bolt = OxilTargetArchitecture::Universal(UniversalTargetGeometry::bolt_e4b_default());
    let q4_f16 = OxilTargetArchitecture::Qwen4Moe(q4_geom_f16);
    let q4_q8 = OxilTargetArchitecture::Qwen4Moe(q4_geom_q8);
    let c3_f16 = OxilTargetArchitecture::Cascade3(c3_geom_f16);

    // 1. Page store get() benchmark on ~33 MiB BF16 page
    let summary = cfg.page_store().put_validated(
        "bench-tenant",
        Some("p_bf16"),
        mkkv_bf16.clone(),
        Some(&bolt),
        true,
    )?;
    let iters_get = 200u32;
    let t0 = Instant::now();
    for _ in 0..iters_get {
        let (blob, sha) = cfg.page_store().get("bench-tenant", &summary.page_handle)?;
        black_box((blob.len(), sha.len()));
    }
    let get_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters_get);
    println!(
        "page_store.get ({:.2} MiB): {:.3} ms/call",
        mkkv_bf16.len() as f64 / (1024.0 * 1024.0),
        get_ms
    );

    // 2. MHSP v2 (F16 KV) disk load + sha256 verify + direct F16/BF16 hydration
    let mhsp_f16_sha = sha256_hex(&mhsp_f16);
    let spec_mhsp_f16 = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "mhsp_f16.mhsp".to_owned(),
        expected_sha256: Some(mhsp_f16_sha),
        ..MongrelKvPageObject::default()
    });
    for (label, dtype) in [
        ("MHSP-v2-F16 -> F16", HydrationDType::F16),
        ("MHSP-v2-F16 -> BF16", HydrationDType::Bf16),
    ] {
        let runs = 5u32;
        let t0 = Instant::now();
        for _ in 0..runs {
            let plan = load_and_hydrate_pages_with_dtype(
                &cfg,
                &q4_f16,
                std::slice::from_ref(&spec_mhsp_f16),
                None,
                dtype,
            )?;
            if let HydratedPrefixPlan::Qwen4Mhsp(mhsp) = plan {
                let mut total_b = 0usize;
                for q in &mhsp.qsa_layers {
                    total_b += q.k_act_bytes.as_deref().map_or(0, <[u8]>::len);
                    total_b += q.v_act_bytes.as_deref().map_or(0, <[u8]>::len);
                }
                black_box(total_b);
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(runs);
        println!(
            "{label} ({:.2} MiB): {:.2} ms/call",
            mhsp_f16.len() as f64 / (1024.0 * 1024.0),
            ms
        );
    }

    // 3. MHSP v2 (Q8_0 KV) -> BF16
    let mhsp_q8_sha = sha256_hex(&mhsp_q8);
    let spec_mhsp_q8 = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "mhsp_q8.mhsp".to_owned(),
        expected_sha256: Some(mhsp_q8_sha),
        ..MongrelKvPageObject::default()
    });
    let runs = 5u32;
    let t0 = Instant::now();
    for _ in 0..runs {
        let plan = load_and_hydrate_pages_with_dtype(
            &cfg,
            &q4_q8,
            std::slice::from_ref(&spec_mhsp_q8),
            None,
            HydrationDType::Bf16,
        )?;
        if let HydratedPrefixPlan::Qwen4Mhsp(mhsp) = plan {
            let mut total_b = 0usize;
            for q in &mhsp.qsa_layers {
                total_b += q.k_act_bytes.as_deref().map_or(0, <[u8]>::len);
                total_b += q.v_act_bytes.as_deref().map_or(0, <[u8]>::len);
            }
            black_box(total_b);
        }
    }
    println!(
        "MHSP-v2-Q8_0 -> BF16 ({:.2} MiB): {:.2} ms/call",
        mhsp_q8.len() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64() * 1000.0 / f64::from(runs)
    );

    // 4. CHSP v2 (F16 KV) -> F16
    let spec_chsp = MongrelKvPageSpec::Object(MongrelKvPageObject {
        path: "chsp_f16.chsp".to_owned(),
        expected_sha256: Some(sha256_hex(&chsp_f16)),
        ..MongrelKvPageObject::default()
    });
    let t0 = Instant::now();
    for _ in 0..runs {
        let plan = load_and_hydrate_pages_with_dtype(
            &cfg,
            &c3_f16,
            std::slice::from_ref(&spec_chsp),
            None,
            HydrationDType::F16,
        )?;
        if let HydratedPrefixPlan::CascadeChsp(chsp) = plan {
            let mut total_b = 0usize;
            for a in &chsp.attn_layers {
                total_b += a.k_act_bytes.as_deref().map_or(0, <[u8]>::len);
                total_b += a.v_act_bytes.as_deref().map_or(0, <[u8]>::len);
            }
            black_box(total_b);
        }
    }
    println!(
        "CHSP-v2-F16 -> F16 ({:.2} MiB): {:.2} ms/call",
        chsp_f16.len() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64() * 1000.0 / f64::from(runs)
    );

    // 5. MKKV v2 mixed (pos_offset=0 and pos_offset=512) -> BF16
    for (label, pos_off) in [
        ("MKKV-v2-mixed pos=0 -> BF16", 0u32),
        ("MKKV-v2-mixed pos=512 -> BF16", 512u32),
    ] {
        let spec_mk = MongrelKvPageSpec::Object(MongrelKvPageObject {
            path: "mkkv_v2.mkkv".to_owned(),
            pos_offset: Some(pos_off),
            expected_sha256: Some(sha256_hex(&mkkv_v2)),
            ..MongrelKvPageObject::default()
        });
        let t0 = Instant::now();
        for _ in 0..runs {
            let plan = load_and_hydrate_pages_with_dtype(
                &cfg,
                &bolt,
                std::slice::from_ref(&spec_mk),
                None,
                HydrationDType::Bf16,
            )?;
            if let HydratedPrefixPlan::SparseMkkv(sp) = plan {
                let mut total_b = 0usize;
                for l in &sp.layers {
                    total_b += l.k_act_bytes.as_deref().map_or(0, <[u8]>::len);
                    total_b += l.v_act_bytes.as_deref().map_or(0, <[u8]>::len);
                }
                black_box(total_b);
            }
        }
        println!(
            "{label} ({:.2} MiB): {:.2} ms/call",
            mkkv_v2.len() as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0 / f64::from(runs)
        );
    }

    // 6. MKKV v1 BF16 -> BF16 (cached handle)
    let spec_handle = MongrelKvPageSpec::Object(MongrelKvPageObject {
        page_handle: Some(summary.page_handle),
        tenant_id: Some("bench-tenant".to_owned()),
        expected_sha256: Some(summary.sha256),
        ..MongrelKvPageObject::default()
    });
    let t0 = Instant::now();
    for _ in 0..runs {
        let plan = load_and_hydrate_pages_with_dtype(
            &cfg,
            &bolt,
            std::slice::from_ref(&spec_handle),
            None,
            HydrationDType::Bf16,
        )?;
        if let HydratedPrefixPlan::SparseMkkv(sp) = plan {
            let mut total_b = 0usize;
            for l in &sp.layers {
                total_b += l.k_act_bytes.as_deref().map_or(0, <[u8]>::len);
                total_b += l.v_act_bytes.as_deref().map_or(0, <[u8]>::len);
            }
            black_box(total_b);
        }
    }
    println!(
        "MKKV-v1-BF16 cached-handle -> BF16 ({:.2} MiB): {:.2} ms/call",
        mkkv_bf16.len() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64() * 1000.0 / f64::from(runs)
    );

    let _ = fs::remove_dir_all(&tmp_dir);
    Ok(())
}
