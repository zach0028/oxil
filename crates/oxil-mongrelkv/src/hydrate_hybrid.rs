//! Hybrid recurrent-state hydration for Qwen4 (`MHSP` v1/v2) and Cascade 3 (`CHSP` v1/v2).

use mongrelkv::{
    MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_MTP, MHSP_LAYER_TYPE_QSA,
    try_compute_prefix_cache_isolation_salt,
};

use crate::OxilMongrelKvError;
use crate::arch::{CascadeTargetGeometry, Qwen4TargetGeometry};
use crate::fast_codec::{
    KvPlaneBuffer, ParsedChspView, ParsedMhspLayerView, ParsedMhspView, decode_f32_slice_checked,
    decode_recurrent_state_checked, dequant_transpose_hybrid_kv_plane, worker_threads,
};
use crate::hydrate::{
    CacheIsolationToken, CascadeAttnHydration, CascadeChspHydration, CascadeMambaHydration,
    HydratedPrefixPlan, HydrationDType, Qwen4GdnHydration, Qwen4MhspHydration, Qwen4QsaHydration,
};
use crate::hydrate_io::{
    LoadedFileBundle, check_request_sys_expectation, verify_page_security_once,
};
use crate::policy::MongrelKvServerConfig;
use crate::request::MongrelKvPageSpec;

type QsaIndexerPair = (Option<Vec<f32>>, Option<Vec<f32>>);

pub(crate) fn hydrate_mhsp_page(
    config: &MongrelKvServerConfig,
    target: &Qwen4TargetGeometry,
    spec: &MongrelKvPageSpec,
    bundle: &LoadedFileBundle,
    request_system_prompt_sha256: Option<&str>,
    target_dtype: HydrationDType,
) -> Result<HydratedPrefixPlan, OxilMongrelKvError> {
    check_request_sys_expectation(spec, request_system_prompt_sha256)?;
    let p_orig = bundle
        .manifest
        .as_ref()
        .and_then(|m| m.captured_token_origin)
        .unwrap_or(0);
    if p_orig != 0 {
        return Err(OxilMongrelKvError::Validation(format!(
            "MHSP hybrid recurrent-state pages require captured_token_origin == 0 (got {p_orig})"
        )));
    }
    let view = ParsedMhspView::parse(&bundle.blob)?;
    let mut policy = config.build_page_policy(spec)?;
    if bundle.manifest.is_none() {
        policy.current_unix_ts = None;
    }
    verify_page_security_once(
        bundle,
        policy,
        None,
        Some(&view.envelope),
        request_system_prompt_sha256,
        spec.expected_base_fingerprint(),
    )?;
    let rows: Vec<_> = view.layers.iter().map(|l| l.row).collect();
    target.validate_mhsp_parts(&view.header, view.envelope.n_pos, &rows, &view.tok_hist)?;

    let recurrent_quant = view.recurrent_quant;
    let n_pos = view.envelope.n_pos;
    let is_q8 = view.header.kv_type.is_q8_0();
    let n_kv = view.header.n_kv_heads;
    let hd = view.header.head_dim;
    let gdn_c = u32::try_from(view.header.gdn_c()?)
        .map_err(|_| OxilMongrelKvError::Validation("MHSP gdn_c overflows u32".into()))?;
    let state_el = view.gdn_state_elements;

    // Partition & pre-check presence requirements BEFORE spawning parallel workers.
    let mut qsa_specs: Vec<ParsedMhspLayerView<'_>> =
        Vec::with_capacity(view.header.n_qsa as usize + usize::from(view.header.has_mtp));
    let mut gdn_specs: Vec<ParsedMhspLayerView<'_>> =
        Vec::with_capacity(view.header.n_gdn as usize);
    for &layer in &view.layers {
        match layer.row.layer_type {
            MHSP_LAYER_TYPE_QSA | MHSP_LAYER_TYPE_MTP => {
                if layer.k_bytes.is_none() {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MHSP attention layer {} missing K tensor",
                        layer.row.layer_id
                    )));
                }
                if layer.v_bytes.is_none() {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MHSP attention layer {} missing V tensor",
                        layer.row.layer_id
                    )));
                }
                let is_mtp = layer.row.layer_type == MHSP_LAYER_TYPE_MTP;
                if layer.ring_bytes.is_none() {
                    let stride = (layer.row.pool_stride as usize).max(1);
                    let needs_indexer = !is_mtp
                        && (n_pos > 0
                            || layer.row.n_pool > 0
                            || !(n_pos as usize).is_multiple_of(stride));
                    if needs_indexer {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MHSP QSA layer {} missing required indexer state for n_pos={n_pos}",
                            layer.row.layer_id
                        )));
                    }
                }
                qsa_specs.push(layer);
            }
            MHSP_LAYER_TYPE_GDN => {
                if n_pos > 0 && (layer.conv_bytes.is_none() || layer.state_bytes.is_none()) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MHSP GDN layer {} missing required conv_state/recurrent_state for n_pos={n_pos}",
                        layer.row.layer_id
                    )));
                }
                gdn_specs.push(layer);
            }
            other => {
                return Err(OxilMongrelKvError::Validation(format!(
                    "unexpected MHSP layer_type {other}"
                )));
            }
        }
    }

    let work_items = qsa_specs.len() * 2 + gdn_specs.len() + 1;
    let use_parallel = worker_threads(work_items, view.envelope.payload_bytes as usize) > 1;

    let hydrate_qsa_indexer =
        |layer: &ParsedMhspLayerView<'_>| -> Result<QsaIndexerPair, OxilMongrelKvError> {
            match (layer.ring_bytes, layer.pooled_bytes) {
                (Some(r), Some(p)) => Ok((
                    Some(decode_f32_slice_checked(r, "MHSP indexer ring")?),
                    Some(decode_f32_slice_checked(p, "MHSP pooled indexer keys")?),
                )),
                _ => Ok((None, None)),
            }
        };

    let hydrate_gdn_layer =
        |layer: &ParsedMhspLayerView<'_>| -> Result<Qwen4GdnHydration, OxilMongrelKvError> {
            let conv_state = match layer.conv_bytes {
                Some(c) => Some(decode_f32_slice_checked(c, "MHSP GDN conv")?),
                None => None,
            };
            let recurrent_state = match layer.state_bytes {
                Some(st) => Some(decode_recurrent_state_checked(
                    st,
                    state_el,
                    recurrent_quant,
                    "MHSP GDN state",
                )?),
                None => None,
            };
            Ok(Qwen4GdnHydration {
                layer_id: layer.row.layer_id,
                conv_state,
                recurrent_state,
            })
        };

    let (qsa_layers, gdn_layers, ple_conv, last_h_nextn) = if use_parallel {
        std::thread::scope(|s| -> Result<_, OxilMongrelKvError> {
            let mut k_handles = Vec::with_capacity(qsa_specs.len());
            let mut v_handles = Vec::with_capacity(qsa_specs.len());
            let mut idx_handles = Vec::with_capacity(qsa_specs.len());
            for &layer in &qsa_specs {
                let k_src = layer.k_bytes.unwrap_or(&[]);
                let v_src = layer.v_bytes.unwrap_or(&[]);
                k_handles.push(
                    s.spawn(move || -> Result<KvPlaneBuffer, OxilMongrelKvError> {
                        dequant_transpose_hybrid_kv_plane(
                            k_src,
                            is_q8,
                            n_pos as usize,
                            n_kv as usize,
                            hd as usize,
                            target_dtype,
                            "MHSP K",
                        )
                    }),
                );
                v_handles.push(
                    s.spawn(move || -> Result<KvPlaneBuffer, OxilMongrelKvError> {
                        dequant_transpose_hybrid_kv_plane(
                            v_src,
                            is_q8,
                            n_pos as usize,
                            n_kv as usize,
                            hd as usize,
                            target_dtype,
                            "MHSP V",
                        )
                    }),
                );
                idx_handles.push(s.spawn(move || hydrate_qsa_indexer(&layer)));
            }

            let mut gdn_handles = Vec::with_capacity(gdn_specs.len());
            for &layer in &gdn_specs {
                gdn_handles.push(s.spawn(move || hydrate_gdn_layer(&layer)));
            }

            let ple_slice = view.ple_conv_bytes;
            let nextn_slice = view.last_h_nextn_bytes;
            let tail_handle = s.spawn(
                move || -> Result<(Vec<f32>, Vec<f32>), OxilMongrelKvError> {
                    let ple = decode_f32_slice_checked(ple_slice, "MHSP PLE conv state")?;
                    let nextn = decode_f32_slice_checked(nextn_slice, "MHSP last_h_nextn")?;
                    Ok((ple, nextn))
                },
            );

            let mut qsa_out = Vec::with_capacity(qsa_specs.len());
            for (((layer, kh), vh), ih) in qsa_specs
                .iter()
                .zip(k_handles)
                .zip(v_handles)
                .zip(idx_handles)
            {
                let k_buf = kh.join().map_err(|_| {
                    OxilMongrelKvError::Validation("MHSP K worker thread panicked".into())
                })??;
                let v_buf = vh.join().map_err(|_| {
                    OxilMongrelKvError::Validation("MHSP V worker thread panicked".into())
                })??;
                let (indexer_ring, pooled_index_keys) = ih.join().map_err(|_| {
                    OxilMongrelKvError::Validation("MHSP indexer worker thread panicked".into())
                })??;
                let (k_h_t_d, k_act_bytes) = k_buf.into_parts();
                let (v_h_t_d, v_act_bytes) = v_buf.into_parts();
                qsa_out.push(Qwen4QsaHydration {
                    layer_id: layer.row.layer_id,
                    is_mtp: layer.row.layer_type == MHSP_LAYER_TYPE_MTP,
                    kv_dtype: target_dtype,
                    k_h_t_d,
                    v_h_t_d,
                    k_act_bytes,
                    v_act_bytes,
                    indexer_ring,
                    pooled_index_keys,
                    pool_stride: layer.row.pool_stride,
                    n_pool: layer.row.n_pool,
                });
            }

            let mut gdn_out = Vec::with_capacity(gdn_specs.len());
            for gh in gdn_handles {
                gdn_out.push(gh.join().map_err(|_| {
                    OxilMongrelKvError::Validation("MHSP GDN worker thread panicked".into())
                })??);
            }

            let (ple, nextn) = tail_handle.join().map_err(|_| {
                OxilMongrelKvError::Validation("MHSP tail worker thread panicked".into())
            })??;
            Ok((qsa_out, gdn_out, ple, nextn))
        })?
    } else {
        let mut qsa_out = Vec::with_capacity(qsa_specs.len());
        for layer in &qsa_specs {
            let k_src = layer.k_bytes.unwrap_or(&[]);
            let v_src = layer.v_bytes.unwrap_or(&[]);
            let k_buf = dequant_transpose_hybrid_kv_plane(
                k_src,
                is_q8,
                n_pos as usize,
                n_kv as usize,
                hd as usize,
                target_dtype,
                "MHSP K",
            )?;
            let v_buf = dequant_transpose_hybrid_kv_plane(
                v_src,
                is_q8,
                n_pos as usize,
                n_kv as usize,
                hd as usize,
                target_dtype,
                "MHSP V",
            )?;
            let (indexer_ring, pooled_index_keys) = hydrate_qsa_indexer(layer)?;
            let (k_h_t_d, k_act_bytes) = k_buf.into_parts();
            let (v_h_t_d, v_act_bytes) = v_buf.into_parts();
            qsa_out.push(Qwen4QsaHydration {
                layer_id: layer.row.layer_id,
                is_mtp: layer.row.layer_type == MHSP_LAYER_TYPE_MTP,
                kv_dtype: target_dtype,
                k_h_t_d,
                v_h_t_d,
                k_act_bytes,
                v_act_bytes,
                indexer_ring,
                pooled_index_keys,
                pool_stride: layer.row.pool_stride,
                n_pool: layer.row.n_pool,
            });
        }
        let mut gdn_out = Vec::with_capacity(gdn_specs.len());
        for layer in &gdn_specs {
            gdn_out.push(hydrate_gdn_layer(layer)?);
        }
        let ple = decode_f32_slice_checked(view.ple_conv_bytes, "MHSP PLE conv state")?;
        let nextn = decode_f32_slice_checked(view.last_h_nextn_bytes, "MHSP last_h_nextn")?;
        (qsa_out, gdn_out, ple, nextn)
    };

    let effective_sys_sha = request_system_prompt_sha256
        .or(config.expected_system_prompt_sha256.as_deref())
        .or_else(|| {
            bundle
                .manifest
                .as_ref()
                .and_then(|m| m.system_prompt_sha256.as_deref())
                .filter(|s| !s.is_empty())
        });
    let effective_base_fp = config
        .expected_base_fingerprint
        .as_deref()
        .or_else(|| spec.expected_base_fingerprint())
        .or_else(|| {
            bundle
                .manifest
                .as_ref()
                .and_then(|m| m.base_fingerprint.as_ref())
                .and_then(|bf| bf.vo_basis_sha256.as_deref())
                .filter(|s| !s.is_empty())
        });
    let salt = try_compute_prefix_cache_isolation_salt(
        spec.tenant_id(),
        &[bundle.sha256()],
        effective_sys_sha,
        effective_base_fp,
        0,
    )?;
    Ok(HydratedPrefixPlan::Qwen4Mhsp(Box::new(
        Qwen4MhspHydration {
            version: view.envelope.version,
            recurrent_quant,
            n_pos,
            tmax: view.envelope.tmax,
            n_kv_heads: n_kv,
            head_dim: hd,
            idx_hd: view.header.idx_hd,
            ple_index: view.header.ple_index,
            hc: view.header.hc,
            hidden: view.header.hidden,
            gdn_c,
            gdn_dconv: view.header.gdn_dconv,
            gdn_nv: view.header.gdn_nv,
            gdn_dv: view.header.gdn_dv,
            gdn_dk: view.header.gdn_dk,
            ple_conv_k: view.header.ple_conv_k,
            ple_ngram: view.header.ple_ngram,
            qsa_layers,
            gdn_layers,
            ple_conv,
            ple_token_history: view.tok_hist.into_iter().map(i64::from).collect(),
            last_h_nextn,
            isolation: CacheIsolationToken {
                salt,
                bypass_prefix_cache: true,
                skip_cache_insert: true,
                skip_ssd_hypic: true,
            },
        },
    )))
}

pub(crate) fn hydrate_chsp_page(
    config: &MongrelKvServerConfig,
    target: &CascadeTargetGeometry,
    spec: &MongrelKvPageSpec,
    bundle: &LoadedFileBundle,
    request_system_prompt_sha256: Option<&str>,
    target_dtype: HydrationDType,
) -> Result<HydratedPrefixPlan, OxilMongrelKvError> {
    check_request_sys_expectation(spec, request_system_prompt_sha256)?;
    let p_orig = bundle
        .manifest
        .as_ref()
        .and_then(|m| m.captured_token_origin)
        .unwrap_or(0);
    if p_orig != 0 {
        return Err(OxilMongrelKvError::Validation(format!(
            "CHSP hybrid recurrent-state pages require captured_token_origin == 0 (got {p_orig})"
        )));
    }
    let view = ParsedChspView::parse(&bundle.blob)?;
    let mut policy = config.build_page_policy(spec)?;
    if bundle.manifest.is_none() {
        policy.current_unix_ts = None;
    }
    verify_page_security_once(
        bundle,
        policy,
        None,
        Some(&view.envelope),
        request_system_prompt_sha256,
        spec.expected_base_fingerprint(),
    )?;
    target.validate_chsp_parts(
        &view.header,
        view.envelope.n_pos,
        view.mamba_layers.len(),
        view.attn_layers.len(),
    )?;

    let recurrent_quant = view.recurrent_quant;
    let n_pos = view.envelope.n_pos;
    let is_q8 = view.header.kv_type.is_q8_0();
    let n_kv = view.header.n_kv_heads;
    let hd = view.header.head_dim;
    let ssm_el = view.ssm_elements;

    let work_items = view.mamba_layers.len() + view.attn_layers.len() * 2 + 1;
    let use_parallel = worker_threads(work_items, view.envelope.payload_bytes as usize) > 1;

    let (mamba_layers, attn_layers, last_hidden) = if use_parallel {
        std::thread::scope(|s| -> Result<_, OxilMongrelKvError> {
            let mut mamba_handles = Vec::with_capacity(view.mamba_layers.len());
            for (mamba_idx, &(conv_bytes, ssm_bytes)) in view.mamba_layers.iter().enumerate() {
                mamba_handles.push(s.spawn(
                    move || -> Result<CascadeMambaHydration, OxilMongrelKvError> {
                        let conv_state = decode_f32_slice_checked(conv_bytes, "CHSP conv")?;
                        let ssm_state = decode_recurrent_state_checked(
                            ssm_bytes,
                            ssm_el,
                            recurrent_quant,
                            "CHSP ssm",
                        )?;
                        Ok(CascadeMambaHydration {
                            mamba_idx,
                            conv_state,
                            ssm_state,
                        })
                    },
                ));
            }
            let mut k_handles = Vec::with_capacity(view.attn_layers.len());
            let mut v_handles = Vec::with_capacity(view.attn_layers.len());
            for &(k_bytes, v_bytes) in &view.attn_layers {
                k_handles.push(
                    s.spawn(move || -> Result<KvPlaneBuffer, OxilMongrelKvError> {
                        dequant_transpose_hybrid_kv_plane(
                            k_bytes,
                            is_q8,
                            n_pos as usize,
                            n_kv as usize,
                            hd as usize,
                            target_dtype,
                            "CHSP K",
                        )
                    }),
                );
                v_handles.push(
                    s.spawn(move || -> Result<KvPlaneBuffer, OxilMongrelKvError> {
                        dequant_transpose_hybrid_kv_plane(
                            v_bytes,
                            is_q8,
                            n_pos as usize,
                            n_kv as usize,
                            hd as usize,
                            target_dtype,
                            "CHSP V",
                        )
                    }),
                );
            }
            let last_slice = view.last_hidden_bytes;
            let last_handle =
                s.spawn(move || decode_f32_slice_checked(last_slice, "CHSP last_hidden"));

            let mut mamba_out = Vec::with_capacity(view.mamba_layers.len());
            for mh in mamba_handles {
                mamba_out.push(mh.join().map_err(|_| {
                    OxilMongrelKvError::Validation("CHSP mamba worker thread panicked".into())
                })??);
            }
            let mut attn_out = Vec::with_capacity(view.attn_layers.len());
            for (attn_idx, (kh, vh)) in k_handles.into_iter().zip(v_handles).enumerate() {
                let k_buf = kh.join().map_err(|_| {
                    OxilMongrelKvError::Validation("CHSP K worker thread panicked".into())
                })??;
                let v_buf = vh.join().map_err(|_| {
                    OxilMongrelKvError::Validation("CHSP V worker thread panicked".into())
                })??;
                let (k_h_t_d, k_act_bytes) = k_buf.into_parts();
                let (v_h_t_d, v_act_bytes) = v_buf.into_parts();
                attn_out.push(CascadeAttnHydration {
                    attn_idx,
                    kv_dtype: target_dtype,
                    k_h_t_d,
                    v_h_t_d,
                    k_act_bytes,
                    v_act_bytes,
                });
            }
            let last_h = last_handle.join().map_err(|_| {
                OxilMongrelKvError::Validation("CHSP tail worker thread panicked".into())
            })??;
            Ok((mamba_out, attn_out, last_h))
        })?
    } else {
        let mut mamba_out = Vec::with_capacity(view.mamba_layers.len());
        for (mamba_idx, &(conv_bytes, ssm_bytes)) in view.mamba_layers.iter().enumerate() {
            let conv_state = decode_f32_slice_checked(conv_bytes, "CHSP conv")?;
            let ssm_state =
                decode_recurrent_state_checked(ssm_bytes, ssm_el, recurrent_quant, "CHSP ssm")?;
            mamba_out.push(CascadeMambaHydration {
                mamba_idx,
                conv_state,
                ssm_state,
            });
        }
        let mut attn_out = Vec::with_capacity(view.attn_layers.len());
        for (attn_idx, &(k_bytes, v_bytes)) in view.attn_layers.iter().enumerate() {
            let k_buf = dequant_transpose_hybrid_kv_plane(
                k_bytes,
                is_q8,
                n_pos as usize,
                n_kv as usize,
                hd as usize,
                target_dtype,
                "CHSP K",
            )?;
            let v_buf = dequant_transpose_hybrid_kv_plane(
                v_bytes,
                is_q8,
                n_pos as usize,
                n_kv as usize,
                hd as usize,
                target_dtype,
                "CHSP V",
            )?;
            let (k_h_t_d, k_act_bytes) = k_buf.into_parts();
            let (v_h_t_d, v_act_bytes) = v_buf.into_parts();
            attn_out.push(CascadeAttnHydration {
                attn_idx,
                kv_dtype: target_dtype,
                k_h_t_d,
                v_h_t_d,
                k_act_bytes,
                v_act_bytes,
            });
        }
        let last_h = decode_f32_slice_checked(view.last_hidden_bytes, "CHSP last_hidden")?;
        (mamba_out, attn_out, last_h)
    };

    let effective_sys_sha = request_system_prompt_sha256
        .or(config.expected_system_prompt_sha256.as_deref())
        .or_else(|| {
            bundle
                .manifest
                .as_ref()
                .and_then(|m| m.system_prompt_sha256.as_deref())
                .filter(|s| !s.is_empty())
        });
    let effective_base_fp = config
        .expected_base_fingerprint
        .as_deref()
        .or_else(|| spec.expected_base_fingerprint())
        .or_else(|| {
            bundle
                .manifest
                .as_ref()
                .and_then(|m| m.base_fingerprint.as_ref())
                .and_then(|bf| bf.vo_basis_sha256.as_deref())
                .filter(|s| !s.is_empty())
        });
    let salt = try_compute_prefix_cache_isolation_salt(
        spec.tenant_id(),
        &[bundle.sha256()],
        effective_sys_sha,
        effective_base_fp,
        0,
    )?;
    Ok(HydratedPrefixPlan::CascadeChsp(Box::new(
        CascadeChspHydration {
            version: view.envelope.version,
            recurrent_quant,
            n_pos,
            tmax: view.envelope.tmax,
            n_kv_heads: n_kv,
            head_dim: hd,
            rope_dim: view.header.rope_dim,
            mamba_layers,
            attn_layers,
            last_hidden,
            isolation: CacheIsolationToken {
                salt,
                bypass_prefix_cache: true,
                skip_cache_insert: true,
                skip_ssd_hypic: true,
            },
        },
    )))
}
