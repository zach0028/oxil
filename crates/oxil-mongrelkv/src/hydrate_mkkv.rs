//! Sparse global-only and multi-scope `MKKV` v1/v2 hydration and FP64 RoPE rebasing.

use std::num::NonZeroUsize;

use mongrelkv::{MongrelKvScope, PartialRopeDeltaTable, try_compute_prefix_cache_isolation_salt};

use crate::OxilMongrelKvError;
use crate::arch::UniversalTargetGeometry;
use crate::fast_codec::{
    KvPlaneBuffer, ParsedMkkvLayerView, ParsedMkkvView, dequant_transpose_mkkv_plane_parallel,
    worker_threads,
};
use crate::hydrate::{
    CacheIsolationToken, HydratedPrefixPlan, HydrationDType, SparseMkkvHydration,
    SparseMkkvLayerHydration,
};
use crate::hydrate_io::{
    LoadedFileBundle, check_request_sys_expectation, verify_page_security_once,
};
use crate::policy::MongrelKvServerConfig;
use crate::request::MongrelKvPageSpec;

struct ComposedPage<'a> {
    view: ParsedMkkvView<'a>,
    t_offset: usize,
    rope_table_global: Option<PartialRopeDeltaTable>,
}

struct MkkvLayerPlan<'a> {
    layer_id: u16,
    head_dim: u16,
    is_global: bool,
    total_elems: usize,
    segments: Vec<(
        ParsedMkkvLayerView<'a>,
        usize,
        usize,
        Option<&'a PartialRopeDeltaTable>,
    )>,
}

pub(crate) fn hydrate_mkkv_pages(
    config: &MongrelKvServerConfig,
    target: &UniversalTargetGeometry,
    specs: &[MongrelKvPageSpec],
    bundles: &[LoadedFileBundle],
    request_system_prompt_sha256: Option<&str>,
    target_dtype: HydrationDType,
) -> Result<HydratedPrefixPlan, OxilMongrelKvError> {
    let mut parsed_pages: Vec<ComposedPage<'_>> = Vec::with_capacity(specs.len());
    let mut start_pos: Option<u32> = None;
    let mut cursor: u32 = 0;
    let mut total_tokens: u32 = 0;
    let mut expected_scope: Option<MongrelKvScope> = None;
    let mut expected_scope_id: Option<u8> = None;
    let mut expected_nkv: Option<u16> = None;
    let mut expected_layer_ids: Option<Vec<u16>> = None;
    let mut unpopulated_swa_layers: Vec<u16> = Vec::new();
    let expected_tenant = specs[0].tenant_id();

    for (idx, (spec, bundle)) in specs.iter().zip(bundles.iter()).enumerate() {
        if spec.tenant_id() != expected_tenant {
            return Err(OxilMongrelKvError::Security(format!(
                "composed MKKV page[{idx}] tenant_id disagrees with page[0]; cross-tenant page composition is forbidden"
            )));
        }
        check_request_sys_expectation(spec, request_system_prompt_sha256)?;
        let view = ParsedMkkvView::parse(&bundle.blob, config.strict_bolt_geometry)?;
        let mut policy = config.build_page_policy(spec)?;
        if bundle.manifest.is_none() {
            policy.current_unix_ts = None;
        }
        let meta_page = view.metadata_page();
        verify_page_security_once(
            bundle,
            policy,
            meta_page.as_ref(),
            None,
            request_system_prompt_sha256,
            spec.expected_base_fingerprint(),
        )?;
        view.verify_manifest_for_generic_global(bundle.manifest.as_ref())?;

        let pos_off = match (idx, spec.pos_offset()) {
            (0, Some(explicit)) => explicit,
            (0, None) => 0,
            (_, Some(explicit)) if explicit != cursor => {
                return Err(OxilMongrelKvError::Validation(format!(
                    "composed MKKV page[{idx}] pos_offset ({explicit}) must equal contiguous cursor ({cursor})"
                )));
            }
            (_, _) => cursor,
        };
        if idx == 0 {
            start_pos = Some(pos_off);
            cursor = pos_off;
        }
        if view.n_tokens == 0 {
            return Err(OxilMongrelKvError::Validation(
                "MKKV page has n_tokens == 0".into(),
            ));
        }
        if specs.len() > 1 && view.layers.iter().any(|l| !l.is_global) {
            return Err(OxilMongrelKvError::Validation(
                "multi-page MKKV stacking is forbidden when local SWA layers are present".into(),
            ));
        }
        let p_orig = bundle
            .manifest
            .as_ref()
            .and_then(|m| m.captured_token_origin)
            .unwrap_or(0);
        let delta_pos = i128::from(pos_off) - i128::from(p_orig);
        let meta_layers: Vec<(u16, u16, bool)> = view
            .layers
            .iter()
            .map(|l| (l.layer_id, l.head_dim, l.is_global))
            .collect();
        let swa_missing =
            target.validate_mkkv_meta(view.scope, view.n_kv_heads, &meta_layers, delta_pos)?;

        let mut sorted_ids: Vec<u16> = view.layers.iter().map(|l| l.layer_id).collect();
        sorted_ids.sort_unstable();
        if let Some(prev_scope_id) = expected_scope_id {
            if prev_scope_id != view.scope_id
                || expected_nkv != Some(view.n_kv_heads)
                || expected_layer_ids.as_deref() != Some(sorted_ids.as_slice())
            {
                return Err(OxilMongrelKvError::Validation(
                    "composed MKKV pages must share identical scope, n_kv_heads, and populated layer_ids"
                        .into(),
                ));
            }
        } else {
            expected_scope = view.scope;
            expected_scope_id = Some(view.scope_id);
            expected_nkv = Some(view.n_kv_heads);
            expected_layer_ids = Some(sorted_ids);
            unpopulated_swa_layers = swa_missing;
        }

        let t_offset = total_tokens as usize;
        cursor = cursor
            .checked_add(view.n_tokens)
            .ok_or_else(|| OxilMongrelKvError::Validation("MKKV token offset overflow".into()))?;
        total_tokens = total_tokens
            .checked_add(view.n_tokens)
            .ok_or_else(|| OxilMongrelKvError::Validation("MKKV total_tokens overflow".into()))?;
        if (cursor as usize) > config.max_total_tokens
            || (cursor as usize) > target.max_context_tokens
        {
            return Err(OxilMongrelKvError::Validation(format!(
                "MKKV composed end position ({cursor}) exceeds context/policy limit"
            )));
        }

        let rope_table_global = if delta_pos != 0 && target.global_rope_dim > 0 {
            if target.has_k_norm_after_rope {
                return Err(OxilMongrelKvError::Validation(
                    "non-zero RoPE delta is unsupported when K-norm is applied after RoPE".into(),
                ));
            }
            Some(PartialRopeDeltaTable::new_with_options(
                delta_pos,
                usize::from(target.global_head_dim),
                target.global_rope_dim,
                target.global_rope_base,
                target.rope_style,
                1.0,
                None,
            )?)
        } else {
            None
        };

        parsed_pages.push(ComposedPage {
            view,
            t_offset,
            rope_table_global,
        });
    }

    let scope_id = expected_scope_id
        .ok_or_else(|| OxilMongrelKvError::InvalidRequest("no MKKV pages decoded".into()))?;
    let scope = expected_scope;
    let n_kv_heads = expected_nkv.unwrap_or(0);
    let n_kv = usize::from(n_kv_heads);
    let total_t = total_tokens as usize;
    let n_layers = parsed_pages[0].view.layers.len();

    // Resolve matching per-layer references across all composed pages up front.
    let mut layer_plans = Vec::with_capacity(n_layers);
    let mut total_wire_bytes = 0usize;
    for l_idx in 0..n_layers {
        let meta = parsed_pages[0].view.layers[l_idx];
        let hd = usize::from(meta.head_dim);
        let total_elems = n_kv
            .checked_mul(total_t)
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| {
                OxilMongrelKvError::Validation("MKKV hydrated tensor overflow".into())
            })?;
        let mut segments = Vec::with_capacity(parsed_pages.len());
        for cp in &parsed_pages {
            let layer = cp
                .view
                .layers
                .iter()
                .copied()
                .find(|l| l.layer_id == meta.layer_id)
                .ok_or_else(|| {
                    OxilMongrelKvError::Validation(format!(
                        "composed MKKV page missing expected layer_id {}",
                        meta.layer_id
                    ))
                })?;
            if layer.head_dim != meta.head_dim || layer.is_global != meta.is_global {
                return Err(OxilMongrelKvError::Validation(format!(
                    "composed MKKV layer {} geometry mismatch",
                    meta.layer_id
                )));
            }
            total_wire_bytes = total_wire_bytes
                .saturating_add(layer.k_data.len())
                .saturating_add(layer.v_data.len());
            let rope_ref = if layer.is_global {
                cp.rope_table_global.as_ref()
            } else {
                None
            };
            segments.push((layer, cp.view.n_tokens as usize, cp.t_offset, rope_ref));
        }
        layer_plans.push(MkkvLayerPlan {
            layer_id: meta.layer_id,
            head_dim: meta.head_dim,
            is_global: meta.is_global,
            total_elems,
            segments,
        });
    }

    let avail = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let use_parallel = worker_threads(n_layers * 2, total_wire_bytes) > 1;
    let sub_threads_per_plane = if use_parallel {
        avail.div_ceil((n_layers * 2).max(1)).max(1)
    } else {
        1
    };

    let hydrated_layers: Vec<SparseMkkvLayerHydration> = if use_parallel {
        std::thread::scope(
            |s| -> Result<Vec<SparseMkkvLayerHydration>, OxilMongrelKvError> {
                let mut plane_handles = Vec::with_capacity(n_layers * 2);
                for lp in &layer_plans {
                    let hd = usize::from(lp.head_dim);
                    let total_elems = lp.total_elems;
                    let segments = &lp.segments;
                    plane_handles.push(s.spawn(
                        move || -> Result<KvPlaneBuffer, OxilMongrelKvError> {
                            let mut k_buf = KvPlaneBuffer::alloc(target_dtype, total_elems)?;
                            for &(layer, src_tokens, t_off, rope_ref) in segments {
                                dequant_transpose_mkkv_plane_parallel(
                                    layer.k_data,
                                    layer.k_scales_f16,
                                    layer.quant,
                                    src_tokens,
                                    total_t,
                                    t_off,
                                    n_kv,
                                    hd,
                                    rope_ref,
                                    k_buf.as_mut_view(),
                                    sub_threads_per_plane,
                                )?;
                            }
                            Ok(k_buf)
                        },
                    ));
                    plane_handles.push(s.spawn(
                        move || -> Result<KvPlaneBuffer, OxilMongrelKvError> {
                            let mut v_buf = KvPlaneBuffer::alloc(target_dtype, total_elems)?;
                            for &(layer, src_tokens, t_off, _) in segments {
                                dequant_transpose_mkkv_plane_parallel(
                                    layer.v_data,
                                    layer.v_scales_f16,
                                    layer.quant,
                                    src_tokens,
                                    total_t,
                                    t_off,
                                    n_kv,
                                    hd,
                                    None,
                                    v_buf.as_mut_view(),
                                    sub_threads_per_plane,
                                )?;
                            }
                            Ok(v_buf)
                        },
                    ));
                }

                let mut results: Vec<Result<KvPlaneBuffer, OxilMongrelKvError>> =
                    Vec::with_capacity(plane_handles.len());
                for h in plane_handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => {
                            return Err(OxilMongrelKvError::Validation(
                                "MKKV hydration worker thread panicked".into(),
                            ));
                        }
                    }
                }

                let mut out = Vec::with_capacity(n_layers);
                let mut iter = results.into_iter();
                for lp in &layer_plans {
                    let k_buf = iter.next().ok_or_else(|| {
                        OxilMongrelKvError::Validation("missing MKKV K plane result".into())
                    })??;
                    let v_buf = iter.next().ok_or_else(|| {
                        OxilMongrelKvError::Validation("missing MKKV V plane result".into())
                    })??;
                    let (k_h_t_d, k_act_bytes) = k_buf.into_parts();
                    let (v_h_t_d, v_act_bytes) = v_buf.into_parts();
                    out.push(SparseMkkvLayerHydration {
                        layer_id: lp.layer_id,
                        head_dim: lp.head_dim,
                        is_global: lp.is_global,
                        kv_dtype: target_dtype,
                        k_h_t_d,
                        v_h_t_d,
                        k_act_bytes,
                        v_act_bytes,
                    });
                }
                Ok(out)
            },
        )?
    } else {
        let mut out = Vec::with_capacity(n_layers);
        for lp in &layer_plans {
            let hd = usize::from(lp.head_dim);
            let mut k_buf = KvPlaneBuffer::alloc(target_dtype, lp.total_elems)?;
            let mut v_buf = KvPlaneBuffer::alloc(target_dtype, lp.total_elems)?;
            for &(layer, src_tokens, t_off, rope_ref) in &lp.segments {
                dequant_transpose_mkkv_plane_parallel(
                    layer.k_data,
                    layer.k_scales_f16,
                    layer.quant,
                    src_tokens,
                    total_t,
                    t_off,
                    n_kv,
                    hd,
                    rope_ref,
                    k_buf.as_mut_view(),
                    1,
                )?;
                dequant_transpose_mkkv_plane_parallel(
                    layer.v_data,
                    layer.v_scales_f16,
                    layer.quant,
                    src_tokens,
                    total_t,
                    t_off,
                    n_kv,
                    hd,
                    None,
                    v_buf.as_mut_view(),
                    1,
                )?;
            }
            let (k_h_t_d, k_act_bytes) = k_buf.into_parts();
            let (v_h_t_d, v_act_bytes) = v_buf.into_parts();
            out.push(SparseMkkvLayerHydration {
                layer_id: lp.layer_id,
                head_dim: lp.head_dim,
                is_global: lp.is_global,
                kv_dtype: target_dtype,
                k_h_t_d,
                v_h_t_d,
                k_act_bytes,
                v_act_bytes,
            });
        }
        out
    };

    let first_start = start_pos.unwrap_or(0);
    let page_shas: Vec<&str> = bundles.iter().map(LoadedFileBundle::sha256).collect();
    let effective_sys_sha = request_system_prompt_sha256
        .or(config.expected_system_prompt_sha256.as_deref())
        .or_else(|| {
            bundles.iter().find_map(|b| {
                b.manifest
                    .as_ref()
                    .and_then(|m| m.system_prompt_sha256.as_deref())
                    .filter(|s| !s.is_empty())
            })
        });
    let effective_base_fp = config
        .expected_base_fingerprint
        .as_deref()
        .or_else(|| specs[0].expected_base_fingerprint())
        .or_else(|| {
            bundles.iter().find_map(|b| {
                b.manifest
                    .as_ref()
                    .and_then(|m| m.base_fingerprint.as_ref())
                    .and_then(|bf| bf.vo_basis_sha256.as_deref())
                    .filter(|s| !s.is_empty())
            })
        });
    let salt = try_compute_prefix_cache_isolation_salt(
        expected_tenant,
        &page_shas,
        effective_sys_sha,
        effective_base_fp,
        first_start,
    )?;

    Ok(HydratedPrefixPlan::SparseMkkv(SparseMkkvHydration {
        scope,
        scope_id,
        n_kv_heads,
        start_pos: first_start,
        total_tokens,
        layers: hydrated_layers,
        unpopulated_swa_layers,
        swa_skip_tokens: total_tokens,
        isolation: CacheIsolationToken {
            salt,
            bypass_prefix_cache: true,
            skip_cache_insert: true,
            skip_ssd_hypic: true,
        },
    }))
}
