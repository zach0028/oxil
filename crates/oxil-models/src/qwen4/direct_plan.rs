//! Pinned `MTLBuffer` execution-plan builder for direct Metal 3/4 [`Qwen4MoeModel`] decode.

use std::sync::OnceLock;

use oxil_backend::oxil_metal::{
    DFlashLinearDesc, Qwen4GdnDesc, Qwen4HcDesc, Qwen4LayerDesc, Qwen4MoeDesc, Qwen4PlanDesc,
    Qwen4PleDesc, Qwen4QsaDesc,
};
use oxil_backend::{MlxBackend, Tensor};

use crate::ModelError;
use crate::qwen4::dflash_direct::{
    empty_linear_desc, inspect_embedding, inspect_linear, inspect_tensor_aligned,
};
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::{AttentionBranch, Qwen4MoeModel};
use crate::weights::{LinearWeights, SwitchLinearWeights};

/// Returns `true` unless the user explicitly disables direct Metal `Qwen4` via env var.
#[must_use]
pub(super) fn direct_qwen4_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("OXIL_NO_DIRECT_QWEN4").as_deref(),
            Ok("1" | "true" | "TRUE")
        )
    })
}

/// Cached pinned `MTLBuffer` descriptor plan + reusable CoW logits slots for [`Qwen4MoeModel`].
pub(crate) struct DirectQwen4Cache {
    pub(super) embed_key: (u64, u64),
    pub(super) lm_head_key: (u64, u64),
    pub(super) plan: Qwen4PlanDesc,
    pub(super) logits_l1_buf: Option<Tensor>,
    pub(super) logits_batch_buf: Option<(usize, Tensor)>,
}

fn inspect_linear_parts(
    backend: &MlxBackend,
    lin: &LinearWeights,
) -> Result<Option<Vec<DFlashLinearDesc>>, ModelError> {
    match lin {
        LinearWeights::ConcatRows(parts) => {
            if parts.is_empty() {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(parts.len());
            for part in parts {
                let Some(sub) = inspect_linear_parts(backend, part)? else {
                    return Ok(None);
                };
                out.extend(sub);
            }
            Ok(Some(out))
        }
        _ => Ok(inspect_linear(backend, lin)?.map(|d| vec![d])),
    }
}

fn inspect_switch_affine(
    backend: &MlxBackend,
    sw: &SwitchLinearWeights,
) -> Result<Option<(DFlashLinearDesc, usize, usize, usize)>, ModelError> {
    let Some((w, s, b, bits, gs)) = sw.as_quantized_affine() else {
        return Ok(None);
    };
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || !matches!(gs, 32 | 64 | 128) {
        return Ok(None);
    }
    let ws = w.shape();
    let ss = s.shape();
    if ws.len() != 3 || ss.len() != 3 {
        return Ok(None);
    }
    let ne = ws[0];
    let out_f = ws[1];
    let in_f = ss[2].saturating_mul(usize::try_from(gs).unwrap_or(0));
    if ne == 0 || out_f == 0 || in_f == 0 || !in_f.is_multiple_of(64) {
        return Ok(None);
    }
    let (Some((wb, _)), Some((sb, s_dt)), Some((bb, b_dt))) = (
        inspect_tensor_aligned(backend, w)?,
        inspect_tensor_aligned(backend, s)?,
        inspect_tensor_aligned(backend, b)?,
    ) else {
        return Ok(None);
    };
    if s_dt != b_dt || (s_dt != 0 && s_dt != 1) {
        return Ok(None);
    }
    Ok(Some((
        DFlashLinearDesc {
            w_buf: wb.mtl_buf,
            w_off: wb.offset,
            s_buf: sb.mtl_buf,
            s_off: sb.offset,
            b_buf: bb.mtl_buf,
            b_off: bb.offset,
            out_features: u32::try_from(out_f).unwrap_or(0),
            in_features: u32::try_from(in_f).unwrap_or(0),
            bits: u32::try_from(bits).unwrap_or(0),
            group_size: u32::try_from(gs).unwrap_or(64),
            is_f16: s_dt == 1,
        },
        ne,
        out_f,
        in_f,
    )))
}

fn inspect_hc(
    backend: &MlxBackend,
    hc: &GatedResidual,
    act_dtype: u32,
) -> Result<Option<Qwen4HcDesc>, ModelError> {
    let (Some((nb, n_dt)), Some(down_parts), Some(up_proj)) = (
        inspect_tensor_aligned(backend, &hc.hc_norm)?,
        inspect_linear_parts(backend, &hc.down_proj)?,
        inspect_linear(backend, &hc.input_mix_weight_up)?,
    ) else {
        return Ok(None);
    };
    if n_dt != act_dtype {
        return Ok(None);
    }
    let norm_elems: usize = hc.hc_norm.shape().iter().product();
    let norm_groups = if norm_elems >= hc.hc_count * hc.hidden_size {
        hc.hc_count
    } else {
        1
    };
    Ok(Some(Qwen4HcDesc {
        hc_norm_buf: nb.mtl_buf,
        hc_norm_off: nb.offset,
        norm_groups: u32::try_from(norm_groups).unwrap_or(1),
        hc_lowrank: u32::try_from(hc.hc_lowrank).unwrap_or(0),
        has_fused_inject: hc.has_fused_inject,
        down_proj: down_parts,
        up_proj,
    }))
}

fn empty_ple_desc() -> Qwen4PleDesc {
    Qwen4PleDesc {
        present: false,
        ple_embed_dim: 0,
        state_len: 0,
        kernel_size: 0,
        dilation: 1,
        kv_proj: Vec::new(),
        norm_key_buf: 0,
        norm_key_off: 0,
        norm_key_groups: 1,
        norm_query_buf: 0,
        norm_query_off: 0,
        norm_query_groups: 1,
        norm_conv_buf: 0,
        norm_conv_off: 0,
        norm_conv_groups: 1,
        conv1d_w_buf: 0,
        conv1d_w_off: 0,
    }
}

fn empty_gdn_desc() -> Qwen4GdnDesc {
    Qwen4GdnDesc {
        num_k_heads: 0,
        num_v_heads: 0,
        head_dim: 0,
        use_sigmoid_gate: false,
        a_log_dtype: 0,
        in_proj_all: Vec::new(),
        conv1d_w_buf: 0,
        conv1d_w_off: 0,
        a_log_buf: 0,
        a_log_off: 0,
        dt_bias_buf: 0,
        dt_bias_off: 0,
        norm_w_buf: 0,
        norm_w_off: 0,
        out_proj: empty_linear_desc(),
    }
}

fn empty_qsa_desc() -> Qwen4QsaDesc {
    Qwen4QsaDesc {
        num_heads: 0,
        num_kv_heads: 0,
        head_dim: 0,
        idx_heads: 0,
        idx_dim: 0,
        compress_ratio: 4,
        block_topk: 512,
        rope_theta: 1_000_000.0,
        scale: 0.0625,
        qkv_idx_proj: Vec::new(),
        q_norm_buf: 0,
        q_norm_off: 0,
        k_norm_buf: 0,
        k_norm_off: 0,
        q_idx_ln_buf: 0,
        q_idx_ln_off: 0,
        k_idx_ln_buf: 0,
        k_idx_ln_off: 0,
        o_proj: empty_linear_desc(),
    }
}

impl Qwen4MoeModel {
    /// Builds and caches a pinned direct Metal 3/4 execution plan for this model, returning
    /// `Ok(None)` cleanly if any weight uses an unsupported format (e.g. FITQ `Trellis`/`Plain8`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn resolve_direct_plan(
        &self,
        backend: &MlxBackend,
    ) -> Result<Option<Qwen4PlanDesc>, ModelError> {
        if !direct_qwen4_enabled()
            || !self.config.hidden_size.is_multiple_of(64)
            || self.config.hc_count == 0
            || self.layers.is_empty()
        {
            return Ok(None);
        }
        let Some(embed_tokens) =
            inspect_embedding(backend, &self.embed_tokens, self.config.hidden_size)?
        else {
            return Ok(None);
        };
        let Some(lm_head) = inspect_linear(backend, &self.lm_head)? else {
            return Ok(None);
        };
        let embed_key = (embed_tokens.w_buf, embed_tokens.w_off);
        let lm_head_key = (lm_head.w_buf, lm_head.w_off);

        if let Ok(guard) = self.direct_plan.lock()
            && let Some(cached) = guard.as_ref()
            && cached.embed_key == embed_key
            && cached.lm_head_key == lm_head_key
        {
            return Ok(Some(cached.plan.clone()));
        }

        let Some((_, act_dtype)) =
            inspect_tensor_aligned(backend, &self.hyper_connection_mixer.hc_norm)?
        else {
            return Ok(None);
        };
        if act_dtype != 0 && act_dtype != 1 {
            return Ok(None);
        }
        let Some(final_hc) = inspect_hc(backend, &self.hyper_connection_mixer, act_dtype)? else {
            return Ok(None);
        };

        let h = self.config.hidden_size;
        let hc = self.config.hc_count;
        let mut ple_count = 0usize;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (Some(attn_hc), Some(mlp_hc)) = (
                inspect_hc(backend, &layer.attn_hc, act_dtype)?,
                inspect_hc(backend, &layer.mlp_hc, act_dtype)?,
            ) else {
                return Ok(None);
            };
            let ple_desc = if let Some(ple) = layer.ple.as_ref() {
                ple_count += 1;
                if ple_count > 1 || ple.short_conv_state_len > 16 || ple.conv_dilation == 0 {
                    return Ok(None);
                }
                let (
                    Some(kv_proj),
                    Some((nk, nk_dt)),
                    Some((nq, nq_dt)),
                    Some((nc, nc_dt)),
                    Some((cw, cw_dt)),
                ) = (
                    inspect_linear_parts(backend, &ple.kv_proj)?,
                    inspect_tensor_aligned(backend, &ple.norm_key)?,
                    inspect_tensor_aligned(backend, &ple.norm_query)?,
                    inspect_tensor_aligned(backend, &ple.norm_conv)?,
                    inspect_tensor_aligned(backend, &ple.conv1d_weight)?,
                )
                else {
                    return Ok(None);
                };
                if nk_dt != act_dtype
                    || nq_dt != act_dtype
                    || nc_dt != act_dtype
                    || cw_dt != act_dtype
                {
                    return Ok(None);
                }
                let k_size = ple.short_conv_state_len / ple.conv_dilation + 1;
                let grp = |t: &Tensor| -> u32 {
                    let elems: usize = t.shape().iter().product();
                    u32::try_from(if elems >= hc * h { hc } else { 1 }).unwrap_or(1)
                };
                Qwen4PleDesc {
                    present: true,
                    ple_embed_dim: u32::try_from(ple.ple_embed_dim).unwrap_or(0),
                    state_len: u32::try_from(ple.short_conv_state_len).unwrap_or(0),
                    kernel_size: u32::try_from(k_size).unwrap_or(1),
                    dilation: u32::try_from(ple.conv_dilation).unwrap_or(1),
                    kv_proj,
                    norm_key_buf: nk.mtl_buf,
                    norm_key_off: nk.offset,
                    norm_key_groups: grp(&ple.norm_key),
                    norm_query_buf: nq.mtl_buf,
                    norm_query_off: nq.offset,
                    norm_query_groups: grp(&ple.norm_query),
                    norm_conv_buf: nc.mtl_buf,
                    norm_conv_off: nc.offset,
                    norm_conv_groups: grp(&ple.norm_conv),
                    conv1d_w_buf: cw.mtl_buf,
                    conv1d_w_off: cw.offset,
                }
            } else {
                empty_ple_desc()
            };

            let (is_full_attn, gdn_desc, qsa_desc) = match &layer.attn_branch {
                AttentionBranch::Gdn(g) => {
                    if g.conv_kernel_size != 4 || g.head_k_dim != 128 || g.head_v_dim != 128 {
                        return Ok(None);
                    }
                    let (
                        Some(in_proj),
                        Some((cw, cw_dt)),
                        Some((al, al_dt)),
                        Some((db, db_dt)),
                        Some((nw, nw_dt)),
                        Some(out_proj),
                    ) = (
                        inspect_linear_parts(backend, &g.in_proj_all)?,
                        inspect_tensor_aligned(backend, &g.conv1d_weight)?,
                        inspect_tensor_aligned(backend, &g.a_log)?,
                        inspect_tensor_aligned(backend, &g.dt_bias)?,
                        inspect_tensor_aligned(backend, &g.norm_weight)?,
                        inspect_linear(backend, &g.out_proj)?,
                    )
                    else {
                        return Ok(None);
                    };
                    if cw_dt != act_dtype || db_dt != act_dtype || nw_dt != act_dtype || al_dt > 2 {
                        return Ok(None);
                    }
                    (
                        false,
                        Qwen4GdnDesc {
                            num_k_heads: u32::try_from(g.num_k_heads).unwrap_or(0),
                            num_v_heads: u32::try_from(g.num_v_heads).unwrap_or(0),
                            head_dim: u32::try_from(g.head_k_dim).unwrap_or(128),
                            use_sigmoid_gate: g.use_sigmoid_gate,
                            a_log_dtype: al_dt,
                            in_proj_all: in_proj,
                            conv1d_w_buf: cw.mtl_buf,
                            conv1d_w_off: cw.offset,
                            a_log_buf: al.mtl_buf,
                            a_log_off: al.offset,
                            dt_bias_buf: db.mtl_buf,
                            dt_bias_off: db.offset,
                            norm_w_buf: nw.mtl_buf,
                            norm_w_off: nw.offset,
                            out_proj,
                        },
                        empty_qsa_desc(),
                    )
                }
                AttentionBranch::Full(fa) => {
                    if fa.rotary_dim != 64
                        || fa.head_dim == 0
                        || fa.head_dim > 256
                        || !fa.head_dim.is_multiple_of(64)
                        || fa.indexer.head_dim != 128
                        || fa.indexer.compress_ratio != 4
                        || fa.indexer.block_topk > 512
                    {
                        return Ok(None);
                    }
                    let (
                        Some(qkv_idx),
                        Some((qn, qn_dt)),
                        Some((kn, kn_dt)),
                        Some((qiln, qi_dt)),
                        Some((kiln, ki_dt)),
                        Some(o_proj),
                    ) = (
                        inspect_linear_parts(backend, &fa.qkv_idx_proj)?,
                        inspect_tensor_aligned(backend, &fa.q_norm)?,
                        inspect_tensor_aligned(backend, &fa.k_norm)?,
                        inspect_tensor_aligned(backend, &fa.indexer.q_layernorm)?,
                        inspect_tensor_aligned(backend, &fa.indexer.k_layernorm)?,
                        inspect_linear(backend, &fa.o_proj)?,
                    )
                    else {
                        return Ok(None);
                    };
                    if qn_dt != act_dtype
                        || kn_dt != act_dtype
                        || qi_dt != act_dtype
                        || ki_dt != act_dtype
                    {
                        return Ok(None);
                    }
                    (
                        true,
                        empty_gdn_desc(),
                        Qwen4QsaDesc {
                            num_heads: u32::try_from(fa.num_heads).unwrap_or(0),
                            num_kv_heads: u32::try_from(fa.num_kv_heads).unwrap_or(0),
                            head_dim: u32::try_from(fa.head_dim).unwrap_or(0),
                            idx_heads: u32::try_from(fa.indexer.n_heads).unwrap_or(0),
                            idx_dim: u32::try_from(fa.indexer.head_dim).unwrap_or(128),
                            compress_ratio: u32::try_from(fa.indexer.compress_ratio).unwrap_or(4),
                            block_topk: u32::try_from(fa.indexer.block_topk).unwrap_or(512),
                            rope_theta: fa.rope_theta,
                            scale: fa.scale,
                            qkv_idx_proj: qkv_idx,
                            q_norm_buf: qn.mtl_buf,
                            q_norm_off: qn.offset,
                            k_norm_buf: kn.mtl_buf,
                            k_norm_off: kn.offset,
                            q_idx_ln_buf: qiln.mtl_buf,
                            q_idx_ln_off: qiln.offset,
                            k_idx_ln_buf: kiln.mtl_buf,
                            k_idx_ln_off: kiln.offset,
                            o_proj,
                        },
                    )
                }
            };

            let moe = &layer.mlp;
            let (Some((rt_gu, ne, gu_out, _)), Some((rt_dn, ne2, _, ni))) = (
                inspect_switch_affine(backend, &moe.switch_gate_up)?,
                inspect_switch_affine(backend, &moe.switch_down)?,
            ) else {
                return Ok(None);
            };
            if ne != ne2 || ne > 512 || moe.top_k > 8 || gu_out != 2 * ni || !ni.is_multiple_of(64)
            {
                return Ok(None);
            }
            let (has_packed_sg, router, sh_gate) =
                if let Some(rws) = moe.router_with_shgate.as_ref() {
                    let Some(r) = inspect_linear(backend, rws)? else {
                        return Ok(None);
                    };
                    (true, r, empty_linear_desc())
                } else {
                    let (Some(r), Some(sg)) = (
                        inspect_linear(backend, &moe.router)?,
                        inspect_linear(backend, &moe.shared_expert_gate)?,
                    ) else {
                        return Ok(None);
                    };
                    (false, r, sg)
                };
            let (Some(sh_gu), Some(sh_dn)) = (
                inspect_linear(backend, &moe.shared_gate_up)?,
                inspect_linear(backend, &moe.shared_down_proj)?,
            ) else {
                return Ok(None);
            };
            if sh_gu.bits == 0 || sh_dn.bits == 0 {
                return Ok(None);
            }

            layers.push(Qwen4LayerDesc {
                is_full_attn,
                attn_hc,
                mlp_hc,
                ple: ple_desc,
                gdn: gdn_desc,
                qsa: qsa_desc,
                moe: Qwen4MoeDesc {
                    num_experts: u32::try_from(ne).unwrap_or(0),
                    top_k: u32::try_from(moe.top_k).unwrap_or(0),
                    intermediate_size: u32::try_from(ni).unwrap_or(0),
                    norm_topk_prob: moe.norm_topk_prob,
                    has_packed_sg,
                    router,
                    sh_gate,
                    rt_gate_up: rt_gu,
                    rt_down: rt_dn,
                    sh_gate_up: sh_gu,
                    sh_down: sh_dn,
                },
            });
        }

        let plan = Qwen4PlanDesc {
            hidden_size: u32::try_from(h).unwrap_or(0),
            hc_count: u32::try_from(hc).unwrap_or(0),
            vocab_size: u32::try_from(self.config.vocab_size).unwrap_or(0),
            rms_norm_eps: self.config.rms_norm_eps,
            act_is_f16: act_dtype == 1,
            embed_tokens,
            final_hc,
            lm_head,
            layers,
        };
        if let Ok(mut guard) = self.direct_plan.lock() {
            *guard = Some(DirectQwen4Cache {
                embed_key,
                lm_head_key,
                plan: plan.clone(),
                logits_l1_buf: None,
                logits_batch_buf: None,
            });
        }
        Ok(Some(plan))
    }
}
