#include "oxil_mistral5_runtime.hpp"
#include "oxil_mistral5_hyprex.hpp"
#include "oxil_mistral5_state.hpp"
#include "oxil_gpu_sampling.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_sampling.rs.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline BufRef mk_ref(const M5BufRef& r) {
  return mk_buf(r.buf, r.off);
}

struct M5WideReadParamsHost {
  std::uint32_t T, D, num_streams, has_read2;
  float eps, pad0;
};

struct M5WideFusedParamsHost {
  std::uint32_t T, D, num_streams, has_extra, has_read2, pad0;
  float max_forget, eps;
};

struct M5GdpCommitParamsHost {
  std::uint32_t T, n_heads, qk_dim, v_dim, num_householder, write_state, has_lower_bound;
  float lower_bound, eps;
  std::uint32_t save_step_states, pad0, pad1;
};

struct M5MoeParamsHost {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t pad0, pad1;
};

}  // namespace

void m5_ensure_spec_output_buffers(
    Mistral5EngineImpl& eng, std::uint32_t T_lm, bool need_logits_buf) {
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t argmax_blocks =
      std::max<std::size_t>(4096u, (std::size_t(eng.vocab_size) + 1023u) / 1024u);
  const std::size_t need_av = std::size_t(T_lm) * argmax_blocks * sizeof(float);
  const std::size_t need_ai = std::size_t(T_lm) * argmax_blocks * sizeof(std::uint32_t);
  if (!eng.argmax_v_buf || eng.argmax_v_buf.length < need_av ||
      !eng.argmax_i_buf || eng.argmax_i_buf.length < need_ai) {
    id<MTLBuffer> av_nb = [dev newBufferWithLength:need_av options:MTLResourceStorageModeShared];
    id<MTLBuffer> ai_nb = [dev newBufferWithLength:need_ai options:MTLResourceStorageModeShared];
    if (!av_nb || !ai_nb) {
      throw std::runtime_error("oxil-metal m5: deep-spec argmax scratch alloc failed");
    }
    eng.argmax_v_buf = av_nb;
    eng.argmax_i_buf = ai_nb;
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  const std::size_t need_ao = std::size_t(T_lm) * sizeof(std::uint32_t);
  if (!eng.argmax_out_buf || eng.argmax_out_buf.length < need_ao) {
    id<MTLBuffer> ao_nb = [dev newBufferWithLength:need_ao options:MTLResourceStorageModeShared];
    if (!ao_nb) {
      throw std::runtime_error("oxil-metal m5: deep-spec argmax_out alloc failed");
    }
    eng.argmax_out_buf = ao_nb;
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  if (need_logits_buf || T_lm > 4u) {
    const std::size_t need_lg = std::size_t(T_lm) * eng.vocab_size * sizeof(float);
    if (!eng.logits_buf || eng.logits_buf.length < need_lg) {
      id<MTLBuffer> lg_nb = [dev newBufferWithLength:need_lg options:MTLResourceStorageModeShared];
      if (!lg_nb) {
        throw std::runtime_error("oxil-metal m5: deep-spec logits_buf alloc failed");
      }
      eng.logits_buf = lg_nb;
#if OXIL_HAS_METAL32_SDK
      eng.engine_res_dirty = true;
#endif
    }
  }
}

void m5_ensure_sample_arena(Mistral5EngineImpl& eng, std::uint32_t num_rows) {
  const std::uint32_t cap_rows = std::max<std::uint32_t>(num_rows, 4u);
  const std::uint64_t need_priv = gpu_sampling_scratch_bytes(cap_rows, eng.vocab_size);
  const std::uint64_t need_sh =
      512ULL + ((std::uint64_t(cap_rows) * sizeof(GpuSampleRowDesc) + 255ULL) & ~255ULL) + 4096ULL;
  if (eng.sample_arena && eng.sample_arena->private_capacity() >= need_priv &&
      eng.sample_arena->shared_capacity() >= need_sh) {
    return;
  }
  if (eng.sample_arena && OxilContext::instance().m4_poisoned()) {
    OxilContext::instance().retire_owned(std::shared_ptr<OxilArena>(std::move(eng.sample_arena)));
  }
  eng.sample_arena =
      std::make_unique<OxilArena>(OxilContext::instance().device(), need_priv, need_sh);
#if OXIL_HAS_METAL32_SDK
  eng.engine_res_dirty = true;
#endif
}

static void convert_m5_sample_rows(
    rust::Slice<const GpuSampleRowDescFfi> src,
    std::vector<GpuSampleRowDesc>& dst) {
  dst.resize(src.size());
  for (std::size_t r = 0u; r < src.size(); ++r) {
    const auto& s = src[r];
    auto& d = dst[r];
    d = GpuSampleRowDesc{};
    d.temperature = s.temperature; d.top_p = s.top_p; d.min_p = s.min_p; d.top_k = s.top_k;
    d.repetition_penalty = s.repetition_penalty; d.frequency_penalty = s.frequency_penalty;
    d.presence_penalty = s.presence_penalty; d.u_draw = s.u_draw; d.u_accept = s.u_accept;
    d.draft_child_id = s.draft_child_id; d.row_flags = s.row_flags; d.lane_id = s.lane_id;
    d.lane_row_first = s.lane_row_first; d.ancestors_mask = s.ancestors_mask;
    d.mask_row_idx = s.mask_row_idx;
    for (int i = 0; i < 4; ++i) d.exclude_eos[i] = s.exclude_eos[i];
  }
}

M5StepOut m5_forward_core(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    const std::uint32_t* mm_pos,
    const std::uint16_t* mm_bf16,
    std::size_t mm_count,
    std::size_t mm_bf16_len,
    bool copy_last_logits,
    bool copy_all_logits,
    bool save_spec_snapshots,
    bool sync_mtp_prefill,
    bool skip_lm_head,
    rust::Slice<float> out_logits,
    const GpuSampleRowDesc* sample_rows = nullptr,
    GpuSampleEvalOut* sample_out = nullptr) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (mm_bf16_len != mm_count * std::size_t(eng->dim)) {
      throw std::runtime_error("oxil-metal m5: mm_embeds_bf16 count mismatch vs img_token_id count");
    }
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0u || T > 2048u) {
      throw std::runtime_error("oxil-metal m5: forward token chunk must be in 1..=2048");
    }
    if (save_spec_snapshots && T > kM5MaxSpecLen) {
      throw std::runtime_error("oxil-metal m5: save_spec_snapshots requires T <= 15");
    }

    auto& slot = eng->active_slot();
    const std::uint32_t pos_start = slot.kv_pos;
    const std::uint32_t total_kv = pos_start + T;
    if (sync_mtp_prefill && eng->mtp.enabled && !save_spec_snapshots &&
        pos_start > 0u && slot.mtp_kv_pos + 1u != pos_start) {
      throw std::runtime_error("oxil-metal m5: sync_mtp_prefill requires mtp_kv_pos + 1 == pos_start");
    }
    const std::uint32_t mtp_end =
        (sync_mtp_prefill && eng->mtp.enabled && !save_spec_snapshots && pos_start > 0u)
            ? (slot.mtp_kv_pos + T)
            : total_kv;
    const std::uint32_t max_kv = std::max<std::uint32_t>(total_kv, mtp_end);
    eng->ensure_slot_kv_capacity(slot, max_kv + 4u, eng->mtp.enabled);

    M5ScratchLayout L{};
    m5_ensure_exact_scratch(*eng, T, max_kv, L);

    std::memcpy(eng->tok_id_buf.contents, tokens.data(), std::size_t(T) * sizeof(std::uint32_t));
    if (sync_mtp_prefill && eng->mtp.enabled && pos_start > 0u) {
      std::memcpy(
          static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.final_h_prev,
          slot.saved_hidden_buf.contents,
          std::size_t(eng->dim) * 2u);
    }

    // Zero-copy CPU embedding fill directly from mmap_ptr -> scratch L.streams [T, 3, D] BF16,
    // with optional multimodal BF16 row injection at `mm_pos`.
    m5_fill_cpu_embeds(
        *eng, tokens.data(), T, 0u, mm_pos, mm_bf16, mm_count, eng->num_residuals,
        static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.streams);

    const auto t0 = std::chrono::steady_clock::now();
    auto& s = *eng->stream;
    const char* cal_dir = (T >= 16u && !save_spec_snapshots) ? m5_cal_dump_dir() : nullptr;
    const char* act_dir = (T >= 16u && !save_spec_snapshots) ? m5_act_dump_dir() : nullptr;
    const char* w2_dir = (T >= 16u && !save_spec_snapshots) ? m5_w2_diag_dir() : nullptr;
    const bool any_probe = (cal_dir != nullptr) || (act_dir != nullptr) || (w2_dir != nullptr);
    static const bool prof = []() {
      const char* p = std::getenv("OXIL_M5_PROFILE");
      return p && p[0] != '0' && p[0] != '\0';
    }();
    static const bool dbg_on = []() {
      const char* d = std::getenv("OXIL_M5_DEBUG");
      return d && d[0] != '0' && d[0] != '\0';
    }();
    double prof_gdp = 0.0, prof_dsa = 0.0, prof_dense = 0.0;
    double prof_moe_rs = 0.0, prof_moe_rt = 0.0, prof_head = 0.0;
    auto prof_t = std::chrono::steady_clock::now();
    auto prof_sync = [&](double& bucket, std::size_t si) {
      if (!prof) return;
      s.commit_and_wait();
      const auto now = std::chrono::steady_clock::now();
      bucket += std::chrono::duration<double, std::milli>(now - prof_t).count();
      prof_t = now;
      s.begin();
      eng->sync_residency_and_attach_stage(s, si);
    };
    const auto& psos = mistral5_psos();
    id<MTLBuffer> sc = eng->scratch_buf;
    const bool score_all = (T <= kM5MaxSpecLen) && (save_spec_snapshots || copy_all_logits);
    const std::uint32_t T_lm = score_all ? T : 1u;
    const bool gpu_sample = (sample_rows != nullptr && sample_out != nullptr && !skip_lm_head);
    if (gpu_sample) m5_ensure_sample_arena(*eng, T_lm);

    const bool need_logits_buf =
        gpu_sample || ((copy_last_logits || copy_all_logits) && !out_logits.empty()) ||
        (score_all && T_lm > 4u);
    if (T_lm > 4u && !skip_lm_head) {
      m5_ensure_spec_output_buffers(*eng, T_lm, need_logits_buf);
    }
    // Sampled MTP verify (`copy_all_logits && save_spec_snapshots`) consumes `out_logits` directly
    // on CPU and never reads `argmax_tokens` -> skip redundant 4.2 MB argmax scan + 2 barriers!
    const bool skip_argmax =
        gpu_sample || (need_logits_buf && copy_all_logits && save_spec_snapshots);

    for (std::size_t si = 0u; si < eng->stages.size(); ++si) {
      const auto& st = eng->stages[si];
      s.begin();
      eng->sync_residency_and_attach_stage(s, si);

      if (st.block_begin < st.block_end) {
        const auto& b0 = eng->blocks[st.block_begin];
        const bool has_sc0 = (b0.ffn_kind == 2u);
        const M5WideReadParamsHost wrp0{
            T, eng->dim, eng->num_residuals, has_sc0 ? 1u : 0u, eng->norm_eps,
            (eng->wide_max_forget < 0.0f) ? 1.0f : 0.0f};
        s.set_pipeline(psos.wide_read_norm);
        s.set_buffer(mk_buf(sc, L.streams), 0u);
        s.set_buffer(mk_ref(b0.attn_read_logit), 1u);
        s.set_buffer(mk_ref(b0.attn_norm), 2u);
        s.set_buffer(mk_buf(sc, L.norm1), 3u);
        s.set_buffer(has_sc0 ? mk_ref(b0.shortcut_read_logit) : mk_ref(b0.attn_read_logit), 4u);
        s.set_buffer(has_sc0 ? mk_ref(b0.shortcut_norm) : mk_ref(b0.attn_norm), 5u);
        s.set_buffer(mk_buf(sc, L.norm2), 6u);
        s.set_bytes(&wrp0, sizeof(wrp0), 7u);
        s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
        s.barrier();
      }

      for (std::uint32_t bi = st.block_begin; bi < st.block_end; ++bi) {
        // Mid-stage CB flush every 20 blocks during long-context prefill keeps each Metal CB well
        // below macOS's 5s watchdog so `session_exec` can sustain `T=1024` at 131K..262K (0-ULP!).
        if (!prof && !any_probe && T >= 512u && total_kv >= 65536u &&
            bi > st.block_begin && ((bi - st.block_begin) % 20u) == 0u) {
          s.commit_and_wait();
          s.begin();
          eng->sync_residency_and_attach_stage(s, si);
        }
        const auto& b = eng->blocks[bi];
        const bool hypic_active_here =
            eng->hypic_recording && eng->active_slot_id == eng->hypic_slot_id;
        if (!prof && !any_probe && !hypic_active_here && T < 16u &&
            b.ffn_kind == 2u && b.stream_experts_ondemand && m5_hyprex_async_mode_a_enabled()) {
          m5_hyprex_run_block_async_mode_a(
              *eng, s, psos, b, si, &eng->active_slot_id, 1u, L, T, [&](OxilCommandStream& ms) {
                if (!b.is_dsa) {
                  m5_encode_gdp_core(
                      ms, psos, *eng, b, slot.gdp_states[b.gdp_idx],
                      sc, L.norm1, sc, L.upd1, L, T, save_spec_snapshots);
                } else {
                  m5_encode_dsa_core(
                      ms, psos, *eng,
                      b.dsa_wq, b.dsa_wk, b.dsa_wv, b.dsa_wo,
                      b.has_indexer, b.use_sparse,
                      b.idx_q_ln_w, b.idx_q_ln_b, b.idx_k_ln_w, b.idx_k_ln_b,
                      b.idx_wq_b, b.idx_wk, b.idx_w_proj,
                      slot.dsa_caches[b.dsa_idx],
                      sc, L.norm1, sc, L.upd1, L, T, pos_start);
                }
              });
          m5_encode_wide_write_read_next(
              s, psos, *eng, sc, L, b.ffn_write_logit, b.ffn_ret_logit, true, T, bi, st);
          continue;
        }
        if (!prof && T <= 4u && b.ffn_kind == 2u && !b.stream_experts_ondemand &&
            !hypic_active_here) {
          if (!b.is_dsa) {
            if (b.expert_format == 2u) {
              m5_encode_gdp_and_fitq_moe_concurrent(
                  s, psos, *eng, b, slot.gdp_states[b.gdp_idx], L, T, save_spec_snapshots);
            } else {
              m5_encode_gdp_and_moe_concurrent(
                  s, psos, *eng, b, slot.gdp_states[b.gdp_idx], L, T, save_spec_snapshots);
            }
          } else {
            const M5DsaMoeConcDesc desc{
                false, b.has_indexer, b.use_sparse,
                b.dsa_wq, b.dsa_wk, b.dsa_wv, b.dsa_wo,
                b.idx_q_ln_w, b.idx_q_ln_b, b.idx_k_ln_w, b.idx_k_ln_b,
                b.idx_wq_b, b.idx_wk, b.idx_w_proj,
                slot.dsa_caches[b.dsa_idx],
                b.attn_write_logit, b.attn_ret_logit, b.ffn_read_logit, b.ffn_norm,
                b.moe_gate, b.moe_router_bias_f32, b.moe_down, b.moe_up, b.moe_latent_norm,
                b.shared_w1, b.shared_w2, b.expert_ptrs_buf, b.expert_format,
                b.fitq_w1_code, b.fitq_w2_code, b.fitq_shared_w1_isign};
            m5_encode_dsa_and_moe_concurrent(s, psos, *eng, desc, L, T, pos_start);
          }
          m5_encode_wide_write_read_next(
              s, psos, *eng, sc, L, b.ffn_write_logit, b.ffn_ret_logit, true, T, bi, st);
          continue;
        }

        if (!b.is_dsa) {
          m5_encode_gdp_core(
              s, psos, *eng, b, slot.gdp_states[b.gdp_idx],
              sc, L.norm1, sc, L.upd1, L, T, save_spec_snapshots);
          prof_sync(prof_gdp, si);
        } else {
          m5_encode_dsa_core(
              s, psos, *eng,
              b.dsa_wq, b.dsa_wk, b.dsa_wv, b.dsa_wo,
              b.has_indexer, b.use_sparse,
              b.idx_q_ln_w, b.idx_q_ln_b, b.idx_k_ln_w, b.idx_k_ln_b,
              b.idx_wq_b, b.idx_wk, b.idx_w_proj,
              slot.dsa_caches[b.dsa_idx],
              sc, L.norm1, sc, L.upd1, L, T, pos_start);
          prof_sync(prof_dsa, si);
        }

        if (b.ffn_kind == 0u) {
          m5_encode_wide_write_read_next(
              s, psos, *eng, sc, L, b.attn_write_logit, b.attn_ret_logit, false, T, bi, st);
          continue;
        }

        {
          const M5WideFusedParamsHost wfp{
              T, eng->dim, eng->num_residuals, 0u, 0u, 0u, eng->wide_max_forget, eng->norm_eps};
          s.set_pipeline(psos.wide_write_read_norm);
          s.set_buffer(mk_buf(sc, L.streams), 0u);
          s.set_buffer(mk_buf(sc, L.upd1), 1u);
          s.set_buffer(mk_buf(sc, L.upd1), 2u);
          s.set_buffer(mk_ref(b.attn_write_logit), 3u);
          s.set_buffer(mk_ref(b.attn_ret_logit), 4u);
          s.set_buffer(mk_ref(b.ffn_read_logit), 5u);
          s.set_buffer(mk_ref(b.ffn_norm), 6u);
          s.set_buffer(mk_buf(sc, L.norm1), 7u);
          s.set_buffer(mk_ref(b.ffn_read_logit), 8u);
          s.set_buffer(mk_ref(b.ffn_norm), 9u);
          s.set_buffer(mk_buf(sc, L.upd2), 10u);
          s.set_bytes(&wfp, sizeof(wfp), 11u);
          s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
          s.barrier();
        }

        if (b.ffn_kind == 1u) {
          m5_encode_linear(s, psos, sc, L.norm1, b.dense_w1, sc, L.ws1, T, true, false, eng->relu2_clamp);
          s.barrier();
          m5_encode_linear(s, psos, sc, L.ws1, b.dense_w2, sc, L.upd1, T, false, false, eng->relu2_clamp);
          s.barrier();
          prof_sync(prof_dense, si);
        } else if (!b.stream_experts_ondemand) {
          if (prof || any_probe) {
            m5_encode_moe_router_and_shared(
                s, psos, *eng,
                b.moe_gate, b.moe_router_bias_f32, b.moe_down,
                b.shared_w1, b.shared_w2,
                sc, L.norm1, sc, L.norm2, sc, L.upd2, L, T);
            if (any_probe) {
              s.commit_and_wait();
              m5_cal_record_pre_moe(b.block_idx, b.shared_w1.out_dim, *eng, L, T);
              s.begin();
              eng->sync_residency_and_attach_stage(s, si);
            } else {
              prof_sync(prof_moe_rs, si);
            }
            m5_encode_moe_routed_tail(
                s, psos, *eng,
                b.moe_up, b.moe_latent_norm,
                b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
                b.fitq_shared_w1_isign,
                sc, L.upd1, L, T);
            if (any_probe) {
              s.commit_and_wait();
              m5_cal_record_post_moe(b.block_idx, b.expert_format, *eng, L, T);
              s.begin();
              eng->sync_residency_and_attach_stage(s, si);
            } else {
              prof_sync(prof_moe_rt, si);
            }
          } else {
            m5_encode_moe_core(
                s, psos, *eng,
                b.moe_gate, b.moe_router_bias_f32,
                b.moe_down, b.moe_up, b.moe_latent_norm,
                b.shared_w1, b.shared_w2,
                b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
                b.fitq_shared_w1_isign,
                sc, L.norm1, sc, L.norm2,
                sc, L.upd1, sc, L.upd2,
                L, T);
          }
        } else {
          const bool hyprex_prefill = (T >= 16u && !save_spec_snapshots);
          m5_hyprex_run_moe_block(
              *eng, s, psos, b, si, &eng->active_slot_id, 1u, L, T, hyprex_prefill, any_probe);
        }

        m5_encode_wide_write_read_next(
            s, psos, *eng, sc, L, b.ffn_write_logit, b.ffn_ret_logit, (b.ffn_kind == 2u), T, bi, st);
      }

      if (st.includes_head) {
        if (st.block_begin == st.block_end) {
          const M5WideReadParamsHost wrp_out{
              T, eng->dim, eng->num_residuals, 0u, eng->norm_eps,
              (eng->wide_max_forget < 0.0f) ? 1.0f : 0.0f};
          s.set_pipeline(psos.wide_read_norm);
          s.set_buffer(mk_buf(sc, L.streams), 0u);
          s.set_buffer(mk_ref(eng->wide_readout_logit), 1u);
          s.set_buffer(mk_ref(eng->final_norm), 2u);
          s.set_buffer(mk_buf(sc, L.final_h), 3u);
          s.set_buffer(mk_ref(eng->wide_readout_logit), 4u);
          s.set_buffer(mk_ref(eng->final_norm), 5u);
          s.set_buffer(mk_buf(sc, L.upd2), 6u);
          s.set_bytes(&wrp_out, sizeof(wrp_out), 7u);
          s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
          s.barrier();
        }

        if (!skip_lm_head) {
          const std::size_t lm_x_off =
              score_all ? L.final_h : (L.final_h + std::size_t(T - 1u) * eng->dim * 2u);
          if (!need_logits_buf && T_lm <= 4u) {
            m5_encode_lm_head_argmax(
                s, psos, sc, lm_x_off, eng->lm_head,
                eng->argmax_v_buf, eng->argmax_i_buf, eng->argmax_out_buf, 0u,
                T_lm, eng->vocab_size);
          } else {
            m5_encode_linear(s, psos, sc, lm_x_off, eng->lm_head, eng->logits_buf, 0u, T_lm, false, true, eng->relu2_clamp);
            if (gpu_sample) {
              s.barrier();
              eng->sample_arena->reset_scratch();
              GpuSampleInputs gs_in{};
              gs_in.logits = OxilArena::wrap(
                  eng->logits_buf, 0u, std::uint64_t(T_lm) * eng->vocab_size * sizeof(float));
              gs_in.num_rows = T_lm;
              gs_in.vocab_size = eng->vocab_size;
              gs_in.logits_stride = eng->vocab_size;
              gs_in.logits_dtype = kGpuSampleDtypeF32;
              gs_in.rows = sample_rows;
              GpuSampleOutputs gs_out{
                  eng->sample_arena->shared_ref(0u, std::uint64_t(T_lm) * sizeof(std::uint32_t)),
                  eng->sample_arena->shared_ref(256u, std::uint64_t(T_lm) * sizeof(std::uint32_t))};
              sample_out->skipped_large_passes =
                  encode_gpu_sampling(s, *eng->sample_arena, 512u, gs_in, gs_out);
            } else if (!skip_argmax) {
              s.barrier();
              m5_encode_argmax(
                  s, psos, eng->logits_buf, eng->argmax_v_buf, eng->argmax_i_buf,
                  eng->argmax_out_buf, 0u, T_lm, eng->vocab_size);
            }
          }
        }
      }

      s.commit_and_wait();
      if (eng->hyprex_aux_stream) eng->hyprex_aux_stream->wait_and_check_committed();
      if (act_dir && st.includes_head) {
        m5_cal_record_final_h(*eng, L, T);
      }
      if (prof && st.includes_head) {
        const auto now = std::chrono::steady_clock::now();
        prof_head += std::chrono::duration<double, std::milli>(now - prof_t).count();
        prof_t = now;
      }
    }
    if (any_probe) m5_cal_flush_to_disk(cal_dir, act_dir, w2_dir);
    if (prof) {
      std::fprintf(stderr,
          "[M5_PROF] T=%u gdp=%.2f dsa=%.2f dense=%.2f moe_rs=%.2f moe_rt=%.2f head=%.2f sum=%.2fms\n",
          T, prof_gdp, prof_dsa, prof_dense, prof_moe_rs, prof_moe_rt, prof_head,
          prof_gdp + prof_dsa + prof_dense + prof_moe_rs + prof_moe_rt + prof_head);
    }

    if (sync_mtp_prefill && eng->mtp.enabled && !save_spec_snapshots) {
      if ((pos_start == 0u && T >= 2u) || pos_start > 0u) {
        auto* ws3_ptr = static_cast<std::uint8_t*>(sc.contents) + L.ws3;
        s.begin();
        eng->sync_residency_and_attach_mtp(s);
        if (pos_start == 0u && T >= 2u) {
          m5_fill_cpu_embeds(
              *eng, tokens.data() + 1u, T - 1u, 1u, mm_pos, mm_bf16, mm_count, 1u, ws3_ptr);
          m5_encode_mtp_layer(
              s, psos, *eng,
              sc, L.ws3,
              sc, L.final_h,
              sc, L.upd1, L, T - 1u, 0u);
        } else {
          m5_fill_cpu_embeds(
              *eng, tokens.data(), T, 0u, mm_pos, mm_bf16, mm_count, 1u, ws3_ptr);
          m5_encode_mtp_layer(
              s, psos, *eng,
              sc, L.ws3,
              sc, L.final_h_prev,
              sc, L.upd1, L, T, slot.mtp_kv_pos);
        }
        s.commit_and_wait();
      }
    }

    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    if (dbg_on) {
      auto rms_bf16 = [](const void* ptr, std::size_t n) {
        const auto* p = static_cast<const std::uint16_t*>(ptr);
        double ss = 0.0;
        std::size_t nans = 0, zeros = 0;
        for (std::size_t i = 0; i < n; ++i) {
          std::uint32_t u = std::uint32_t(p[i]) << 16u;
          float f = 0.0f;
          std::memcpy(&f, &u, 4u);
          if (!std::isfinite(f)) ++nans;
          if (f == 0.0f) ++zeros;
          ss += double(f) * double(f);
        }
        return std::make_tuple(std::sqrt(ss / std::max<std::size_t>(n, 1u)), nans, zeros);
      };
      const auto* base = static_cast<const std::uint8_t*>(sc.contents);
      auto [s_rms, s_nan, s_z] = rms_bf16(base + L.streams, eng->dim);
      auto [f_rms, f_nan, f_z] = rms_bf16(base + L.final_h, eng->dim);
      std::size_t streamed_cnt = 0u;
      for (const auto& b : eng->blocks) {
        if (b.stream_experts_ondemand) ++streamed_cnt;
      }
      std::fprintf(stderr,
          "[M5_DBG] m4=%d stages=%zu streamed=%zu T=%u wall=%.1fms streams=(rms=%.4g nan=%zu z=%zu) final_h=(rms=%.4g nan=%zu z=%zu) st0_gb=%.2f\n",
          int(eng->use_metal4), eng->stages.size(), streamed_cnt, T, wall_ms, s_rms, s_nan, s_z, f_rms, f_nan, f_z,
          (!eng->stages.empty() && eng->stages[0].res_set)
              ? double(eng->stages[0].res_set.allocatedSize) / 1e9 : 0.0);
    }

    const auto* fh_ptr = static_cast<const std::uint8_t*>(sc.contents) + L.final_h;
    const std::size_t row_bytes = std::size_t(eng->dim) * 2u;
    if (save_spec_snapshots) {
      std::memcpy(slot.last_hidden_buf.contents, fh_ptr, std::size_t(T) * row_bytes);
      slot.last_spec_len = T;
    } else {
      std::memcpy(slot.last_hidden_buf.contents, fh_ptr + std::size_t(T - 1u) * row_bytes, row_bytes);
      std::memcpy(slot.saved_hidden_buf.contents, fh_ptr + std::size_t(T - 1u) * row_bytes, row_bytes);
      slot.kv_pos = total_kv;
      if (sync_mtp_prefill && eng->mtp.enabled) {
        slot.mtp_kv_pos = (total_kv > 0u) ? (total_kv - 1u) : 0u;
      }
      slot.last_spec_len = 0u;
      slot.mtp_step0_synced = false;
      if (eng->hypic_recording && eng->active_slot_id == eng->hypic_slot_id) {
        if (eng->hypic_skip_remaining > 0u && T >= eng->hypic_skip_remaining &&
            T >= 16u && eng->gdp_hh <= 3u) {
          eng->hypic_seam_probe_captured = true;
        }
        eng->hypic_skip_remaining =
            (eng->hypic_skip_remaining > T) ? (eng->hypic_skip_remaining - T) : 0u;
      }
    }

    rust::Vec<std::uint32_t> argmax_out;
    if (!skip_lm_head) {
      bool saw_high = false;
      if (gpu_sample) {
        const auto* stoks = static_cast<const std::uint32_t*>(eng->sample_arena->shared_ptr(0u));
        const auto* saccs = static_cast<const std::uint32_t*>(eng->sample_arena->shared_ptr(256u));
        sample_out->tokens.clear();
        sample_out->accepted.clear();
        sample_out->tokens.reserve(T_lm);
        sample_out->accepted.reserve(T_lm);
        sample_out->used_metal4 = eng->stream->using_metal4();
        for (std::uint32_t i = 0u; i < T_lm; ++i) {
          sample_out->tokens.push_back(stoks[i]);
          sample_out->accepted.push_back(saccs[i]);
          if (stoks[i] >= 65536u) saw_high = true;
        }
      } else if (!skip_argmax) {
        argmax_out.reserve(T_lm);
        const auto* am = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents);
        for (std::uint32_t i = 0u; i < T_lm; ++i) {
          argmax_out.push_back(am[i]);
          if (am[i] >= 65536u) saw_high = true;
        }
      } else {
        for (std::uint32_t i = 0u; i < T; ++i) {
          if (tokens[i] >= 65536u) saw_high = true;
        }
      }
      if (saw_high) {
        eng->mtp_recent_high_tok = 8u;
      } else if (eng->mtp_recent_high_tok > 0u) {
        eng->mtp_recent_high_tok -= 1u;
      }

      if (!out_logits.empty()) {
        const auto* lg = static_cast<const float*>(eng->logits_buf.contents);
        if (copy_all_logits && out_logits.size() >= std::size_t(T_lm) * eng->vocab_size) {
          std::memcpy(out_logits.data(), lg, std::size_t(T_lm) * eng->vocab_size * sizeof(float));
        } else if (copy_last_logits && out_logits.size() >= eng->vocab_size) {
          std::memcpy(
              out_logits.data(),
              lg + std::size_t(T_lm - 1u) * eng->vocab_size,
              std::size_t(eng->vocab_size) * sizeof(float));
        }
      }
    }

    return M5StepOut{
        .argmax_tokens = std::move(argmax_out),
        .kv_pos = slot.kv_pos,
        .gpu_ms = wall_ms,
    };
  }
}

M5StepOut oxil_metal_m5_forward(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    bool copy_last_logits,
    bool copy_all_logits,
    bool save_spec_snapshots,
    bool sync_mtp_prefill,
    rust::Slice<float> out_logits) {
  return m5_forward_core(
      handle, tokens, nullptr, nullptr, 0u, 0u, copy_last_logits, copy_all_logits,
      save_spec_snapshots, sync_mtp_prefill, false, out_logits);
}

void oxil_metal_m5_forward_no_head(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    bool sync_mtp_prefill) {
  rust::Slice<float> empty_logits;
  (void)m5_forward_core(
      handle, tokens, nullptr, nullptr, 0u, 0u, false, false,
      false, sync_mtp_prefill, true, empty_logits);
}

std::uint32_t oxil_metal_m5_forward_mm(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    std::uint32_t img_token_id,
    rust::Slice<const std::uint16_t> mm_embeds_bf16,
    bool copy_last_logits,
    bool sync_mtp_prefill,
    rust::Slice<float> out_logits) {
  std::vector<std::uint32_t> mm_pos;
  for (std::size_t i = 0u; i < tokens.size(); ++i) {
    if (tokens[i] == img_token_id) {
      mm_pos.push_back(static_cast<std::uint32_t>(i));
    }
  }
  const std::size_t m = mm_pos.size();
  M5StepOut out = m5_forward_core(
      handle, tokens, m > 0u ? mm_pos.data() : nullptr,
      m > 0u ? mm_embeds_bf16.data() : nullptr, m, mm_embeds_bf16.size(),
      copy_last_logits, false, false, sync_mtp_prefill, false, out_logits);
  return out.argmax_tokens.empty() ? 0u : out.argmax_tokens.back();
}

GpuSampleEvalOut oxil_metal_m5_forward_sampled(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    bool save_spec_snapshots,
    bool sync_mtp_prefill,
    rust::Slice<const GpuSampleRowDescFfi> sample_rows) {
  const std::uint32_t expected_rows = save_spec_snapshots
      ? static_cast<std::uint32_t>(tokens.size())
      : 1u;
  if (sample_rows.size() != expected_rows) {
    throw std::runtime_error("oxil-metal m5: forward_sampled row count mismatch");
  }
  std::vector<GpuSampleRowDesc> host_rows;
  convert_m5_sample_rows(sample_rows, host_rows);
  GpuSampleEvalOut out{};
  rust::Slice<float> empty_logits;
  (void)m5_forward_core(
      handle, tokens, nullptr, nullptr, 0u, 0u, false, false,
      save_spec_snapshots, sync_mtp_prefill, false, empty_logits,
      host_rows.data(), &out);
  return out;
}

}  // namespace oxil::metal
