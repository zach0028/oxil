#include "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"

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

inline std::size_t align64_exec(std::size_t n) {
  return (n + 63u) & ~std::size_t(63u);
}

inline void m5_fill_cpu_embeds(
    const Mistral5EngineImpl& eng,
    const std::uint32_t* tokens,
    std::uint32_t T,
    void* dst_bf16) {
  const std::size_t row_b = std::size_t(eng.dim) * 2u;
  const auto* emb_base =
      static_cast<const std::uint8_t*>(eng.shards[eng.tok_emb_shard].mmap_ptr) +
      eng.tok_emb_file_off;
  auto* dst = static_cast<std::uint8_t*>(dst_bf16);
  for (std::uint32_t t = 0u; t < T; ++t) {
    const std::size_t tok = std::min<std::size_t>(tokens[t], eng.vocab_size - 1u);
    std::memcpy(dst + std::size_t(t) * row_b, emb_base + tok * row_b, row_b);
  }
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

M5StepOut oxil_metal_m5_forward(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    bool copy_last_logits,
    bool copy_all_logits,
    bool save_spec_snapshots,
    bool sync_mtp_prefill,
    rust::Slice<float> out_logits) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0u || T > 512u) {
      throw std::runtime_error("oxil-metal m5: forward token chunk must be in 1..=512");
    }
    if (save_spec_snapshots && T > 4u) {
      throw std::runtime_error("oxil-metal m5: save_spec_snapshots requires T <= 4");
    }

    auto& slot = eng->active_slot();
    const std::uint32_t pos_start = slot.kv_pos;
    const std::uint32_t total_kv = pos_start + T;
    eng->ensure_slot_kv_capacity(slot, total_kv + 4u, eng->mtp.enabled);

    M5ScratchLayout L{};
    m5_ensure_exact_scratch(*eng, T, total_kv, L);

    std::memcpy(eng->tok_id_buf.contents, tokens.data(), std::size_t(T) * sizeof(std::uint32_t));
    if (sync_mtp_prefill && eng->mtp.enabled && pos_start > 0u) {
      std::memcpy(
          static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.final_h_prev,
          slot.saved_hidden_buf.contents,
          std::size_t(eng->dim) * 2u);
    }

    // Zero-copy CPU embedding fill directly from mmap_ptr -> scratch L.streams [T, 3, D] BF16!
    // Saves 1.61 GB of GPU residency on every trunk stage (takes < 0.03 ms for T=64!).
    {
      const std::size_t row_b = std::size_t(eng->dim) * 2u;
      const auto* emb_base =
          static_cast<const std::uint8_t*>(eng->shards[eng->tok_emb_shard].mmap_ptr) +
          eng->tok_emb_file_off;
      auto* dst = static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.streams;
      for (std::uint32_t t = 0u; t < T; ++t) {
        const std::size_t tok = std::min<std::size_t>(tokens[t], eng->vocab_size - 1u);
        const auto* src_row = emb_base + tok * row_b;
        for (std::uint32_t rs = 0u; rs < eng->num_residuals; ++rs) {
          std::memcpy(dst + (std::size_t(t) * eng->num_residuals + rs) * row_b, src_row, row_b);
        }
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto& s = *eng->stream;
    const bool prof = []() {
      const char* p = std::getenv("OXIL_M5_PROFILE");
      return p && p[0] != '0' && p[0] != '\0';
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
    const bool score_all = (T <= 4u) && (save_spec_snapshots || copy_all_logits);
    const std::uint32_t T_lm = score_all ? T : 1u;

    const bool need_logits_buf =
        (copy_last_logits || copy_all_logits) && !out_logits.empty();

    for (std::size_t si = 0u; si < eng->stages.size(); ++si) {
      const auto& st = eng->stages[si];
      s.begin();
      eng->sync_residency_and_attach_stage(s, si);

      if (st.block_begin < st.block_end) {
        const auto& b0 = eng->blocks[st.block_begin];
        const bool has_sc0 = (b0.ffn_kind == 2u);
        const M5WideReadParamsHost wrp0{
            T, eng->dim, eng->num_residuals, has_sc0 ? 1u : 0u, eng->norm_eps, 0.0f};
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
        const auto& b = eng->blocks[bi];
        if (!prof && T <= 4u && !b.is_dsa && b.ffn_kind == 2u && !b.stream_experts_ondemand &&
            b.expert_format != 2u && !eng->hypic_recording) {
          m5_encode_gdp_and_moe_concurrent(
              s, psos, *eng, b, slot.gdp_states[b.gdp_idx], L, T, save_spec_snapshots);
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
          if (prof) {
            m5_encode_moe_router_and_shared(
                s, psos, *eng,
                b.moe_gate, b.moe_router_bias_f32, b.moe_down,
                b.shared_w1, b.shared_w2,
                sc, L.norm1, sc, L.norm2, sc, L.upd2, L, T);
            prof_sync(prof_moe_rs, si);
            m5_encode_moe_routed_tail(
                s, psos, *eng,
                b.moe_up, b.moe_latent_norm,
                b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
                sc, L.upd1, L, T);
            prof_sync(prof_moe_rt, si);
          } else {
            m5_encode_moe_core(
                s, psos, *eng,
                b.moe_gate, b.moe_router_bias_f32,
                b.moe_down, b.moe_up, b.moe_latent_norm,
                b.shared_w1, b.shared_w2,
                b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
                sc, L.norm1, sc, L.norm2,
                sc, L.upd1, sc, L.upd2,
                L, T);
          }
        } else {
          // On-demand expert streaming for overflow MXFP4 blocks on 64 GB Mac:
          // runs router + shared expert on GPU, stages ONLY the unique active top-10 experts (~33 MB),
          // and resumes Metal 4 execution with ZERO 29+29 GB IOGPU eviction!
          m5_encode_moe_router_and_shared(
              s, psos, *eng,
              b.moe_gate, b.moe_router_bias_f32, b.moe_down,
              b.shared_w1, b.shared_w2,
              sc, L.norm1, sc, L.norm2, sc, L.upd2, L, T);
          s.commit_and_wait();

          const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(
              static_cast<const std::uint8_t*>(sc.contents) + L.ws9);
          const std::size_t total_slots = std::size_t(T) * eng->moe_top_k;
          std::uint8_t seen[512] = {};
          std::uint32_t uniq[512];
          std::size_t u_cnt = 0u;
          for (std::size_t i = 0u; i < total_slots; ++i) {
            const std::uint32_t eid = topk_ids[i];
            if (eid < eng->moe_num_experts && !seen[eid]) {
              seen[eid] = 1u;
              uniq[u_cnt++] = eid;
            }
          }
          m5_ensure_staged_experts(*eng, u_cnt);

          struct GpuMxfp4 { std::uint64_t w1, s1, w2, s2; };
          const std::size_t w1_b = std::size_t(eng->moe_inter_dim) * (eng->moe_latent_dim / 2u);
          const std::size_t s1_b = std::size_t(eng->moe_inter_dim) * (eng->moe_latent_dim / 32u);
          const std::size_t w2_b = std::size_t(eng->moe_latent_dim) * (eng->moe_inter_dim / 2u);
          const std::size_t s2_b = std::size_t(eng->moe_latent_dim) * (eng->moe_inter_dim / 32u);
          const std::size_t o_s1 = align64_exec(w1_b);
          const std::size_t o_w2 = o_s1 + align64_exec(s1_b);
          const std::size_t o_s2 = o_w2 + align64_exec(w2_b);
          const std::size_t stride = o_s2 + align64_exec(s2_b);
          auto* dst_base = static_cast<std::uint8_t*>(eng->staged_experts_buf.contents);
          const std::uint64_t gpu_base = eng->staged_experts_buf.gpuAddress;
          auto* eptrs = static_cast<GpuMxfp4*>(eng->staged_eptrs_buf.contents);
          for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
            const std::uint32_t eid = uniq[ui];
            const auto& hloc = b.host_mxfp4_experts[eid];
            const std::size_t off = ui * stride;
            auto* dp = dst_base + off;
            std::memcpy(dp, hloc.w1, w1_b);
            std::memcpy(dp + o_s1, hloc.s1, s1_b);
            std::memcpy(dp + o_w2, hloc.w2, w2_b);
            std::memcpy(dp + o_s2, hloc.s2, s2_b);
            eptrs[eid] = GpuMxfp4{
                gpu_base + off,
                gpu_base + off + o_s1,
                gpu_base + off + o_w2,
                gpu_base + off + o_s2,
            };
          }

          s.begin();
          eng->sync_residency_and_attach_stage(s, si);
          m5_encode_moe_routed_tail(
              s, psos, *eng,
              b.moe_up, b.moe_latent_norm,
              eng->staged_eptrs_buf, 0u, -1, -1,
              sc, L.upd1, L, T);
        }

        m5_encode_wide_write_read_next(
            s, psos, *eng, sc, L, b.ffn_write_logit, b.ffn_ret_logit, (b.ffn_kind == 2u), T, bi, st);
      }

      if (st.includes_head) {
        if (st.block_begin == st.block_end) {
          const M5WideReadParamsHost wrp_out{T, eng->dim, eng->num_residuals, 0u, eng->norm_eps, 0.0f};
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

        const std::size_t lm_x_off =
            score_all ? L.final_h : (L.final_h + std::size_t(T - 1u) * eng->dim * 2u);
        if (!need_logits_buf) {
          m5_encode_lm_head_argmax(
              s, psos, sc, lm_x_off, eng->lm_head,
              eng->argmax_v_buf, eng->argmax_i_buf, eng->argmax_out_buf, 0u,
              T_lm, eng->vocab_size);
        } else {
          m5_encode_linear(s, psos, sc, lm_x_off, eng->lm_head, eng->logits_buf, 0u, T_lm, false, true, eng->relu2_clamp);
          s.barrier();
          m5_encode_argmax(
              s, psos, eng->logits_buf, eng->argmax_v_buf, eng->argmax_i_buf,
              eng->argmax_out_buf, 0u, T_lm, eng->vocab_size);
        }
      }

      s.commit_and_wait();
      if (prof && st.includes_head) {
        const auto now = std::chrono::steady_clock::now();
        prof_head += std::chrono::duration<double, std::milli>(now - prof_t).count();
        prof_t = now;
      }
    }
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
          m5_fill_cpu_embeds(*eng, tokens.data() + 1u, T - 1u, ws3_ptr);
          m5_encode_mtp_layer(
              s, psos, *eng,
              sc, L.ws3,
              sc, L.final_h,
              sc, L.upd1, L, T - 1u, 0u);
        } else {
          m5_fill_cpu_embeds(*eng, tokens.data(), T, ws3_ptr);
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

    if (const char* dbg = std::getenv("OXIL_M5_DEBUG"); dbg && dbg[0] != '0' && dbg[0] != '\0') {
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
      if (eng->hypic_recording) {
        eng->hypic_skip_remaining =
            (eng->hypic_skip_remaining > T) ? (eng->hypic_skip_remaining - T) : 0u;
      }
    }

    rust::Vec<std::uint32_t> argmax_out;
    argmax_out.reserve(T_lm);
    const auto* am = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents);
    bool saw_high = false;
    for (std::uint32_t i = 0u; i < T_lm; ++i) {
      argmax_out.push_back(am[i]);
      if (am[i] >= 65536u) saw_high = true;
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

    return M5StepOut{
        .argmax_tokens = std::move(argmax_out),
        .kv_pos = slot.kv_pos,
        .gpu_ms = wall_ms,
    };
  }
}

M5DraftOut oxil_metal_m5_mtp_draft(
    std::uint64_t handle,
    std::uint32_t first_token,
    std::uint32_t depth) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (!eng->mtp.enabled || depth == 0u) {
      return M5DraftOut{.draft_tokens = {}, .gpu_ms = 0.0};
    }
    auto& slot = eng->active_slot();
    const std::uint32_t d_clamped = std::min<std::uint32_t>(depth, eng->mtp.depth);
    eng->ensure_slot_kv_capacity(slot, slot.mtp_kv_pos + d_clamped + 4u, true);

    M5ScratchLayout L{};
    m5_ensure_exact_scratch(*eng, 1u, slot.mtp_kv_pos + d_clamped, L);

    const auto t0 = std::chrono::steady_clock::now();
    auto& s = *eng->stream;
    const auto& psos = mistral5_psos();
    id<MTLBuffer> sc = eng->scratch_buf;
    auto* ws3_ptr = static_cast<std::uint8_t*>(sc.contents) + L.ws3;

    rust::Vec<std::uint32_t> drafts;
    drafts.reserve(d_clamped);
    std::uint32_t cur_tok = first_token;

    for (std::uint32_t step = 0u; step < d_clamped; ++step) {
      m5_fill_cpu_embeds(*eng, &cur_tok, 1u, ws3_ptr);
      id<MTLBuffer> h_src = (step == 0u) ? slot.saved_hidden_buf : slot.mtp_work_hidden;
      s.begin();
      eng->sync_residency_and_attach_mtp(s);
      m5_encode_mtp_layer(
          s, psos, *eng,
          sc, L.ws3,
          h_src, 0u,
          slot.mtp_work_hidden, 0u,
          L, 1u, slot.mtp_kv_pos + step);
      if (eng->draft_lm_q3_ready) {
        struct M5LmHeadArgmaxHost { std::uint32_t T, V, K, n_blocks; };
        const M5LmHeadArgmaxHost lhp{1u, eng->vocab_size, eng->dim, 256u};
        s.set_pipeline(psos.q3_lm_head_argmax);
        s.set_buffer(mk_buf(slot.mtp_work_hidden), 0u);
        s.set_buffer(mk_buf(eng->draft_lm_q3_w), 1u);
        s.set_buffer(mk_buf(eng->draft_lm_q3_s), 2u);
        s.set_buffer(mk_buf(eng->draft_lm_q3_b), 3u);
        s.set_buffer(mk_buf(eng->argmax_v_buf), 4u);
        s.set_buffer(mk_buf(eng->argmax_i_buf), 5u);
        s.set_bytes(&lhp, sizeof(lhp), 6u);
        s.dispatch(MTLSizeMake(256u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
        s.barrier();
        struct M5ArgmaxHost { std::uint32_t T, V, n_blocks, pad0; };
        const M5ArgmaxHost ap{1u, eng->vocab_size, 256u, 0u};
        s.set_pipeline(psos.argmax_s2);
        s.set_buffer(mk_buf(eng->argmax_v_buf), 0u);
        s.set_buffer(mk_buf(eng->argmax_i_buf), 1u);
        s.set_buffer(mk_buf(eng->argmax_out_buf), 2u);
        s.set_bytes(&ap, sizeof(ap), 3u);
        s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
        s.barrier();
      } else {
        m5_encode_lm_head_argmax(
            s, psos, slot.mtp_work_hidden, 0u, eng->lm_head,
            eng->argmax_v_buf, eng->argmax_i_buf, eng->argmax_out_buf, 0u,
            1u, eng->vocab_size);
      }
      s.commit_and_wait();
      cur_tok = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents)[0];
      drafts.push_back(cur_tok);
    }

    slot.mtp_step0_synced = (d_clamped >= 1u);
    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    return M5DraftOut{
        .draft_tokens = std::move(drafts),
        .gpu_ms = wall_ms,
    };
  }
}

void oxil_metal_m5_commit_spec(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> accepted_tokens) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    auto& slot = eng->active_slot();
    const std::uint32_t k = static_cast<std::uint32_t>(accepted_tokens.size());
    if (k == 0u || k > slot.last_spec_len) {
      throw std::runtime_error("oxil-metal m5: invalid accepted_tokens count in commit_spec");
    }

    const std::size_t snap_idx = static_cast<std::size_t>(k - 1u);
    const std::size_t row_bytes = std::size_t(eng->dim) * 2u;
    const std::uint32_t start_i = (eng->mtp.enabled && slot.mtp_step0_synced) ? 1u : 0u;
    const std::uint32_t rem = (eng->mtp.enabled && k > start_i) ? (k - start_i) : 0u;

    M5ScratchLayout L{};
    if (rem > 0u) {
      m5_ensure_exact_scratch(*eng, rem, slot.mtp_kv_pos + k, L);
      m5_fill_cpu_embeds(
          *eng,
          accepted_tokens.data() + start_i,
          rem,
          static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.ws3);
      auto* h_dst = static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.final_h;
      if (start_i == 0u) {
        std::memcpy(h_dst, slot.saved_hidden_buf.contents, row_bytes);
        if (rem > 1u) {
          std::memcpy(h_dst + row_bytes, slot.last_hidden_buf.contents, std::size_t(rem - 1u) * row_bytes);
        }
      } else {
        std::memcpy(h_dst, slot.last_hidden_buf.contents, std::size_t(rem) * row_bytes);
      }
    }

    // Single GPU-only Metal 4 CB: replays all 32 GDP layers' `k` accepted tokens + copies
    // `step_conv_snap[k-1] -> conv_state` IN PARALLEL alongside MTP KV sync (ZERO 28.4 MB CPU memcpy!).
    if (!slot.gdp_states.empty() || rem > 0u) {
      auto& s = *eng->stream;
      const auto& psos = mistral5_psos();
      s.begin();
      if (eng->mtp.enabled) {
        eng->sync_residency_and_attach_mtp(s);
      } else if (!eng->stages.empty()) {
        eng->sync_residency_and_attach_stage(s, 0u);
      }
      const M5GdpCommitParamsHost gp{
          k, eng->gdp_heads, 128u, 64u, eng->gdp_hh, 1u, 0u, 0.0f, eng->norm_eps, 0u, 0u, 0u};
      s.set_pipeline(psos.gdp_commit_replay);
      for (auto& g : slot.gdp_states) {
        const std::size_t conv_off = snap_idx * g.conv_state.length;
        s.set_buffer(mk_buf(g.spec_k_buf), 0u);
        s.set_buffer(mk_buf(g.spec_v_buf), 1u);
        s.set_buffer(mk_buf(g.spec_g_buf), 2u);
        s.set_buffer(mk_buf(g.spec_beta_buf), 3u);
        s.set_buffer(mk_buf(g.ssm_state), 4u);
        s.set_buffer(mk_buf(g.step_conv_snap, conv_off), 5u);
        s.set_buffer(mk_buf(g.conv_state), 6u);
        s.set_bytes(&gp, sizeof(gp), 7u);
        s.dispatch(MTLSizeMake(4u, eng->gdp_heads, 1u), MTLSizeMake(128u, 1u, 1u));
      }
      if (rem > 0u) {
        m5_encode_mtp_layer(
            s, psos, *eng,
            eng->scratch_buf, L.ws3,
            eng->scratch_buf, L.final_h,
            slot.mtp_work_hidden, 0u,
            L, rem, slot.mtp_kv_pos + start_i);
      }
      s.commit_and_wait();
    }

    if (eng->mtp.enabled) {
      slot.mtp_kv_pos += k;
      slot.mtp_step0_synced = false;
    }

    slot.kv_pos += k;
    std::memcpy(
        slot.saved_hidden_buf.contents,
        static_cast<const std::uint8_t*>(slot.last_hidden_buf.contents) + snap_idx * row_bytes,
        row_bytes);
    slot.last_spec_len = 0u;
  }
}

void oxil_metal_m5_copy_last_hidden(std::uint64_t handle, rust::Slice<float> out_hidden) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  const auto& slot = eng->active_slot();
  const std::size_t n = std::min<std::size_t>(out_hidden.size(), eng->dim);
  const auto* src = static_cast<const std::uint16_t*>(slot.saved_hidden_buf.contents);
  for (std::size_t i = 0u; i < n; ++i) {
    const std::uint32_t u = static_cast<std::uint32_t>(src[i]) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    out_hidden[i] = f;
  }
}

bool oxil_metal_m5_selftest() {
  @autoreleasepool {
    const auto& psos = mistral5_psos();
    if (!psos.embed_init || !psos.wide_read_norm || !psos.wide_write || !psos.wide_write_read_norm ||
        !psos.rmsnorm || !psos.mtp_concat_norm || !psos.add_bf16 ||
        !psos.bf16_gemv || !psos.bf16_gemv_t4 || !psos.fp8_gemv || !psos.fp8_gemv_t4 ||
        !psos.bf16_gemm_mma || !psos.fp8_gemm_mma ||
        !psos.fp8_lm_head_argmax || !psos.bf16_lm_head_argmax ||
        !psos.quant_lm_head_q3 || !psos.q3_lm_head_argmax ||
        !psos.argmax_s1 || !psos.argmax_s2 ||
        !psos.gdp_prep || !psos.gdp_recur_h3 || !psos.gdp_commit_replay || !psos.gdp_gated_rmsnorm ||
        !psos.layernorm || !psos.dsa_idx_k_write || !psos.dsa_kv_write || !psos.dsa_idx_scores ||
        !psos.dsa_topk_select || !psos.dsa_attn_splitk || !psos.dsa_attn_reduce ||
        !psos.dsa_attn_mqa_prefill ||
        !psos.moe_router || !psos.moe_w1_mxfp4 || !psos.moe_w2_mxfp4 ||
        !psos.moe_w1_q3 || !psos.moe_w2_q3 || !psos.moe_bucket_compact ||
        !psos.moe_w1_q3_dedup || !psos.moe_w2_q3_dedup ||
        !psos.moe_w1_mxfp4_dedup || !psos.moe_w2_mxfp4_dedup ||
        !psos.moe_bucket_slots || !psos.moe_w1_mxfp4_grp || !psos.moe_w2_mxfp4_grp ||
        !psos.moe_w1_q3_grp || !psos.moe_w2_q3_grp || !psos.moe_w2_reduce) {
      return false;
    }

    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    const std::uint32_t inter = 4u, lat = 768u;
    id<MTLBuffer> x_buf = [dev newBufferWithLength:lat * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> w1_buf = [dev newBufferWithLength:inter * (lat / 2u) options:MTLResourceStorageModeShared];
    id<MTLBuffer> s1_buf = [dev newBufferWithLength:inter * (lat / 32u) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ids_buf = [dev newBufferWithLength:sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    struct GpuMxfp4 { std::uint64_t w1, s1, w2, s2; };
    id<MTLBuffer> ptrs_buf = [dev newBufferWithLength:sizeof(GpuMxfp4) options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buf = [dev newBufferWithLength:inter * 2u options:MTLResourceStorageModeShared];

    auto f2bf = [](float f) -> std::uint16_t {
      std::uint32_t u = 0u;
      std::memcpy(&u, &f, 4u);
      return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
    };
    auto bf2f = [](std::uint16_t h) -> float {
      std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
      float f = 0.0f;
      std::memcpy(&f, &u, 4u);
      return f;
    };

    auto* x_p = static_cast<std::uint16_t*>(x_buf.contents);
    for (std::uint32_t i = 0u; i < lat; ++i) x_p[i] = f2bf(0.01f * static_cast<float>((i % 7u) + 1u));
    std::memset(w1_buf.contents, 0x32, inter * (lat / 2u));
    std::memset(s1_buf.contents, 127, inter * (lat / 32u));
    static_cast<std::uint32_t*>(ids_buf.contents)[0] = 0u;
    *static_cast<GpuMxfp4*>(ptrs_buf.contents) = GpuMxfp4{w1_buf.gpuAddress, s1_buf.gpuAddress, 0u, 0u};

    const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
    OxilCommandStream stream(prefer_m4, false);
    stream.begin();
#if OXIL_HAS_METAL32_SDK
    id<MTLResidencySet> rset = nil;
    if (@available(macOS 15.0, *)) {
      if (ctx.caps().has_residency_set) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 16;
        NSError* err = nil;
        rset = [dev newResidencySetWithDescriptor:desc error:&err];
        if (rset) {
          [rset addAllocation:x_buf];
          [rset addAllocation:w1_buf];
          [rset addAllocation:s1_buf];
          [rset addAllocation:ids_buf];
          [rset addAllocation:ptrs_buf];
          [rset addAllocation:out_buf];
          stream.add_internal_residency(rset);
          [rset commit];
          stream.use_residency_set(rset);
        }
      }
    }
#endif
    const M5MoeParamsHost mp{1u, 1u, lat, inter, 16.0f, 1.0f / 16.0f, 0u, 0u};
    stream.set_pipeline(psos.moe_w1_mxfp4);
    stream.set_buffer(mk_buf(x_buf), 0u);
    stream.set_buffer(mk_buf(ids_buf), 1u);
    stream.set_buffer(mk_buf(ptrs_buf), 2u);
    stream.set_buffer(mk_buf(out_buf), 3u);
    stream.set_bytes(&mp, sizeof(mp), 4u);
    stream.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (rset) { [rset removeAllAllocations]; [rset commit]; }
    }
#endif

    double dot = 0.0;
    for (std::uint32_t i = 0u; i < lat; ++i) {
      const float xv = bf2f(x_p[i]);
      const float wv = ((i & 1u) == 0u) ? 1.0f : 1.5f;
      dot += double(xv) * double(wv);
    }
    const float c = bf2f(f2bf(16.0f * std::tanh(static_cast<float>(dot) / 16.0f)));
    const float expected = (c > 0.0f) ? (c * c) : 0.0f;
    const float got = bf2f(static_cast<const std::uint16_t*>(out_buf.contents)[0]);
    return std::fabs(got - expected) <= std::max(1.0f, expected * 0.01f);
  }
}

}  // namespace oxil::metal
