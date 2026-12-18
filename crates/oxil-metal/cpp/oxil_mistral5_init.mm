#include "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace oxil::metal {

namespace {

constexpr std::size_t kWinBytes = 128ULL << 20;

std::mutex g_m5_engines_mu;
std::unordered_map<std::uint64_t, std::unique_ptr<Mistral5EngineImpl>> g_m5_engines;
std::uint64_t g_m5_next_handle = 1u;

inline std::size_t align_page(std::size_t n) {
  constexpr std::size_t kPage = 16384u;
  return (n + kPage - 1u) & ~(kPage - 1u);
}

}  // namespace

Mistral5EngineImpl::~Mistral5EngineImpl() {
  @autoreleasepool {
    stream.reset();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      for (auto& st : stages) {
        if (st.res_set) {
          [st.res_set removeAllAllocations];
          [st.res_set commit];
          st.res_set = nil;
        }
      }
      if (mtp_res_set) {
        [mtp_res_set removeAllAllocations];
        [mtp_res_set commit];
        mtp_res_set = nil;
      }
    }
#endif
    stages.clear();
    blocks.clear();
    mtp = M5GpuMtp{};
    lm_head = M5GpuLinear{};
    wide_readout_logit = M5BufRef{};
    final_norm = M5BufRef{};
    mtp_weight_bufs.clear();
    gdp_states.clear();
    dsa_caches.clear();
    mtp_dsa_cache.kv_buf = nil;
    mtp_dsa_cache.idx_k_buf = nil;
    active_small_slab = nil;
    staged_experts_buf = nil;
    staged_eptrs_buf = nil;
    owned_weight_bufs.clear();
    for (auto& sh : shards) {
      sh.windows.clear();
      sh.straddle_bufs.clear();
      if (sh.mmap_ptr && sh.mmap_ptr != MAP_FAILED) {
        ::munmap(sh.mmap_ptr, sh.mmap_len);
        sh.mmap_ptr = nullptr;
      }
    }
    shards.clear();
  }
}

void Mistral5EngineImpl::ensure_kv_capacity(std::uint32_t needed_pos, bool include_mtp) {
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t row_bytes = (kv_mode == 0u) ? 528u : 288u;
  bool any_grow = false;
  for (const auto& c : dsa_caches) {
    if (c.cap < needed_pos) { any_grow = true; break; }
  }
  if (!any_grow && include_mtp && mtp.enabled && mtp_dsa_cache.cap < needed_pos) {
    any_grow = true;
  }
  if (!any_grow) return;
#if OXIL_HAS_METAL32_SDK
  // Drop old residency references before reallocating KV buffers so old slabs free immediately.
  if (@available(macOS 15.0, *)) {
    for (auto& st : stages) {
      if (st.res_set) [st.res_set removeAllAllocations];
    }
    if (mtp_res_set) [mtp_res_set removeAllAllocations];
    engine_res_dirty = true;
  }
#endif
  auto grow_one = [&](M5DsaLayerCache& c) {
    if (c.cap >= needed_pos) return;
    std::uint32_t new_cap = (c.cap == 0u) ? 4096u : c.cap;
    while (new_cap < needed_pos) {
      new_cap = (new_cap < 65536u) ? (new_cap * 2u) : (new_cap + 65536u);
    }
    id<MTLBuffer> n_kv = [dev newBufferWithLength:std::size_t(new_cap) * row_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> n_ik = [dev newBufferWithLength:std::size_t(new_cap) * 132u
                                          options:MTLResourceStorageModeShared];
    if (!n_kv || !n_ik) {
      throw std::runtime_error("oxil-metal m5: DSA KV cache allocation failed");
    }
    if (c.kv_buf && c.cap > 0u) {
      const std::size_t copy_rows = std::min<std::size_t>(c.cap, needed_pos);
      std::memcpy(n_kv.contents, c.kv_buf.contents, copy_rows * row_bytes);
      std::memcpy(n_ik.contents, c.idx_k_buf.contents, copy_rows * 132u);
    }
    c.kv_buf = n_kv;
    c.idx_k_buf = n_ik;
    c.cap = new_cap;
  };
  for (auto& c : dsa_caches) grow_one(c);
  if (include_mtp && mtp.enabled) grow_one(mtp_dsa_cache);
}

void Mistral5EngineImpl::ensure_scratch(std::uint32_t T, std::uint32_t total_kv) {
  M5ScratchLayout dummy{};
  m5_ensure_exact_scratch(*this, T, total_kv, dummy);
}

Mistral5EngineImpl* lookup_m5_engine(std::uint64_t handle) {
  std::lock_guard<std::mutex> lk(g_m5_engines_mu);
  auto it = g_m5_engines.find(handle);
  if (it == g_m5_engines.end()) {
    throw std::runtime_error("oxil-metal m5: invalid engine handle");
  }
  return it->second.get();
}

std::uint64_t oxil_metal_m5_create(const M5EngineInitDesc& init) {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    (void)mistral5_psos();

    auto eng = std::make_unique<Mistral5EngineImpl>();
    if (init.dim == 0u || init.vocab_size == 0u || init.num_residuals == 0u ||
        init.num_residuals > 4u || init.moe_num_experts > 512u || init.moe_top_k > 16u) {
      throw std::runtime_error("oxil-metal m5: unsupported model dimensions in init descriptor");
    }
    eng->dim = init.dim;
    eng->hidden_dim = init.hidden_dim;
    eng->vocab_size = init.vocab_size;
    eng->n_heads = init.n_heads;
    eng->head_dim = init.head_dim;
    eng->num_residuals = init.num_residuals;
    eng->gdp_heads = init.gdp_heads;
    eng->gdp_hh = init.gdp_num_householder;
    eng->dsa_topk = init.dsa_topk;
    eng->dsa_idx_heads = init.dsa_idx_heads;
    eng->dsa_idx_dim = init.dsa_idx_dim;
    eng->moe_num_experts = init.moe_num_experts;
    eng->moe_top_k = init.moe_top_k;
    eng->moe_latent_dim = init.moe_latent_dim;
    eng->moe_inter_dim = init.moe_inter_dim;
    eng->kv_mode = init.kv_mode;
    eng->has_gdp_lower_bound = init.has_gdp_lower_bound;
    eng->gdp_lower_bound = init.gdp_lower_bound;
    eng->moe_bias_on_score = init.moe_bias_on_score;
    eng->norm_eps = init.norm_eps;
    eng->dsa_ln_eps = init.dsa_ln_eps;
    eng->relu2_clamp = init.relu2_clamp;
    eng->wide_max_forget = init.wide_max_forget;
    eng->moe_routed_scale = init.moe_routed_scale;

    eng->shards.reserve(init.shard_paths.size());
    for (const auto& sp : init.shard_paths) {
      std::string path(sp.data(), sp.size());
      int fd = ::open(path.c_str(), O_RDONLY);
      if (fd < 0) throw std::runtime_error("oxil-metal m5: open shard failed: " + path);
      struct stat st{};
      if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("oxil-metal m5: fstat shard failed: " + path);
      }
      const std::size_t aligned = align_page(static_cast<std::size_t>(st.st_size));
      void* ptr = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
      ::close(fd);
      if (ptr == MAP_FAILED) {
        throw std::runtime_error("oxil-metal m5: mmap shard failed: " + path);
      }
      M5MappedShard sh;
      sh.mmap_ptr = ptr;
      sh.mmap_len = aligned;
      for (std::size_t w0 = 0u; w0 < aligned; w0 += kWinBytes) {
        const std::size_t w1 = std::min<std::size_t>(aligned, w0 + kWinBytes);
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:static_cast<std::uint8_t*>(ptr) + w0
                                                   length:(w1 - w0)
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        if (!buf) {
          sh.windows.clear();
          ::munmap(ptr, aligned);
          throw std::runtime_error("oxil-metal m5: window newBufferWithBytesNoCopy failed: " + path);
        }
        sh.windows.push_back(M5MappedWindow{w0, w1, buf, buf.gpuAddress});
      }
      eng->mapped_shard_bytes += aligned;
      eng->shards.push_back(std::move(sh));
    }

    const bool q_fp8 = init.quantize_trunk_fp8;
    // ALL embedding lookups (trunk + MTP) run zero-copy on CPU directly from mmap_ptr.
    // Saves 1.61 GB of GPU residency across both trunk and MTP residency sets!
    if (init.tok_embeddings.shard_idx >= eng->shards.size()) {
      throw std::runtime_error("oxil-metal m5: tok_embeddings shard_idx out of range");
    }
    eng->tok_emb_shard = init.tok_embeddings.shard_idx;
    eng->tok_emb_file_off = static_cast<std::size_t>(init.tok_embeddings.byte_offset);
    const std::size_t emb_bytes = std::size_t(eng->vocab_size) * eng->dim * 2u;
    if (eng->tok_emb_file_off + emb_bytes > eng->shards[eng->tok_emb_shard].mmap_len) {
      throw std::runtime_error("oxil-metal m5: tok_embeddings range exceeds mapped shard");
    }
    std::vector<id<MTLBuffer>> head_bufs;
    eng->wide_readout_logit = m5_resolve_buf_ref(
        *eng, dev, init.wide_readout_logit, eng->num_residuals * 2u, head_bufs);
    eng->final_norm = m5_resolve_buf_ref(*eng, dev, init.final_norm, eng->dim * 2u, head_bufs);
    eng->lm_head = m5_resolve_linear(*eng, dev, init.lm_head, false, head_bufs);

    std::uint32_t gdp_cnt = 0u, dsa_cnt = 0u;
    eng->blocks.reserve(init.blocks.size());
    std::vector<std::vector<id<MTLBuffer>>> dense_block_bufs;
    std::vector<std::vector<id<MTLBuffer>>> expert_block_bufs;
    dense_block_bufs.reserve(init.blocks.size());
    expert_block_bufs.reserve(init.blocks.size());

    for (const auto& bd : init.blocks) {
      std::vector<id<MTLBuffer>> bbufs;
      std::vector<id<MTLBuffer>> ebufs;
      M5GpuBlock gb;
      gb.block_idx = bd.block_idx;
      gb.is_dsa = bd.is_dsa;
      gb.ffn_kind = bd.ffn_kind;
      gb.use_sparse = bd.use_sparse;
      gb.has_indexer = bd.has_indexer;
      gb.attn_read_logit = m5_resolve_buf_ref(*eng, dev, bd.attn_read_logit, eng->num_residuals * 2u, bbufs);
      gb.attn_write_logit = m5_resolve_buf_ref(*eng, dev, bd.attn_write_logit, eng->num_residuals * 2u, bbufs);
      gb.attn_ret_logit = m5_resolve_buf_ref(*eng, dev, bd.attn_ret_logit, eng->num_residuals * 2u, bbufs);
      gb.attn_norm = m5_resolve_buf_ref(*eng, dev, bd.attn_norm, eng->dim * 2u, bbufs);

      if (!bd.is_dsa) {
        gb.gdp_idx = gdp_cnt++;
        gb.gdp_wq = m5_resolve_linear(*eng, dev, bd.gdp_wq, false, bbufs);
        gb.gdp_wk = m5_resolve_linear(*eng, dev, bd.gdp_wk, false, bbufs);
        gb.gdp_wv = m5_resolve_linear(*eng, dev, bd.gdp_wv, false, bbufs);
        gb.gdp_wo_gate = m5_resolve_linear(*eng, dev, bd.gdp_wo_gate, false, bbufs);
        gb.gdp_w_decay = m5_resolve_linear(*eng, dev, bd.gdp_w_decay, false, bbufs);
        gb.gdp_w_beta = m5_resolve_linear(*eng, dev, bd.gdp_w_beta, false, bbufs);
        gb.gdp_wo = m5_resolve_linear(*eng, dev, bd.gdp_wo, false, bbufs);
        gb.gdp_q_conv = m5_resolve_buf_ref(*eng, dev, bd.gdp_q_conv, eng->gdp_heads * 128u * 4u * 2u, bbufs);
        gb.gdp_k_conv = m5_resolve_buf_ref(*eng, dev, bd.gdp_k_conv, eng->gdp_heads * eng->gdp_hh * 128u * 4u * 2u, bbufs);
        gb.gdp_v_conv = m5_resolve_buf_ref(*eng, dev, bd.gdp_v_conv, eng->gdp_heads * eng->gdp_hh * 64u * 4u * 2u, bbufs);
        gb.gdp_a_log = m5_resolve_buf_ref(*eng, dev, bd.gdp_a_log, eng->gdp_heads * 2u, bbufs);
        gb.gdp_dt_bias = m5_resolve_buf_ref(*eng, dev, bd.gdp_dt_bias, eng->gdp_heads * 2u, bbufs);
        gb.gdp_o_norm = m5_resolve_buf_ref(*eng, dev, bd.gdp_o_norm, eng->gdp_heads * 64u * 2u, bbufs);
      } else {
        gb.dsa_idx = dsa_cnt++;
        gb.dsa_wq = m5_resolve_linear(*eng, dev, bd.dsa_wq, q_fp8, bbufs);
        gb.dsa_wk = m5_resolve_linear(*eng, dev, bd.dsa_wk, q_fp8, bbufs);
        gb.dsa_wv = m5_resolve_linear(*eng, dev, bd.dsa_wv, q_fp8, bbufs);
        gb.dsa_wo = m5_resolve_linear(*eng, dev, bd.dsa_wo, q_fp8, bbufs);
        if (bd.has_indexer) {
          gb.idx_q_ln_w = m5_resolve_buf_ref(*eng, dev, bd.idx_q_ln_w, eng->dim * 2u, bbufs);
          gb.idx_q_ln_b = m5_resolve_buf_ref(*eng, dev, bd.idx_q_ln_b, eng->dim * 2u, bbufs);
          gb.idx_k_ln_w = m5_resolve_buf_ref(*eng, dev, bd.idx_k_ln_w, eng->dsa_idx_dim * 2u, bbufs);
          gb.idx_k_ln_b = m5_resolve_buf_ref(*eng, dev, bd.idx_k_ln_b, eng->dsa_idx_dim * 2u, bbufs);
          gb.idx_wq_b = m5_resolve_linear(*eng, dev, bd.idx_wq_b, q_fp8, bbufs);
          gb.idx_wk = m5_resolve_linear(*eng, dev, bd.idx_wk, false, bbufs);
          gb.idx_w_proj = m5_resolve_linear(*eng, dev, bd.idx_w_proj, false, bbufs);
        }
      }

      if (bd.ffn_kind != 0u) {
        gb.ffn_read_logit = m5_resolve_buf_ref(*eng, dev, bd.ffn_read_logit, eng->num_residuals * 2u, bbufs);
        gb.ffn_write_logit = m5_resolve_buf_ref(*eng, dev, bd.ffn_write_logit, eng->num_residuals * 2u, bbufs);
        gb.ffn_ret_logit = m5_resolve_buf_ref(*eng, dev, bd.ffn_ret_logit, eng->num_residuals * 2u, bbufs);
        gb.ffn_norm = m5_resolve_buf_ref(*eng, dev, bd.ffn_norm, eng->dim * 2u, bbufs);
        if (bd.ffn_kind == 1u) {
          gb.dense_w1 = m5_resolve_linear(*eng, dev, bd.dense_w1, q_fp8, bbufs);
          gb.dense_w2 = m5_resolve_linear(*eng, dev, bd.dense_w2, q_fp8, bbufs);
        } else {
          gb.shortcut_read_logit = m5_resolve_buf_ref(*eng, dev, bd.shortcut_read_logit, eng->num_residuals * 2u, bbufs);
          gb.shortcut_norm = m5_resolve_buf_ref(*eng, dev, bd.shortcut_norm, eng->dim * 2u, bbufs);
          gb.moe_gate = m5_resolve_linear(*eng, dev, bd.moe_gate, false, bbufs);
          gb.moe_router_bias_f32 = m5_build_router_bias_f32(*eng, dev, bd.moe_router_bias, eng->moe_num_experts, bbufs);
          gb.moe_down = m5_resolve_linear(*eng, dev, bd.moe_down, false, bbufs);
          gb.moe_up = m5_resolve_linear(*eng, dev, bd.moe_up, false, bbufs);
          gb.moe_latent_norm = m5_resolve_buf_ref(*eng, dev, bd.moe_latent_norm, eng->moe_latent_dim * 2u, bbufs);
          gb.shared_w1 = m5_resolve_linear(*eng, dev, bd.shared_w1, q_fp8, bbufs);
          gb.shared_w2 = m5_resolve_linear(*eng, dev, bd.shared_w2, q_fp8, bbufs);
          gb.expert_format = bd.expert_format;
          if (bd.expert_format == 2u) {
            gb.expert_ptrs_buf = m5_build_fitq_expert_ptrs_buf(
                *eng, dev, bd.fitq_experts, ebufs, gb.fitq_w1_code, gb.fitq_w2_code);
          } else {
            gb.expert_ptrs_buf = m5_build_expert_ptrs_buf(
                *eng, dev, bd.experts, bd.expert_format == 1u, ebufs);
          }
          eng->owned_weight_bufs.push_back(gb.expert_ptrs_buf);
          if (bd.expert_format == 0u) {
            gb.host_mxfp4_experts.reserve(bd.experts.size());
            for (const auto& ex : bd.experts) {
              gb.host_mxfp4_experts.push_back(M5HostExpertLoc{
                  static_cast<const std::uint8_t*>(eng->shards[ex.w1_shard].mmap_ptr) + ex.w1_off,
                  static_cast<const std::uint8_t*>(eng->shards[ex.s1_shard].mmap_ptr) + ex.s1_off,
                  static_cast<const std::uint8_t*>(eng->shards[ex.w2_shard].mmap_ptr) + ex.w2_off,
                  static_cast<const std::uint8_t*>(eng->shards[ex.s2_shard].mmap_ptr) + ex.s2_off,
              });
            }
          }
        }
      }
      m5_dedup_bufs(bbufs);
      m5_dedup_bufs(ebufs);
      dense_block_bufs.push_back(std::move(bbufs));
      expert_block_bufs.push_back(std::move(ebufs));
      eng->blocks.push_back(std::move(gb));
    }

    if (init.mtp.enabled) {
      auto& m = eng->mtp;
      auto& mb = eng->mtp_weight_bufs;
      m.enabled = true;
      m.depth = init.mtp.depth;
      m.is_moe = init.mtp.is_moe;
      m.shortcut_moe = init.mtp.shortcut_moe;
      m.norm_e = m5_resolve_buf_ref(*eng, dev, init.mtp.norm_e, eng->dim * 2u, mb);
      m.norm_h = m5_resolve_buf_ref(*eng, dev, init.mtp.norm_h, eng->dim * 2u, mb);
      m.final_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.final_norm, eng->dim * 2u, mb);
      m.input_proj = m5_resolve_linear(*eng, dev, init.mtp.input_proj, q_fp8, mb);
      m.attn_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.attn_norm, eng->dim * 2u, mb);
      m.ffn_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.ffn_norm, eng->dim * 2u, mb);
      m.dsa_wq = m5_resolve_linear(*eng, dev, init.mtp.dsa_wq, q_fp8, mb);
      m.dsa_wk = m5_resolve_linear(*eng, dev, init.mtp.dsa_wk, q_fp8, mb);
      m.dsa_wv = m5_resolve_linear(*eng, dev, init.mtp.dsa_wv, q_fp8, mb);
      m.dsa_wo = m5_resolve_linear(*eng, dev, init.mtp.dsa_wo, q_fp8, mb);
      m.idx_q_ln_w = m5_resolve_buf_ref(*eng, dev, init.mtp.idx_q_ln_w, eng->dim * 2u, mb);
      m.idx_q_ln_b = m5_resolve_buf_ref(*eng, dev, init.mtp.idx_q_ln_b, eng->dim * 2u, mb);
      m.idx_k_ln_w = m5_resolve_buf_ref(*eng, dev, init.mtp.idx_k_ln_w, eng->dsa_idx_dim * 2u, mb);
      m.idx_k_ln_b = m5_resolve_buf_ref(*eng, dev, init.mtp.idx_k_ln_b, eng->dsa_idx_dim * 2u, mb);
      m.idx_wq_b = m5_resolve_linear(*eng, dev, init.mtp.idx_wq_b, q_fp8, mb);
      m.idx_wk = m5_resolve_linear(*eng, dev, init.mtp.idx_wk, false, mb);
      m.idx_w_proj = m5_resolve_linear(*eng, dev, init.mtp.idx_w_proj, false, mb);
      m.shortcut_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.shortcut_norm, eng->dim * 2u, mb);
      m.moe_gate = m5_resolve_linear(*eng, dev, init.mtp.moe_gate, false, mb);
      m.moe_router_bias_f32 = m5_build_router_bias_f32(*eng, dev, init.mtp.moe_router_bias, eng->moe_num_experts, mb);
      m.moe_down = m5_resolve_linear(*eng, dev, init.mtp.moe_down, false, mb);
      m.moe_up = m5_resolve_linear(*eng, dev, init.mtp.moe_up, false, mb);
      m.moe_latent_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.moe_latent_norm, eng->moe_latent_dim * 2u, mb);
      m.shared_w1 = m5_resolve_linear(*eng, dev, init.mtp.shared_w1, q_fp8, mb);
      m.shared_w2 = m5_resolve_linear(*eng, dev, init.mtp.shared_w2, q_fp8, mb);
      m.expert_format = init.mtp.expert_format;
      if (init.mtp.expert_format == 2u) {
        m.expert_ptrs_buf = m5_build_fitq_expert_ptrs_buf(
            *eng, dev, init.mtp.fitq_experts, mb, m.fitq_w1_code, m.fitq_w2_code);
      } else {
        m.expert_ptrs_buf = m5_build_expert_ptrs_buf(
            *eng, dev, init.mtp.experts, init.mtp.expert_format == 1u, mb);
      }
      eng->owned_weight_bufs.push_back(m.expert_ptrs_buf);
      m5_dedup_bufs(mb);
    }

    m5_build_stages(*eng, dense_block_bufs, expert_block_bufs, head_bufs);

    const std::size_t conv_bytes =
        std::size_t(3u) * (eng->gdp_heads * 128u + eng->gdp_heads * eng->gdp_hh * 192u) * 2u;
    const std::size_t ssm_bytes = std::size_t(eng->gdp_heads) * 64u * 128u * sizeof(float);
    const std::size_t spec_k_bytes = std::size_t(4u) * eng->gdp_heads * eng->gdp_hh * 128u * 2u;
    const std::size_t spec_v_bytes = std::size_t(4u) * eng->gdp_heads * eng->gdp_hh * 64u * 2u;
    const std::size_t spec_g_bytes = std::size_t(4u) * eng->gdp_heads * sizeof(float);
    const std::size_t spec_b_bytes = std::size_t(4u) * eng->gdp_heads * eng->gdp_hh * sizeof(float);
    eng->gdp_states.resize(gdp_cnt);
    for (auto& gs : eng->gdp_states) {
      gs.conv_state = [dev newBufferWithLength:conv_bytes options:MTLResourceStorageModeShared];
      gs.ssm_state = [dev newBufferWithLength:ssm_bytes options:MTLResourceStorageModeShared];
      gs.step_conv_snap = [dev newBufferWithLength:conv_bytes * 4u options:MTLResourceStorageModeShared];
      gs.spec_k_buf = [dev newBufferWithLength:spec_k_bytes options:MTLResourceStorageModeShared];
      gs.spec_v_buf = [dev newBufferWithLength:spec_v_bytes options:MTLResourceStorageModeShared];
      gs.spec_g_buf = [dev newBufferWithLength:spec_g_bytes options:MTLResourceStorageModeShared];
      gs.spec_beta_buf = [dev newBufferWithLength:spec_b_bytes options:MTLResourceStorageModeShared];
      std::memset(gs.conv_state.contents, 0, conv_bytes);
      std::memset(gs.ssm_state.contents, 0, ssm_bytes);
    }
    eng->dsa_caches.resize(dsa_cnt);
    eng->ensure_kv_capacity(4096u, eng->mtp.enabled);

    eng->last_hidden_buf = [dev newBufferWithLength:std::size_t(4u) * eng->dim * 2u options:MTLResourceStorageModeShared];
    eng->saved_hidden_buf = [dev newBufferWithLength:std::size_t(eng->dim) * 2u options:MTLResourceStorageModeShared];
    // Sized for up to 4 tokens so `commit_spec` (rem <= 4) never writes past buffer end.
    eng->mtp_work_hidden = [dev newBufferWithLength:std::size_t(4u) * eng->dim * 2u options:MTLResourceStorageModeShared];
    std::memset(eng->saved_hidden_buf.contents, 0, eng->saved_hidden_buf.length);
    eng->tok_id_buf = [dev newBufferWithLength:512u * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    eng->logits_buf = [dev newBufferWithLength:std::size_t(4u) * eng->vocab_size * sizeof(float) options:MTLResourceStorageModeShared];
    const std::size_t argmax_blocks =
        std::max<std::size_t>(256u, (std::size_t(eng->vocab_size) + 1023u) / 1024u);
    eng->argmax_v_buf = [dev newBufferWithLength:4u * argmax_blocks * sizeof(float) options:MTLResourceStorageModeShared];
    eng->argmax_i_buf = [dev newBufferWithLength:4u * argmax_blocks * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    eng->argmax_out_buf = [dev newBufferWithLength:4u * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    eng->ensure_scratch(4u, 4096u);

    const char* force_m3 = std::getenv("OXIL_M5_FORCE_METAL3");
    const bool prefer_m4 =
        (!force_m3 || force_m3[0] == '0' || force_m3[0] == '\0') &&
        ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
    eng->stream = std::make_unique<OxilCommandStream>(prefer_m4, /*attach_weights=*/false);
    eng->use_metal4 = eng->stream->using_metal4();

    // Build lossless Q3 full-vocab `lm_head` draft shadow (~336 MiB, ~4 ms on GPU at boot)
    // attached ONLY to `mtp_res_set` -> cuts 3x MTP draft lm_head traffic 2.5x with 0 drop in `al`!
    const char* no_q3_draft = std::getenv("OXIL_M5_NO_Q3_DRAFT_HEAD");
    const bool build_q3_draft =
        (!no_q3_draft || no_q3_draft[0] == '0' || no_q3_draft[0] == '\0') &&
        eng->mtp.enabled && eng->lm_head.w_buf && (eng->dim % 64u) == 0u &&
        eng->vocab_size >= 65536u &&
        ctx.caps().recommended_working_set_bytes >= (36ULL << 30);
    if (build_q3_draft) {
      const std::size_t n_groups = eng->dim / 64u;
      const std::size_t n_halves = eng->dim / 32u;
      const std::size_t q_bytes = std::size_t(eng->vocab_size) * n_halves * 3u * sizeof(std::uint32_t);
      const std::size_t sb_bytes = std::size_t(eng->vocab_size) * n_groups * sizeof(std::uint16_t);
      id<MTLBuffer> wq = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> ws = [dev newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> wb = [dev newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
      if (wq && ws && wb) {
        const auto& psos = mistral5_psos();
        auto& s = *eng->stream;
        s.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> tmp_rset = nil;
        if (@available(macOS 15.0, *)) {
          if (ctx.caps().has_residency_set) {
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = 16;
            NSError* rerr = nil;
            tmp_rset = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (tmp_rset) {
              [tmp_rset addAllocation:eng->lm_head.w_buf];
              if (eng->lm_head.s_buf) [tmp_rset addAllocation:eng->lm_head.s_buf];
              [tmp_rset addAllocation:wq];
              [tmp_rset addAllocation:ws];
              [tmp_rset addAllocation:wb];
              s.add_internal_residency(tmp_rset);
              [tmp_rset commit];
              s.use_residency_set(tmp_rset);
            }
          }
        }
#endif
        struct M5LmHeadQuantParamsHost { std::uint32_t V, K, is_fp8, pad0; };
        const M5LmHeadQuantParamsHost qp{
            eng->vocab_size, eng->dim, std::uint32_t(eng->lm_head.is_fp8), 0u};
        auto mk_b = [](id<MTLBuffer> b, std::size_t off = 0u) {
          return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
        };
        s.set_pipeline(psos.quant_lm_head_q3);
        s.set_buffer(mk_b(eng->lm_head.w_buf, eng->lm_head.w_off), 0u);
        s.set_buffer(
            eng->lm_head.s_buf ? mk_b(eng->lm_head.s_buf, eng->lm_head.s_off)
                               : mk_b(eng->lm_head.w_buf, eng->lm_head.w_off),
            1u);
        s.set_buffer(mk_b(wq), 2u);
        s.set_buffer(mk_b(ws), 3u);
        s.set_buffer(mk_b(wb), 4u);
        s.set_bytes(&qp, sizeof(qp), 5u);
        s.dispatch(MTLSizeMake((eng->vocab_size + 3u) / 4u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
        s.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        if (@available(macOS 15.0, *)) {
          if (tmp_rset) { [tmp_rset removeAllAllocations]; [tmp_rset commit]; }
        }
#endif
        eng->draft_lm_q3_w = wq;
        eng->draft_lm_q3_s = ws;
        eng->draft_lm_q3_b = wb;
        eng->draft_lm_q3_ready = true;
        eng->owned_weight_bytes += q_bytes + 2u * sb_bytes;
        eng->mtp_weight_bufs.push_back(wq);
        eng->mtp_weight_bufs.push_back(ws);
        eng->mtp_weight_bufs.push_back(wb);
        m5_dedup_bufs(eng->mtp_weight_bufs);
      }
    }
    if (eng->mtp.enabled && !eng->draft_lm_q3_ready) {
      eng->mtp_weight_bufs.insert(eng->mtp_weight_bufs.end(), head_bufs.begin(), head_bufs.end());
      m5_dedup_bufs(eng->mtp_weight_bufs);
    }

    std::lock_guard<std::mutex> lk(g_m5_engines_mu);
    const std::uint64_t h = g_m5_next_handle++;
    g_m5_engines.emplace(h, std::move(eng));
    return h;
  }
}

void oxil_metal_m5_destroy(std::uint64_t handle) {
  std::unique_ptr<Mistral5EngineImpl> doomed;
  {
    std::lock_guard<std::mutex> lk(g_m5_engines_mu);
    auto it = g_m5_engines.find(handle);
    if (it != g_m5_engines.end()) {
      doomed = std::move(it->second);
      g_m5_engines.erase(it);
    }
  }
}

void oxil_metal_m5_reset_cache(std::uint64_t handle) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  eng->kv_pos = 0u;
  eng->mtp_kv_pos = 0u;
  eng->last_spec_len = 0u;
  eng->mtp_step0_synced = false;
  eng->mtp_recent_high_tok = 0u;
  for (auto& gs : eng->gdp_states) {
    std::memset(gs.conv_state.contents, 0, gs.conv_state.length);
    std::memset(gs.ssm_state.contents, 0, gs.ssm_state.length);
  }
}

M5MemStats oxil_metal_m5_mem_stats(std::uint64_t handle) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  std::uint64_t kv_bytes = 0u;
  for (const auto& c : eng->dsa_caches) {
    kv_bytes += static_cast<std::uint64_t>(c.kv_buf.length + c.idx_k_buf.length);
  }
  if (eng->mtp.enabled && eng->mtp_dsa_cache.kv_buf) {
    kv_bytes += static_cast<std::uint64_t>(
        eng->mtp_dsa_cache.kv_buf.length + eng->mtp_dsa_cache.idx_k_buf.length);
  }
  std::uint64_t gdp_bytes = 0u;
  for (const auto& g : eng->gdp_states) {
    gdp_bytes += static_cast<std::uint64_t>(
        g.conv_state.length + g.ssm_state.length + g.step_conv_snap.length +
        g.spec_k_buf.length + g.spec_v_buf.length + g.spec_g_buf.length + g.spec_beta_buf.length);
  }
  return M5MemStats{
      .mapped_shard_bytes = eng->mapped_shard_bytes,
      .owned_weight_bytes = eng->owned_weight_bytes,
      .kv_cache_bytes = kv_bytes,
      .gdp_state_bytes = gdp_bytes,
      .kv_pos = eng->kv_pos,
      .mtp_kv_pos = eng->mtp_kv_pos,
      .used_metal4 = eng->use_metal4,
  };
}

}  // namespace oxil::metal
