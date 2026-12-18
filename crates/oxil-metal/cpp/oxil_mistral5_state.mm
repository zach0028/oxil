#include "oxil_mistral5_state.hpp"

#include "oxil-metal/src/ffi_m5.rs.h"
#include "oxil_mistral5_runtime.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {

std::size_t m5_gdp_snapshot_bytes_locked(const Mistral5EngineImpl& eng) {
  const std::size_t conv_bytes =
      std::size_t(3u) * (eng.gdp_heads * 128u + eng.gdp_heads * eng.gdp_hh * 192u) * 2u;
  const std::size_t ssm_bytes = std::size_t(eng.gdp_heads) * 64u * 128u * sizeof(float);
  return std::size_t(eng.num_gdp_layers) * (conv_bytes + ssm_bytes) + std::size_t(eng.dim) * 2u;
}

std::uint64_t m5_slot_bytes_locked(const M5SessionSlot& sl) {
  std::uint64_t total = 0u;
  for (const auto& g : sl.gdp_states) {
    if (g.conv_state) total += static_cast<std::uint64_t>(g.conv_state.length);
    if (g.ssm_state) total += static_cast<std::uint64_t>(g.ssm_state.length);
    if (g.step_conv_snap) total += static_cast<std::uint64_t>(g.step_conv_snap.length);
    if (g.spec_k_buf) total += static_cast<std::uint64_t>(g.spec_k_buf.length);
    if (g.spec_v_buf) total += static_cast<std::uint64_t>(g.spec_v_buf.length);
    if (g.spec_g_buf) total += static_cast<std::uint64_t>(g.spec_g_buf.length);
    if (g.spec_beta_buf) total += static_cast<std::uint64_t>(g.spec_beta_buf.length);
  }
  for (const auto& c : sl.dsa_caches) {
    if (c.kv_buf) total += static_cast<std::uint64_t>(c.kv_buf.length);
    if (c.idx_k_buf) total += static_cast<std::uint64_t>(c.idx_k_buf.length);
  }
  if (sl.mtp_dsa_cache.kv_buf) total += static_cast<std::uint64_t>(sl.mtp_dsa_cache.kv_buf.length);
  if (sl.mtp_dsa_cache.idx_k_buf) {
    total += static_cast<std::uint64_t>(sl.mtp_dsa_cache.idx_k_buf.length);
  }
  if (sl.last_hidden_buf) total += static_cast<std::uint64_t>(sl.last_hidden_buf.length);
  if (sl.saved_hidden_buf) total += static_cast<std::uint64_t>(sl.saved_hidden_buf.length);
  if (sl.mtp_work_hidden) total += static_cast<std::uint64_t>(sl.mtp_work_hidden.length);
  return total;
}

}  // namespace

std::unique_ptr<M5SessionSlot> m5_alloc_session_slot(
    Mistral5EngineImpl& eng, std::uint32_t slot_id, std::uint32_t initial_kv_cap) {
  id<MTLDevice> dev = OxilContext::instance().device();
  auto sl = std::make_unique<M5SessionSlot>();
  sl->slot_id = slot_id;

  const std::size_t conv_bytes =
      std::size_t(3u) * (eng.gdp_heads * 128u + eng.gdp_heads * eng.gdp_hh * 192u) * 2u;
  const std::size_t ssm_bytes = std::size_t(eng.gdp_heads) * 64u * 128u * sizeof(float);
  const std::size_t spec_k_bytes = std::size_t(4u) * eng.gdp_heads * eng.gdp_hh * 128u * 2u;
  const std::size_t spec_v_bytes = std::size_t(4u) * eng.gdp_heads * eng.gdp_hh * 64u * 2u;
  const std::size_t spec_g_bytes = std::size_t(4u) * eng.gdp_heads * sizeof(float);
  const std::size_t spec_b_bytes = std::size_t(4u) * eng.gdp_heads * eng.gdp_hh * sizeof(float);

  sl->gdp_states.resize(eng.num_gdp_layers);
  for (auto& gs : sl->gdp_states) {
    gs.conv_state = [dev newBufferWithLength:conv_bytes options:MTLResourceStorageModeShared];
    gs.ssm_state = [dev newBufferWithLength:ssm_bytes options:MTLResourceStorageModeShared];
    gs.step_conv_snap = [dev newBufferWithLength:conv_bytes * 4u options:MTLResourceStorageModeShared];
    gs.spec_k_buf = [dev newBufferWithLength:spec_k_bytes options:MTLResourceStorageModeShared];
    gs.spec_v_buf = [dev newBufferWithLength:spec_v_bytes options:MTLResourceStorageModeShared];
    gs.spec_g_buf = [dev newBufferWithLength:spec_g_bytes options:MTLResourceStorageModeShared];
    gs.spec_beta_buf = [dev newBufferWithLength:spec_b_bytes options:MTLResourceStorageModeShared];
    if (!gs.conv_state || !gs.ssm_state || !gs.step_conv_snap ||
        !gs.spec_k_buf || !gs.spec_v_buf || !gs.spec_g_buf || !gs.spec_beta_buf) {
      throw std::runtime_error("oxil-metal m5: slot GDP state buffer allocation failed");
    }
    std::memset(gs.conv_state.contents, 0, conv_bytes);
    std::memset(gs.ssm_state.contents, 0, ssm_bytes);
  }

  sl->dsa_caches.resize(eng.num_dsa_layers);
  const std::uint32_t cap = std::max<std::uint32_t>(initial_kv_cap, 256u);
  eng.ensure_slot_kv_capacity(*sl, cap, eng.mtp.enabled);

  sl->last_hidden_buf =
      [dev newBufferWithLength:std::size_t(4u) * eng.dim * 2u options:MTLResourceStorageModeShared];
  sl->saved_hidden_buf =
      [dev newBufferWithLength:std::size_t(eng.dim) * 2u options:MTLResourceStorageModeShared];
  sl->mtp_work_hidden =
      [dev newBufferWithLength:std::size_t(4u) * eng.dim * 2u options:MTLResourceStorageModeShared];
  if (!sl->last_hidden_buf || !sl->saved_hidden_buf || !sl->mtp_work_hidden) {
    throw std::runtime_error("oxil-metal m5: slot hidden buffer allocation failed");
  }
  std::memset(sl->saved_hidden_buf.contents, 0, sl->saved_hidden_buf.length);
  return sl;
}

std::uint32_t oxil_metal_m5_slot_create(std::uint64_t handle, std::uint32_t initial_kv_cap) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    const std::uint32_t id = eng->next_slot_id++;
    auto sl = m5_alloc_session_slot(*eng, id, initial_kv_cap);
    eng->slots.emplace(id, std::move(sl));
    eng->mark_slot_bucket_dirty(id);
    return id;
  }
}

void oxil_metal_m5_slot_destroy(std::uint64_t handle, std::uint32_t slot_id) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (slot_id == 0u) {
      throw std::runtime_error("oxil-metal m5: cannot destroy default slot 0");
    }
    auto it = eng->slots.find(slot_id);
    if (it == eng->slots.end()) return;
    if (eng->active_slot_id == slot_id) {
      eng->active_slot_id = 0u;
    }
    // Clear residency bucket BEFORE releasing buffers so Metal drops strong refs immediately.
    eng->clear_slot_bucket(slot_id);
    eng->slots.erase(it);
  }
}

void oxil_metal_m5_slot_bind(std::uint64_t handle, std::uint32_t slot_id) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  (void)eng->require_slot(slot_id);
  eng->active_slot_id = slot_id;
}

std::uint32_t oxil_metal_m5_slot_active(std::uint64_t handle) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  return eng->active_slot_id;
}

std::uint32_t oxil_metal_m5_slot_kv_pos(std::uint64_t handle, std::uint32_t slot_id) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  return eng->require_slot(slot_id).kv_pos;
}

std::uint32_t oxil_metal_m5_slot_mtp_kv_pos(std::uint64_t handle, std::uint32_t slot_id) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  return eng->require_slot(slot_id).mtp_kv_pos;
}

std::uint64_t oxil_metal_m5_slot_mem_bytes(std::uint64_t handle, std::uint32_t slot_id) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  return m5_slot_bytes_locked(eng->require_slot(slot_id));
}

void oxil_metal_m5_slot_reset(std::uint64_t handle, std::uint32_t slot_id) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  auto& sl = eng->require_slot(slot_id);
  sl.kv_pos = 0u;
  sl.mtp_kv_pos = 0u;
  sl.last_spec_len = 0u;
  sl.mtp_step0_synced = false;
  for (auto& gs : sl.gdp_states) {
    std::memset(gs.conv_state.contents, 0, gs.conv_state.length);
    std::memset(gs.ssm_state.contents, 0, gs.ssm_state.length);
  }
  std::memset(sl.saved_hidden_buf.contents, 0, sl.saved_hidden_buf.length);
}

void oxil_metal_m5_slot_clone_prefix(
    std::uint64_t handle,
    std::uint32_t src_slot,
    std::uint32_t dst_slot,
    std::uint32_t prefix_tokens) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (src_slot == dst_slot) {
      throw std::runtime_error("oxil-metal m5: slot_clone_prefix requires distinct src and dst");
    }
    auto& src = eng->require_slot(src_slot);
    auto& dst = eng->require_slot(dst_slot);
    if (prefix_tokens > src.kv_pos) {
      throw std::runtime_error("oxil-metal m5: slot_clone_prefix prefix_tokens > src.kv_pos");
    }
    const bool has_mtp = eng->mtp.enabled && src.mtp_dsa_cache.kv_buf != nil;
    eng->ensure_slot_kv_capacity(dst, std::max<std::uint32_t>(prefix_tokens + 64u, 256u), has_mtp);

    const std::size_t kv_row = (eng->kv_mode == 0u) ? 528u : 288u;
    const std::size_t idx_row = 132u;
    if (prefix_tokens > 0u) {
      for (std::size_t l = 0u; l < src.dsa_caches.size(); ++l) {
        std::memcpy(
            dst.dsa_caches[l].kv_buf.contents,
            src.dsa_caches[l].kv_buf.contents,
            std::size_t(prefix_tokens) * kv_row);
        std::memcpy(
            dst.dsa_caches[l].idx_k_buf.contents,
            src.dsa_caches[l].idx_k_buf.contents,
            std::size_t(prefix_tokens) * idx_row);
      }
      if (has_mtp) {
        const std::uint32_t mtp_copy =
            std::min<std::uint32_t>(src.mtp_kv_pos, prefix_tokens > 0u ? (prefix_tokens - 1u) : 0u);
        if (mtp_copy > 0u) {
          std::memcpy(
              dst.mtp_dsa_cache.kv_buf.contents,
              src.mtp_dsa_cache.kv_buf.contents,
              std::size_t(mtp_copy) * kv_row);
          std::memcpy(
              dst.mtp_dsa_cache.idx_k_buf.contents,
              src.mtp_dsa_cache.idx_k_buf.contents,
              std::size_t(mtp_copy) * idx_row);
        }
        dst.mtp_kv_pos = mtp_copy;
      } else {
        dst.mtp_kv_pos = 0u;
      }
    } else {
      dst.mtp_kv_pos = 0u;
    }

    dst.kv_pos = prefix_tokens;
    dst.last_spec_len = 0u;
    dst.mtp_step0_synced = false;
    if (prefix_tokens == src.kv_pos) {
      for (std::size_t l = 0u; l < src.gdp_states.size(); ++l) {
        std::memcpy(
            dst.gdp_states[l].conv_state.contents,
            src.gdp_states[l].conv_state.contents,
            src.gdp_states[l].conv_state.length);
        std::memcpy(
            dst.gdp_states[l].ssm_state.contents,
            src.gdp_states[l].ssm_state.contents,
            src.gdp_states[l].ssm_state.length);
      }
      std::memcpy(
          dst.saved_hidden_buf.contents,
          src.saved_hidden_buf.contents,
          src.saved_hidden_buf.length);
    }
  }
}

M5StateLayout oxil_metal_m5_state_layout(std::uint64_t handle) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  return M5StateLayout{
      .gdp_snapshot_bytes = static_cast<std::uint64_t>(m5_gdp_snapshot_bytes_locked(*eng)),
      .num_gdp_layers = eng->num_gdp_layers,
      .num_dsa_layers = eng->num_dsa_layers,
      .dsa_kv_row_bytes = (eng->kv_mode == 0u) ? 528u : 288u,
      .dsa_idx_row_bytes = 132u,
      .kv_mode = eng->kv_mode,
      .has_mtp = eng->mtp.enabled,
      .dim = eng->dim,
  };
}

void oxil_metal_m5_snapshot_gdp(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<std::uint8_t> out_gdp) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  auto& sl = eng->require_slot(slot_id);
  const std::size_t need = m5_gdp_snapshot_bytes_locked(*eng);
  if (out_gdp.size() != need) {
    throw std::runtime_error("oxil-metal m5: snapshot_gdp buffer size mismatch");
  }
  std::uint8_t* dst = out_gdp.data();
  for (const auto& gs : sl.gdp_states) {
    const std::size_t cl = gs.conv_state.length;
    const std::size_t slen = gs.ssm_state.length;
    std::memcpy(dst, gs.conv_state.contents, cl);
    dst += cl;
    std::memcpy(dst, gs.ssm_state.contents, slen);
    dst += slen;
  }
  const std::size_t hlen = std::size_t(eng->dim) * 2u;
  std::memcpy(dst, sl.saved_hidden_buf.contents, hlen);
}

void oxil_metal_m5_restore_gdp(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<const std::uint8_t> in_gdp,
    std::uint32_t kv_pos,
    std::uint32_t mtp_kv_pos) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  auto& sl = eng->require_slot(slot_id);
  const std::size_t need = m5_gdp_snapshot_bytes_locked(*eng);
  if (in_gdp.size() != need) {
    throw std::runtime_error("oxil-metal m5: restore_gdp buffer size mismatch");
  }
  const std::uint8_t* src = in_gdp.data();
  for (auto& gs : sl.gdp_states) {
    const std::size_t cl = gs.conv_state.length;
    const std::size_t slen = gs.ssm_state.length;
    std::memcpy(gs.conv_state.contents, src, cl);
    src += cl;
    std::memcpy(gs.ssm_state.contents, src, slen);
    src += slen;
  }
  const std::size_t hlen = std::size_t(eng->dim) * 2u;
  std::memcpy(sl.saved_hidden_buf.contents, src, hlen);
  sl.kv_pos = kv_pos;
  sl.mtp_kv_pos = mtp_kv_pos;
  sl.last_spec_len = 0u;
  sl.mtp_step0_synced = false;
}

void oxil_metal_m5_slice_kv_copy(
    std::uint64_t handle,
    std::uint32_t slot_id,
    std::uint32_t tok_start,
    std::uint32_t tok_len,
    bool include_mtp,
    rust::Slice<std::uint8_t> out_kv,
    rust::Slice<std::uint8_t> out_idx) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  auto& sl = eng->require_slot(slot_id);
  if (tok_len == 0u) return;
  const bool do_mtp = include_mtp && eng->mtp.enabled && sl.mtp_dsa_cache.kv_buf != nil;
  const std::size_t n_layers = sl.dsa_caches.size() + (do_mtp ? 1u : 0u);
  const std::size_t kv_row = (eng->kv_mode == 0u) ? 528u : 288u;
  const std::size_t idx_row = 132u;
  const std::size_t kv_per_layer = std::size_t(tok_len) * kv_row;
  const std::size_t idx_per_layer = std::size_t(tok_len) * idx_row;
  if (out_kv.size() != n_layers * kv_per_layer || out_idx.size() != n_layers * idx_per_layer) {
    throw std::runtime_error("oxil-metal m5: slice_kv_copy buffer size mismatch");
  }
  const std::uint32_t end_tok = tok_start + tok_len;
  for (std::size_t l = 0u; l < sl.dsa_caches.size(); ++l) {
    if (end_tok > sl.dsa_caches[l].cap) {
      throw std::runtime_error("oxil-metal m5: slice_kv_copy out of bounds");
    }
    std::memcpy(
        out_kv.data() + l * kv_per_layer,
        static_cast<const std::uint8_t*>(sl.dsa_caches[l].kv_buf.contents) + std::size_t(tok_start) * kv_row,
        kv_per_layer);
    std::memcpy(
        out_idx.data() + l * idx_per_layer,
        static_cast<const std::uint8_t*>(sl.dsa_caches[l].idx_k_buf.contents) + std::size_t(tok_start) * idx_row,
        idx_per_layer);
  }
  if (do_mtp) {
    const std::size_t l = sl.dsa_caches.size();
    const std::uint32_t mtp_start = (tok_start > 0u) ? (tok_start - 1u) : 0u;
    const std::uint32_t mtp_len = (tok_start > 0u) ? tok_len : (tok_len - 1u);
    if (mtp_start + mtp_len > sl.mtp_dsa_cache.cap) {
      throw std::runtime_error("oxil-metal m5: slice_kv_copy MTP out of bounds");
    }
    if (mtp_len > 0u) {
      std::memcpy(
          out_kv.data() + l * kv_per_layer,
          static_cast<const std::uint8_t*>(sl.mtp_dsa_cache.kv_buf.contents) + std::size_t(mtp_start) * kv_row,
          std::size_t(mtp_len) * kv_row);
      std::memcpy(
          out_idx.data() + l * idx_per_layer,
          static_cast<const std::uint8_t*>(sl.mtp_dsa_cache.idx_k_buf.contents) + std::size_t(mtp_start) * idx_row,
          std::size_t(mtp_len) * idx_row);
    }
    if (mtp_len < tok_len) {
      std::memset(out_kv.data() + l * kv_per_layer + std::size_t(mtp_len) * kv_row, 0, (tok_len - mtp_len) * kv_row);
      std::memset(out_idx.data() + l * idx_per_layer + std::size_t(mtp_len) * idx_row, 0, (tok_len - mtp_len) * idx_row);
    }
  }
}

void oxil_metal_m5_slice_kv_load(
    std::uint64_t handle,
    std::uint32_t slot_id,
    std::uint32_t tok_dst,
    std::uint32_t tok_len,
    bool include_mtp,
    rust::Slice<const std::uint8_t> in_kv,
    rust::Slice<const std::uint8_t> in_idx) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    auto& sl = eng->require_slot(slot_id);
    if (tok_len == 0u) return;
    const bool do_mtp = include_mtp && eng->mtp.enabled;
    const std::uint32_t end_tok = tok_dst + tok_len;
    eng->ensure_slot_kv_capacity(sl, end_tok + 64u, do_mtp);
    const std::size_t n_layers = sl.dsa_caches.size() + (do_mtp ? 1u : 0u);
    const std::size_t kv_row = (eng->kv_mode == 0u) ? 528u : 288u;
    const std::size_t idx_row = 132u;
    const std::size_t kv_per_layer = std::size_t(tok_len) * kv_row;
    const std::size_t idx_per_layer = std::size_t(tok_len) * idx_row;
    if (in_kv.size() != n_layers * kv_per_layer || in_idx.size() != n_layers * idx_per_layer) {
      throw std::runtime_error("oxil-metal m5: slice_kv_load buffer size mismatch");
    }
    for (std::size_t l = 0u; l < sl.dsa_caches.size(); ++l) {
      std::memcpy(
          static_cast<std::uint8_t*>(sl.dsa_caches[l].kv_buf.contents) + std::size_t(tok_dst) * kv_row,
          in_kv.data() + l * kv_per_layer,
          kv_per_layer);
      std::memcpy(
          static_cast<std::uint8_t*>(sl.dsa_caches[l].idx_k_buf.contents) + std::size_t(tok_dst) * idx_row,
          in_idx.data() + l * idx_per_layer,
          idx_per_layer);
    }
    if (do_mtp) {
      const std::size_t l = sl.dsa_caches.size();
      const std::uint32_t mtp_dst = (tok_dst > 0u) ? (tok_dst - 1u) : 0u;
      const std::uint32_t mtp_len = (tok_dst > 0u) ? tok_len : (tok_len - 1u);
      if (mtp_len > 0u) {
        std::memcpy(
            static_cast<std::uint8_t*>(sl.mtp_dsa_cache.kv_buf.contents) + std::size_t(mtp_dst) * kv_row,
            in_kv.data() + l * kv_per_layer,
            std::size_t(mtp_len) * kv_row);
        std::memcpy(
            static_cast<std::uint8_t*>(sl.mtp_dsa_cache.idx_k_buf.contents) + std::size_t(mtp_dst) * idx_row,
            in_idx.data() + l * idx_per_layer,
            std::size_t(mtp_len) * idx_row);
      }
    }
  }
}

}  // namespace oxil::metal
