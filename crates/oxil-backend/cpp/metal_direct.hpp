#pragma once

#include <cstdint>
#include <memory>

#include "bridge.hpp"

namespace oxil::bridge {

struct GpuCapabilitiesRaw;

GpuCapabilitiesRaw probe_gpu_capabilities();
std::uint32_t direct_apple_gpu_family();
bool direct_has_metal32_bfloat();
bool mlx_is_nax_available();

void direct_residency_register(const MlxArray& arr);
void direct_residency_touch();
void direct_residency_clear();
std::uint64_t direct_residency_buffer_count();
bool direct_metal_selftest();

std::unique_ptr<MlxArray> op_direct_affine_linear(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    std::int32_t group_size,
    std::int32_t bits);

}  // namespace oxil::bridge
