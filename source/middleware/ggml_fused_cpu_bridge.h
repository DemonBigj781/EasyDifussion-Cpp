#pragma once
#include <cstddef>
#include <cstdint>
#include "ggml-backend.h"

namespace ed::ggml_bridge {
enum class Status { ok, invalid_argument, unsupported_backend, allocation_failed, compute_failed };
struct InputF32 { const float* data; std::size_t elements; };
// Callback must be noexcept and read only the supplied values. The caller owns state,
// inputs and output for the duration of the synchronous call. Output can alias input.
using PointwiseF32 = float (*)(const float*, std::size_t, const void*) noexcept;
// Executes a single fused CPU node. All external inputs and the output are owned by
// GGML's allocator until compute and readback complete. No private scheduler ABI.
Status run_pointwise_f32(ggml_backend_t, std::int64_t, const InputF32*, std::size_t,
                         PointwiseF32, const void*, float*, std::size_t) noexcept;
}
