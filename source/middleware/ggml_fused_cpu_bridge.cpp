#include "ggml_fused_cpu_bridge.h"
#include "ggml-alloc.h"
#include "ggml.h"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace ed::ggml_bridge {
namespace {
struct Operation {
    PointwiseF32 kernel;
    const void* state;
    std::size_t inputs;
};
void evaluate(ggml_tensor* dst, int ith, int nth, void* ptr) noexcept {
    const auto& op = *static_cast<const Operation*>(ptr);
    auto* out = static_cast<float*>(dst->data);
    float values[GGML_MAX_SRC]{};
    for (std::int64_t i = ith; i < ggml_nelements(dst); i += nth) {
        for (std::size_t j = 0; j < op.inputs; ++j)
            values[j] = static_cast<const float*>(dst->src[j]->data)[i];
        out[i] = op.kernel(values, op.inputs, op.state);
    }
}
}
Status run_pointwise_f32(ggml_backend_t backend, std::int64_t count, const InputF32* inputs,
                         std::size_t n, PointwiseF32 kernel, const void* state,
                         float* out, std::size_t out_count) noexcept {
    if (!backend || count <= 0 || !inputs || !kernel || !out || n == 0 || n >= GGML_MAX_SRC ||
        static_cast<std::uint64_t>(count) > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        count > std::numeric_limits<std::int64_t>::max() / static_cast<std::int64_t>(sizeof(float)) ||
        static_cast<std::uint64_t>(count) > out_count)
        return Status::invalid_argument;
    const auto span = static_cast<std::size_t>(count);
    for (std::size_t i = 0; i < n; ++i)
        if (!inputs[i].data || inputs[i].elements < span) return Status::invalid_argument;
    auto* device = ggml_backend_get_device(backend);
    if (!device || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU)
        return Status::unsupported_backend;

    constexpr std::size_t graph_capacity = 32;
    const auto context_bytes = ggml_graph_overhead_custom(graph_capacity, false) +
                               (n + 1) * ggml_tensor_overhead() + 4096;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({context_bytes, nullptr, true}), ggml_free);
    if (!ctx) return Status::allocation_failed;
    ggml_tensor* args[GGML_MAX_SRC]{};
    for (std::size_t i = 0; i < n; ++i) {
        args[i] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, count);
        ggml_set_input(args[i]);
    }
    Operation operation{kernel, state, n};
    auto* result = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, count, 1, 1, 1, args,
                                  static_cast<int>(n), evaluate, 1, &operation);
    if (!ggml_backend_dev_supports_op(device, result)) return Status::unsupported_backend;
    ggml_set_output(result);
    auto* graph = ggml_new_graph_custom(ctx.get(), graph_capacity, false);
    ggml_build_forward_expand(graph, result);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
    if (!allocator || !ggml_gallocr_alloc_graph(allocator.get(), graph))
        return Status::allocation_failed;
    const auto bytes = span * sizeof(float);
    for (std::size_t i = 0; i < n; ++i) ggml_backend_tensor_set(args[i], inputs[i].data, 0, bytes);
    const auto status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    if (status != GGML_STATUS_SUCCESS) return Status::compute_failed;
    ggml_backend_tensor_get(result, out, 0, bytes);
    return Status::ok;
}
}
