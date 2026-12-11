#include "stable-diffusion.h"
#include "llama.h"
#include <cstdio>

#ifdef ED_SD_MODERN_API_SMOKE
static bool check_diffusion_context_entry() {
    auto* opts = sd_ctx_opt_create();
    if (!opts) return false;
    sd_ctx_t* ctx = nullptr;
    const auto status = sd_ctx_create(opts, &ctx);
    sd_opt_free(opts);
    if (status != SD_STATUS_OK || !ctx) {
        if (ctx) sd_ctx_free(ctx);
        return false;
    }
    const bool idle = !sd_ctx_supports_image_generation(ctx) &&
                      !sd_ctx_supports_video_generation(ctx);
    auto* image = sd_img_gen_opt_create();
    sd_result_t* result = nullptr;
    const bool ready = image && sd_opt_set_string(image, "prompt", "a blue square") == SD_STATUS_OK;
    const auto gen = ready ? sd_generate_image(ctx, image, &result) : SD_STATUS_OK;
    const bool rejected = ready && gen != SD_STATUS_OK && !result;
    if (result) sd_result_free(result);
    if (image) sd_opt_free(image);
    sd_ctx_free(ctx);
    return idle && rejected;
}
#endif

#ifdef ED_GGML_FUSED_CPU_BRIDGE
#include "ggml-cpu.h"
#include "ggml_fused_cpu_bridge.h"
#include <array>
#include <memory>
static float sum_squared(const float* x, std::size_t n, const void*) noexcept {
    return n == 2 ? (x[0] + x[1]) * (x[0] + x[1]) : 0.0f;
}
static bool check_fused_bridge() {
    using namespace ed::ggml_bridge;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(
        ggml_backend_cpu_init(), ggml_backend_free);
    const std::array<float, 4> a{1, 2, 3, 4}, b{0, 2, 4, 6};
    std::array<float, 4> out{};
    const InputF32 args[]{{a.data(), a.size()}, {b.data(), b.size()}};
    return cpu && run_pointwise_f32(cpu.get(), 4, args, 2, sum_squared, nullptr,
                                     out.data(), out.size()) == Status::ok &&
           out == std::array<float, 4>{1, 16, 49, 100};
}
#endif

int main() {
    std::printf("Diffusion: %s\n", sd_version());
    llama_backend_init();
    int result = 0;
#ifdef ED_SD_MODERN_API_SMOKE
    if (check_diffusion_context_entry()) std::puts("Stable Diffusion context API: idle context opens; image request with a prompt and no model is rejected");
    else { std::fputs("Stable Diffusion context API check failed\n", stderr); result = 1; }
#endif
#ifdef ED_GGML_FUSED_CPU_BRIDGE
    if (check_fused_bridge()) std::puts("EasyDiffusion fused CPU bridge: correct numerical output");
    else { std::fputs("EasyDiffusion fused CPU bridge check failed\n", stderr); result = 1; }
#endif
    llama_backend_free();
    return result;
}
