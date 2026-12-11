#include "stable-diffusion.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

int main(int argc, char **argv) {
    if (argc != 10) return 2;
    const std::string family = argv[1];
    const bool anima = family == "anima";
    if (!anima && family != "sd15" && family != "sdxl") return 2;
    const int size = std::atoi(argv[6]);
    const int steps = std::atoi(argv[7]);
    const int threads = std::atoi(argv[8]);
    if (size < 64 || size > 2048 || size % 64 || steps < 1 || steps > 100 ||
        threads < 1 || threads > 32) return 2;

    sd_set_log_callback([](sd_log_level_t, const char *text, void *) {
        if (text) std::fputs(text, stderr);
    }, nullptr);
    auto fail = [](const char *stage) {
        const auto *error = sd_get_last_error();
        std::fprintf(stderr, "%s failed: %s\n", stage, error ? error : "(no detail)");
        return 1;
    };
    auto set = [](sd_ctx_opt_t *opt, const char *key, const char *value) {
        return sd_opt_set_string(opt, key, value) == SD_STATUS_OK;
    };
    std::unique_ptr<sd_ctx_opt_t, decltype(&sd_opt_free)> options(sd_ctx_opt_create(),
                                                               sd_opt_free);
    if (!options || !set(options.get(), anima ? "diffusion_model_path" : "model_path", argv[2]) ||
        !set(options.get(), "backend", argv[9]) ||
        !set(options.get(), "params_backend", argv[9]) ||
        sd_opt_set_int(options.get(), "n_threads", threads) != SD_STATUS_OK)
        return fail("context options");
    if (anima && (!set(options.get(), "llm_path", argv[4]) ||
                  !set(options.get(), "vae_path", argv[5]))) return fail("Anima components");

    sd_ctx_t *raw_ctx = nullptr;
    const auto status = sd_ctx_create(options.get(), &raw_ctx);
    std::unique_ptr<sd_ctx_t, decltype(&sd_ctx_free)> ctx(raw_ctx, sd_ctx_free);
    if (status != SD_STATUS_OK || !ctx || !sd_ctx_supports_image_generation(ctx.get()))
        return fail("model loading");
    const auto *detected_name = sd_get_model_version_name(ctx.get());
    const std::string detected = detected_name ? detected_name : "";
    std::fprintf(stderr, "MODEL_FAMILY=%s BACKEND_REQUESTED=%s\n", detected.c_str(), argv[9]);
    if ((family == "sd15" && detected != "SD 1.x") ||
        (family == "sdxl" && detected != "SDXL") ||
        (anima && detected.find("Anima") == std::string::npos &&
                  detected.find("ANIMA") == std::string::npos)) {
        std::fprintf(stderr, "Unexpected model family for %s\n", family.c_str());
        return 1;
    }

    std::unique_ptr<sd_img_gen_opt_t, decltype(&sd_opt_free)> gen(sd_img_gen_opt_create(), sd_opt_free);
    if (!gen ||
        sd_opt_set_string(gen.get(), "prompt",
                          "a blue ceramic mug on a white table, still life, studio light") != SD_STATUS_OK ||
        sd_opt_set_int(gen.get(), "width", size) != SD_STATUS_OK ||
        sd_opt_set_int(gen.get(), "height", size) != SD_STATUS_OK ||
        sd_opt_set_int(gen.get(), "sample.steps", steps) != SD_STATUS_OK ||
        sd_opt_set_int(gen.get(), "seed", 12345) != SD_STATUS_OK) return fail("image options");
    if (anima && (sd_opt_set_string(gen.get(), "sample.method", "euler") != SD_STATUS_OK ||
                   sd_opt_set_float(gen.get(), "sample.guidance.txt_cfg", 6.0) != SD_STATUS_OK))
        return fail("Anima sampling options");
    sd_result_t *raw_result = nullptr;
    const auto generated = sd_generate_image(ctx.get(), gen.get(), &raw_result);
    std::unique_ptr<sd_result_t, decltype(&sd_result_free)> result(raw_result, sd_result_free);
    if (generated != SD_STATUS_OK || !result || sd_result_get_image_count(result.get()) != 1)
        return fail("inference");
    const auto *image = sd_result_get_image(result.get(), 0);
    const auto bytes = static_cast<std::size_t>(3) * size * size;
    if (!image || sd_tensor_rank(image) != 3 || sd_tensor_type(image) != SD_TENSOR_U8 ||
        sd_tensor_dim(image, 0) != 3 || sd_tensor_dim(image, 1) != size ||
        sd_tensor_dim(image, 2) != size || sd_tensor_byte_size(image) != bytes)
        return fail("image dimensions");
    const auto *pixels = static_cast<const std::uint8_t *>(sd_tensor_data(image));
    if (!pixels) return fail("image pixels");
    const auto range = std::minmax_element(pixels, pixels + bytes);
    if (*range.first == *range.second || !sd_tensor_save(image, argv[3]))
        return fail("nonconstant image and output");
    std::printf("OUTPUT_OK=%dx%d RGB pixel_range=%u..%u\n", size, size,
                unsigned(*range.first), unsigned(*range.second));
}
