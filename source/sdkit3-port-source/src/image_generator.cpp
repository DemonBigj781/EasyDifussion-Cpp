#include <iomanip>
#include <limits>
#include <sstream>
#include <locale>
#include "image_generator.h"
#include "video_gif.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#include "../stable-diffusion.cpp/thirdparty/stb_image.h"
#include "../stable-diffusion.cpp/thirdparty/stb_image_write.h"
#include "base64.hpp"
#include "crow.h"
#include "image_utils.h"
#include "generation_options.h"
#include "image_generation_resources.h"
#include "logging.h"
#include "model_detection.h"
#include "server.h"
#include "string_utils.h"

namespace fs = std::filesystem;
static std::string sampling_optimization_args(float ratio, float sigma) {
    if (ratio == 0.f && sigma == 0.f) return {};
    std::ostringstream args;
    args.imbue(std::locale::classic());
    args << std::setprecision(std::numeric_limits<float>::max_digits10)
         << "tome_ratio=" << ratio << ",negative_guidance_min_sigma=" << sigma;
    return args.str();
}


// Global callback data structure
struct CallbackData {
    ImageGenerator* generator;
    std::string task_id;
    TaskStateManager* task_state_manager;
    int total_steps;
    bool video_generation;
};

static CallbackData g_callback_data;
static std::mutex g_callback_mutex;
static constexpr const char* AUTOMATIC_CONTROL_NET_MODEL = "__automatic_uni_union__";

// Progress callback for stable-diffusion.cpp
static void progress_callback(int step, int steps, float time, void* data) {
    std::lock_guard<std::mutex> lock(g_callback_mutex);
    if (g_callback_data.task_state_manager && !g_callback_data.task_id.empty()) {
        float progress = steps > 0 ? static_cast<float>(step) / static_cast<float>(steps) : 0.0f;
        g_callback_data.task_state_manager->updateTaskProgress(g_callback_data.task_id, progress, "", step, steps);
        g_callback_data.task_state_manager->updateTaskPhase(g_callback_data.task_id, "sampling", step, steps);
        if (g_callback_data.video_generation) {
            LOG_INFO("Video sampling step %d/%d (%.1f%%, %.2fs)",
                     step,
                     steps,
                     progress * 100.0f,
                     time);
        } else {
            LOG_DEBUG("Progress: step %d/%d (%.1f%%), time: %.2fs", step, steps, progress * 100.0f, time);
        }
    }
}

static void video_frame_progress_callback(int frame, int frames, void* data) {
    std::lock_guard<std::mutex> lock(g_callback_mutex);
    if (!g_callback_data.task_state_manager || g_callback_data.task_id.empty() ||
        !g_callback_data.video_generation) {
        return;
    }
    g_callback_data.task_state_manager->updateTaskPhase(g_callback_data.task_id, "decoding", frame, frames);
    if (frames > 0) {
        LOG_INFO("Video decode frame %d/%d", frame, frames);
    } else {
        LOG_INFO("Video frame decoding started");
    }
}

// Preview callback for stable-diffusion.cpp
static void preview_callback(int step, int frame_count, sd_image_t* frames, bool is_noisy, void* data) {
    std::lock_guard<std::mutex> lock(g_callback_mutex);
    LOG_DEBUG("Preview callback: step %d, frame_count %d, is_noisy %d", step, frame_count, is_noisy);
    if (g_callback_data.task_state_manager && !g_callback_data.task_id.empty() && frames && frame_count > 0) {
        // Encode first frame to JPEG, then base64 for live preview
        std::vector<unsigned char> jpg_buffer;
        jpg_buffer.reserve(static_cast<size_t>(frames[0].width) * frames[0].height / 4);
        auto write_callback = [](void* context, void* data, int size) {
            auto* buffer = static_cast<std::vector<unsigned char>*>(context);
            unsigned char* bytes = static_cast<unsigned char*>(data);
            buffer->insert(buffer->end(), bytes, bytes + size);
        };

        // Use lower quality for faster preview encoding
        int quality = 75;
        int result = stbi_write_jpg_to_func(write_callback, &jpg_buffer, frames[0].width, frames[0].height,
                                            frames[0].channel, frames[0].data, quality);

        LOG_DEBUG("JPEG encoding result: %d, jpg_buffer size: %zu", result, jpg_buffer.size());
        if (result != 0 && !jpg_buffer.empty()) {
            std::string preview_base64 = base64_encode(jpg_buffer.data(), jpg_buffer.size());

            float progress = g_callback_data.total_steps > 0
                                 ? static_cast<float>(step) / static_cast<float>(g_callback_data.total_steps)
                                 : 0.0f;

            g_callback_data.task_state_manager->updateTaskProgress(g_callback_data.task_id, progress, preview_base64);

            LOG_DEBUG("Preview: step %d, frames: %d, noisy: %d, jpg_size: %zu bytes", step, frame_count, is_noisy,
                      jpg_buffer.size());
        } else {
            LOG_ERROR("Failed to encode preview image as JPEG");
        }
    }
}

ImageGenerator::ImageGenerator(std::shared_ptr<TaskStateManager> task_state_manager,
                               std::shared_ptr<OptionsManager> options_manager,
                               std::shared_ptr<ModelManager> model_manager, std::shared_ptr<ImageFilters> image_filters,
                               const ServerParams& server_params)
    : sd_ctx_(nullptr),
      task_state_manager_(task_state_manager),
      options_manager_(options_manager),
      model_manager_(model_manager),
      image_filters_(image_filters),
      active_generation_ctx_(nullptr),
      cancel_requested_(false),
      video_generation_pending_(false),
      initialized_(false),
      compute_backend_(server_params.compute_backend),
      image_vae_on_cpu_(server_params.image_vae_on_cpu),
      no_half_(server_params.no_half),
      no_half_vae_(server_params.no_half_vae),
      vae_tiling_(server_params.vae_tiling),
      vae_tile_size_(server_params.vae_tile_size),
      vae_tiles_(server_params.vae_tiles),
      vae_tiled_overlap_(server_params.vae_tiled_overlap),
      offload_to_cpu_(server_params.offload_to_cpu),
      mmap_weights_(server_params.mmap_weights),
      keep_model_loaded_(server_params.keep_model_loaded),
      flash_attention_(server_params.flash_attention),
      diffusion_fa_(server_params.diffusion_fa),
      sage_attention_(server_params.sage_attention),
      stream_layers_(server_params.stream_layers),
      control_net_cpu_(server_params.control_net_cpu),
      control_net_sd1_path_(server_params.control_net_sd1_path),
      control_net_sdxl_path_(server_params.control_net_sdxl_path),
      image_clip_on_cpu_(server_params.image_clip_on_cpu),
      image_clip_vision_on_cpu_(server_params.image_clip_vision_on_cpu),
      image_ip_adapter_on_cpu_(server_params.image_ip_adapter_on_cpu),
      video_clip_on_cpu_(server_params.video_clip_on_cpu),
      video_vae_on_cpu_(server_params.video_vae_on_cpu),
      video_offload_to_cpu_(server_params.video_offload_to_cpu),
      video_mmap_weights_(server_params.video_mmap_weights),
      video_stream_layers_(server_params.video_stream_layers),
      chroma_disable_dit_mask_(server_params.chroma_disable_dit_mask) {
    LOG_INFO("ImageGenerator created");
}

ImageGenerator::~ImageGenerator() {
    if (sd_ctx_) {
        LOG_INFO("Freeing SD context");
        free_sd_ctx(sd_ctx_);
        sd_ctx_ = nullptr;
    }
}

void ImageGenerator::configureVaeTiling(sd_tiling_params_t& tiling_params, bool enabled) const {
    // --vae-tiles is already in latent pixels. Preserve --vae-tile-size as a
    // pixel-space compatibility override. Disabled tiling still carries these
    // values for automatic image-decode retries.
    int latent_tile_x = vae_tiles_;
    int latent_tile_y = vae_tiles_;
    if (!vae_tile_size_.empty()) {
        const size_t x_pos = vae_tile_size_.find('x');
        try {
            if (x_pos != std::string::npos) {
                const std::string tile_x_str = vae_tile_size_.substr(0, x_pos);
                const std::string tile_y_str = vae_tile_size_.substr(x_pos + 1);
                latent_tile_x = std::stoi(tile_x_str) / 8;
                latent_tile_y = std::stoi(tile_y_str) / 8;
            } else {
                latent_tile_x = latent_tile_y = std::stoi(vae_tile_size_) / 8;
            }
        } catch (const std::exception&) {
            LOG_WARNING("Invalid VAE tile size '%s', using --vae-tiles %d",
                        vae_tile_size_.c_str(),
                        vae_tiles_);
            latent_tile_x = latent_tile_y = vae_tiles_;
        }
    }

    latent_tile_x = std::max(latent_tile_x, 4);
    latent_tile_y = std::max(latent_tile_y, 4);
    const int overlap_limit = std::max(1, std::min(latent_tile_x, latent_tile_y) / 2);
    const int overlap_pixels = std::min(vae_tiled_overlap_, overlap_limit);
    const float overlap_ratio = static_cast<float>(overlap_pixels) /
                                static_cast<float>(std::min(latent_tile_x, latent_tile_y));

    tiling_params.enabled = enabled;
    tiling_params.tile_size_x = latent_tile_x;
    tiling_params.tile_size_y = latent_tile_y;
    tiling_params.target_overlap = overlap_ratio;
    tiling_params.rel_size_x = 0.0f;
    tiling_params.rel_size_y = 0.0f;
    if (enabled) {
        LOG_INFO("VAE tiling enabled with %dx%d latent tiles, %d-pixel overlap (%dx%d image pixels)",
                 latent_tile_x,
                 latent_tile_y,
                 overlap_pixels,
                 latent_tile_x * 8,
                 latent_tile_y * 8);
    } else {
        LOG_INFO("Automatic VAE fallback configured for %dx%d latent tiles with %d-pixel overlap",
                 latent_tile_x,
                 latent_tile_y,
                 overlap_pixels);
    }
}

// Helper function to build embedding map from directory
static void buildEmbeddingMap(const std::string& embedding_dir, std::map<std::string, std::string>& embedding_map) {
    static const std::vector<std::string> valid_ext = {".gguf", ".safetensors", ".pt", ".sft"};

    if (embedding_dir.empty() || !fs::exists(embedding_dir) || !fs::is_directory(embedding_dir)) {
        return;
    }

    for (auto& p : fs::recursive_directory_iterator(embedding_dir)) {
        if (!p.is_regular_file()) continue;

        auto path = p.path();
        std::string ext = path_to_utf8(path.extension());

        bool valid = false;
        for (auto& e : valid_ext) {
            if (ext == e) {
                valid = true;
                break;
            }
        }
        if (!valid) {
            continue;
        }

        std::string key = path_to_utf8(path.stem());
        std::string value = path_to_utf8(path);

        embedding_map[key] = value;
    }
}

bool ImageGenerator::isInitialized() const { return initialized_ && sd_ctx_ != nullptr; }

std::string ImageGenerator::getCurrentModelPath() const { return current_model_path_; }

bool ImageGenerator::interrupt() {
    std::lock_guard<std::mutex> lock(interrupt_mutex_);
    if (active_generation_ctx_ == nullptr && !video_generation_pending_) {
        LOG_INFO("No active generation to interrupt");
        return false;
    }

    cancel_requested_ = true;
    if (active_generation_ctx_ != nullptr) {
        sd_cancel_generation(active_generation_ctx_, SD_CANCEL_ALL);
        LOG_INFO("Generation interrupt requested");
    } else {
        LOG_INFO("Generation interrupt requested while native video was preparing");
    }
    return true;
}

std::vector<std::string> ImageGenerator::generateTxt2Img(const ImageGenerationParams& params,
                                                         const std::string& task_id) {
    return generateInternal(params, false, task_id);
}

std::vector<std::string> ImageGenerator::generateImg2Img(const ImageGenerationParams& params,
                                                         const std::string& task_id) {
    return generateInternal(params, true, task_id);
}

std::vector<std::string> ImageGenerator::generateVideo(const VideoGenerationParams& params,
                                                       const std::string& task_id, std::string* gif, int* gif_frame_count) {
    {
        std::lock_guard<std::mutex> interrupt_lock(interrupt_mutex_);
        cancel_requested_ = !task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted;
        video_generation_pending_ = true;
    }
    struct VideoGenerationStateGuard {
        std::function<void()> cleanup;
        ~VideoGenerationStateGuard() { cleanup(); }
    } generation_state_guard{[this, task_id]() {
        {
            std::lock_guard<std::mutex> interrupt_lock(interrupt_mutex_);
            active_generation_ctx_    = nullptr;
            video_generation_pending_ = false;
        }
        if (!task_id.empty()) {
            std::lock_guard<std::mutex> cb_lock(g_callback_mutex);
            if (g_callback_data.task_id == task_id) {
                g_callback_data.task_id.clear();
                g_callback_data.video_generation = false;
            }
        }
    }};

    if (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted) return {};
    // Video checkpoints use the same context loader and options model selector.
    // Empty adapter/control paths deliberately release image-only extensions.
    if (!ensureModelLoaded("", "", "", "", params.latent_interposer_model_path, params.furception_vae_path, params.latent_interposer_encode_model_path, params.latent_interposer_decode_model_path, params.latent_interposer_vae_format, true, params.backend, params.params_backend,
                           params.audio_vae_path, params.embeddings_connectors_path, task_id, params.motion_module_path)) {
        if (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted) return {};
        throw std::runtime_error("Failed to load video model from options");
    }

    if (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted) return {};
    std::unique_lock<std::mutex> lock(mutex_);
    if (!sd_ctx_supports_video_generation(sd_ctx_)) {
        throw std::runtime_error("The selected checkpoint does not support native video generation");
    }
    current_task_id_ = task_id;
    {
        std::lock_guard<std::mutex> cb_lock(g_callback_mutex);
        g_callback_data.generator          = this;
        g_callback_data.task_id            = task_id;
        g_callback_data.task_state_manager = task_state_manager_.get();
        g_callback_data.total_steps        = params.steps;
        g_callback_data.video_generation   = true;
    }
    sd_set_progress_callback(nullptr, nullptr);
    sd_set_sample_progress_callback(progress_callback, nullptr);
    sd_set_video_frame_progress_callback(video_frame_progress_callback, nullptr);
    sd_set_preview_callback(preview_callback, PREVIEW_PROJ, 3, true, false, nullptr);

    sd_vid_gen_params_t gen_params;
    sd_vid_gen_params_init(&gen_params);
    gen_params.prompt          = params.prompt.c_str();
    gen_params.negative_prompt = params.negative_prompt.c_str();
    gen_params.width           = params.width;
    gen_params.height          = params.height;
    gen_params.video_frames    = params.frames;
    gen_params.fps             = params.fps;
    gen_params.motion_bucket_id = params.motion_bucket_id;
    gen_params.augmentation_level = params.augmentation_level;
    gen_params.strength        = params.strength;
    gen_params.seed            = params.seed < 0 ? static_cast<int64_t>(time(nullptr)) : params.seed;
    gen_params.clip_skip       = params.clip_skip;
    gen_params.moe_boundary    = params.moe_boundary;
    gen_params.sample_params.sample_method     = params.sampler;
    gen_params.sample_params.scheduler         = params.scheduler;
    gen_params.sample_params.sample_steps      = params.steps;
    gen_params.sample_params.guidance.txt_cfg  = params.cfg_scale;
    apply_distilled_guidance(gen_params.sample_params, params.distilled_cfg_scale);
    const auto optimization_args = sampling_optimization_args(params.tome_ratio, params.negative_guidance_min_sigma);
    gen_params.sample_params.extra_sample_args = optimization_args.empty() ? nullptr : optimization_args.c_str();
    if (std::isfinite(params.flow_shift)) {
        gen_params.sample_params.flow_shift = params.flow_shift;
    }
    gen_params.cache.mode            = params.cache_mode;
    gen_params.cache.reuse_threshold = params.cache_threshold;
    gen_params.cache.start_percent   = params.cache_start_percent;
    gen_params.cache.end_percent     = params.cache_end_percent;
    configureVaeTiling(gen_params.vae_tiling_params, vae_tiling_);

    std::vector<sd_lora_t> loras;
    const size_t lora_count = std::min(params.lora_paths.size(), params.lora_alphas.size());
    loras.reserve(lora_count);
    for (size_t i = 0; i < lora_count; ++i) {
        loras.push_back({false, params.lora_alphas[i], params.lora_paths[i].c_str()});
    }
    gen_params.loras      = loras.empty() ? nullptr : loras.data();
    gen_params.lora_count = static_cast<uint32_t>(loras.size());

    sd_image_t init_image = {0, 0, 0, nullptr};
    sd_image_t end_image  = {0, 0, 0, nullptr};
    sd_image_t latent_interposer_source_image = {0, 0, 0, nullptr};
    auto decode_video_condition = [&](const std::string& encoded, const char* name) -> sd_image_t {
        if (encoded.empty()) {
            return {0, 0, 0, nullptr};
        }
        sd_image_t image = base64ToImage(encoded, 3);
        if (!image.data || !resizeImage(image, params.width, params.height, true)) {
            if (image.data) {
                freeImage(image);
            }
            throw std::runtime_error(std::string("Failed to decode or resize video ") + name + " image");
        }
        return image;
    };

    try {
        init_image = decode_video_condition(params.init_image_base64, "initial");
        end_image  = decode_video_condition(params.end_image_base64, "ending");
        if (params.latent_interposer_enabled && !params.latent_interposer_source_image_base64.empty()) {
            ImageGenerationParams source;
            source.width = params.width;
            source.height = params.height;
            source.latent_interposer_source_image_base64 = params.latent_interposer_source_image_base64;
            latent_interposer_source_image = createLatentInterposerSourceImage(source);
        }

    } catch (...) {
        if (init_image.data) freeImage(init_image);
        if (end_image.data) freeImage(end_image);
        if (latent_interposer_source_image.data) freeImage(latent_interposer_source_image);
        throw;
    }
    gen_params.init_image = init_image;
    gen_params.end_image  = end_image;
    gen_params.latent_interposer_enabled = params.latent_interposer_enabled;
    gen_params.latent_interposer_source = params.latent_interposer_source;
    gen_params.latent_interposer_source_image = latent_interposer_source_image;
    gen_params.latent_interposer_phase_x = params.latent_interposer_phase_x;
    gen_params.latent_interposer_phase_y = params.latent_interposer_phase_y;


    LOG_INFO("Generating video: size=%dx%d, frames=%d, fps=%d, steps=%d, cache=%d",
             params.width, params.height, params.frames, params.fps,
             params.steps, static_cast<int>(params.cache_mode));

    sd_image_t* frames = nullptr;
    sd_audio_t* audio  = nullptr;
    int frame_count    = 0;
    bool cancelled_during_preparation = false;
    {
        std::lock_guard<std::mutex> interrupt_lock(interrupt_mutex_);
        if (cancel_requested_ || (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted)) {
            LOG_INFO("Native video generation cancelled during preparation");
            cancelled_during_preparation = true;
        } else {
            // generate_video normally resets stale cancellation at entry. Reset it
            // while holding our state lock, then preserve it so an interrupt in
            // the hand-off window cannot be discarded by the native API.
            sd_cancel_generation(sd_ctx_, SD_CANCEL_RESET);
            gen_params.preserve_cancel_state = true;
            active_generation_ctx_           = sd_ctx_;
            video_generation_pending_        = false;
        }
    }
    if (cancelled_during_preparation) {
        if (init_image.data) freeImage(init_image);
        if (end_image.data) freeImage(end_image);
        if (latent_interposer_source_image.data) freeImage(latent_interposer_source_image);
        return {};
    }
    const bool ok = generate_video(sd_ctx_, &gen_params, &frames, &frame_count, &audio);
    bool generation_cancelled = false;
    {
        std::lock_guard<std::mutex> interrupt_lock(interrupt_mutex_);
        generation_cancelled = cancel_requested_;
    }
    if (init_image.data) freeImage(init_image);
    if (end_image.data) freeImage(end_image);
        if (latent_interposer_source_image.data) freeImage(latent_interposer_source_image);
    free_sd_audio(audio);

    if (generation_cancelled) {
        if (frames != nullptr) free_sd_images(frames, frame_count);
        LOG_INFO("Native video generation cancelled");
        return {};
    }
    if (!ok || frames == nullptr || frame_count <= 0) {
        if (frames != nullptr) free_sd_images(frames, frame_count);
        std::lock_guard<std::mutex> cb_lock(g_callback_mutex);
        g_callback_data.task_id.clear();
        throw std::runtime_error("Native video generation failed");
    }

    if (gif) {
        try {
            task_state_manager_->updateTaskPhase(task_id, "finalizing", 0, frame_count);
            auto bytes = encode_video_gif(frames, frame_count, params.fps, [this]() {
                std::lock_guard<std::mutex> lock(interrupt_mutex_);
                return cancel_requested_;
            });
            *gif = "data:image/gif;base64," + base64_encode(bytes.data(), bytes.size());
            if (gif_frame_count) *gif_frame_count = frame_count;
            task_state_manager_->updateTaskPhase(task_id, "finalizing", frame_count, frame_count);
        } catch (...) {
            free_sd_images(frames, frame_count);
            throw;
        }
        free_sd_images(frames, frame_count);
        return {};
    }
    std::vector<std::string> encoded_frames;
    encoded_frames.reserve(static_cast<size_t>(frame_count));
    task_state_manager_->updateTaskPhase(task_id, "finalizing", 0, frame_count);
    for (int i = 0; i < frame_count; ++i) {
        {
            std::lock_guard<std::mutex> interrupt_lock(interrupt_mutex_);
            if (cancel_requested_) {
                free_sd_images(frames, frame_count);
                LOG_INFO("Native video generation cancelled while encoding frames");
                return {};
            }
        }
        encoded_frames.push_back(imageToBase64(frames[i]));
        task_state_manager_->updateTaskPhase(task_id, "finalizing", i + 1, frame_count);
    }
    free_sd_images(frames, frame_count);
    {
        std::lock_guard<std::mutex> cb_lock(g_callback_mutex);
        g_callback_data.task_id.clear();
    }
    LOG_INFO("Generated %d native video frames successfully", frame_count);
    return encoded_frames;
}

std::vector<std::string> ImageGenerator::generateInternal(const ImageGenerationParams& params, bool is_img2img,
                                                          const std::string& task_id, bool allow_ram_fallback) {
    const auto request_started_at = std::chrono::steady_clock::now();
    if (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted) return {};

    // Ensure the correct model is loaded based on current options and controlnet (before taking lock)
    if (!ensureModelLoaded(params.controlnet_model,
                           params.control_net_lllite_model_path,
                           params.ip_adapter_model_path,
                           params.ip_adapter_clip_vision_path,
                           params.latent_interposer_model_path,
                           params.furception_vae_path,
                           params.latent_interposer_encode_model_path,
                           params.latent_interposer_decode_model_path,
                           params.latent_interposer_vae_format,
                           false,
                           params.backend, params.params_backend, "", "", task_id)) {
        LOG_ERROR("Failed to ensure model is loaded");
        if (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted) return {};
        throw std::runtime_error("Failed to load model from options");
    }

    std::unique_lock<std::mutex> lock(mutex_);

    if (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted) return {};

    sdkit::ImageGenerationStateGuard generation_state_guard{[this]() {
        {
            std::lock_guard<std::mutex> interrupt_lock(interrupt_mutex_);
            active_generation_ctx_ = nullptr;
        }
        std::lock_guard<std::mutex> cb_lock(g_callback_mutex);
        if (g_callback_data.generator == this) {
            g_callback_data = {};
        }
    }};

    current_task_id_ = task_id;

    // Set up callbacks
    {
        std::lock_guard<std::mutex> cb_lock(g_callback_mutex);
        g_callback_data.generator = this;
        g_callback_data.task_id = task_id;
        g_callback_data.task_state_manager = task_state_manager_.get();
        g_callback_data.total_steps = params.steps;
        g_callback_data.video_generation = false;
    }

    // The legacy callback also receives text-encoder, tensor-transfer, and VAE
    // counters. Easy Diffusion needs only the denoising sampler percentage.
    sd_set_progress_callback(nullptr, nullptr);
    sd_set_sample_progress_callback(progress_callback, nullptr);

    // Set preview callback only if live previews are enabled
    auto options = options_manager_->getOptions();
    std::string options_json = options.dump();
    auto parsed_options = crow::json::load(options_json);
    bool live_previews_enabled = false;
    int live_preview_interval = 5;
    if (parsed_options && parsed_options.has("live_previews_enable")) {
        live_previews_enabled = parsed_options["live_previews_enable"].b();
    }
    if (parsed_options && parsed_options.has("show_progress_every_n_steps") &&
        parsed_options["show_progress_every_n_steps"].t() == crow::json::type::Number) {
        live_preview_interval = std::max(1, static_cast<int>(parsed_options["show_progress_every_n_steps"].i()));
    }
    int effective_clip_skip = params.clip_skip;
    if (effective_clip_skip <= 0 && parsed_options &&
        parsed_options.has("CLIP_stop_at_last_layers") &&
        parsed_options["CLIP_stop_at_last_layers"].t() == crow::json::type::Number) {
        // Preserve non-positive values: stable-diffusion.cpp selects the trained
        // architecture default (SDXL CLIP-L/CLIP-G use the penultimate state).
        effective_clip_skip = static_cast<int>(parsed_options["CLIP_stop_at_last_layers"].i());
    }
    LOG_DEBUG("CLIP stop at last layers: %d", effective_clip_skip);

    if (live_previews_enabled) {
        sd_set_preview_callback(preview_callback, PREVIEW_PROJ, live_preview_interval, true, false, nullptr);
    } else {
        // Clear any existing preview callback
        sd_set_preview_callback(nullptr, PREVIEW_PROJ, 3, true, false, nullptr);
    }

    LOG_INFO("Generating %s: size=%dx%d, steps=%d, seed=%lld", is_img2img ? "img2img" : "txt2img",
             params.width, params.height, params.steps, params.seed);

    std::vector<sd_lora_t> lora_vec;
    size_t lora_count = params.lora_paths.size();
    if (params.lora_alphas.size() < lora_count) {
        LOG_WARNING("LoRA alpha count (%zu) does not match LoRA path count (%zu)", params.lora_alphas.size(),
                    params.lora_paths.size());
        lora_count = params.lora_alphas.size();
    }

    for (size_t i = 0; i < lora_count; i++) {
        sd_lora_t item;
        item.is_high_noise = false;
        item.path = params.lora_paths[i].c_str();
        item.multiplier = params.lora_alphas[i];
        lora_vec.push_back(item);
    }

    if (!lora_vec.empty()) {
        LOG_INFO("Using %zu LoRA(s)", lora_vec.size());
        for (const auto& lora : lora_vec) {
            LOG_DEBUG("  LoRA: %s (%.2f)", lora.path, lora.multiplier);
        }
    }

    // Initialize generation parameters
    sd_img_gen_params_t gen_params;
    sd_img_gen_params_init(&gen_params);
    sdkit::ImageInputResources input_resources(gen_params);

    // Set loras
    gen_params.loras = lora_vec.empty() ? nullptr : lora_vec.data();
    gen_params.lora_count = static_cast<uint32_t>(lora_vec.size());

    gen_params.prompt = params.prompt.c_str();
    gen_params.negative_prompt = params.negative_prompt.empty() ? "" : params.negative_prompt.c_str();
    gen_params.clip_skip = effective_clip_skip;
    gen_params.width = params.width;
    gen_params.height = params.height;
    gen_params.batch_count = params.batch_count;
    gen_params.seed = params.seed < 0 ? static_cast<int64_t>(time(nullptr)) : params.seed;

    // Sample parameters
    gen_params.sample_params.sample_method = params.sampler;
    gen_params.sample_params.scheduler = params.scheduler;
    gen_params.sample_params.sample_steps = params.steps;
    gen_params.sample_params.guidance.txt_cfg = params.cfg_scale;
    apply_distilled_guidance(gen_params.sample_params, params.distilled_cfg_scale);
    const auto optimization_args = sampling_optimization_args(params.tome_ratio, params.negative_guidance_min_sigma);
    gen_params.sample_params.extra_sample_args = optimization_args.empty() ? nullptr : optimization_args.c_str();

    // img2img specific
    if (is_img2img && !params.init_image_base64.empty()) {
        gen_params.init_image = createInitImage(params);
        gen_params.mask_image = createMaskImage(params);
        gen_params.strength = params.strength;
    }

    // ControlNet specific
    sd_image_t control_image = {0, 0, 0, nullptr};
    if (!params.control_image_base64.empty() && !params.controlnet_model.empty()) {
        control_image = createControlImage(params);
        gen_params.control_image = control_image;
        gen_params.control_strength = params.control_strength;
        gen_params.control_net_type = params.control_net_type;
        LOG_INFO("Using ControlNet with strength %.2f and Union type %d",
                 params.control_strength,
                 static_cast<int>(params.control_net_type));
    }

    // ControlNet-LLLite uses the RGB condition image directly; preprocessing is
    // selected by the model (canny/depth/blur/etc.) and is intentionally left to
    // the caller.
    sd_image_t control_net_lllite_image = {0, 0, 0, nullptr};
    if (!params.control_net_lllite_image_base64.empty() && !params.control_net_lllite_model_path.empty()) {
        control_net_lllite_image = createControlNetLLLiteImage(params);
        gen_params.control_net_lllite_image = control_net_lllite_image;
        gen_params.control_net_lllite_strength = params.control_net_lllite_strength;
        gen_params.control_net_lllite_start_percent = params.control_net_lllite_start_percent;
        gen_params.control_net_lllite_end_percent = params.control_net_lllite_end_percent;
        LOG_INFO("Using ControlNet-LLLite with strength %.2f, range %.1f%%-%.1f%%",
                 params.control_net_lllite_strength,
                 params.control_net_lllite_start_percent,
                 params.control_net_lllite_end_percent <= 0.f ? 100.f : params.control_net_lllite_end_percent);
    }

    sd_image_t ip_adapter_image = {0, 0, 0, nullptr};
    if (!params.ip_adapter_image_base64.empty() && !params.ip_adapter_model_path.empty()) {
        ip_adapter_image = base64ToImage(params.ip_adapter_image_base64, 3);
        if (!ip_adapter_image.data) {
            throw std::runtime_error("Failed to decode IP-Adapter image");
        }
        gen_params.ip_adapter.image = ip_adapter_image;
        gen_params.ip_adapter.strength = params.ip_adapter_strength;
        gen_params.ip_adapter.start_percent = params.ip_adapter_start_percent;
        gen_params.ip_adapter.end_percent = params.ip_adapter_end_percent;
        LOG_INFO("Using native IP-Adapter with strength %.3f, range %.1f%%-%.1f%%",
                 params.ip_adapter_strength,
                 params.ip_adapter_start_percent,
                 params.ip_adapter_end_percent);
    }

    sd_image_t latent_interposer_source_image = {0, 0, 0, nullptr};
    if (params.latent_interposer_enabled) {
        gen_params.latent_interposer_enabled = true;
        gen_params.latent_interposer_source = params.latent_interposer_source;
        gen_params.latent_interposer_phase_x = params.latent_interposer_phase_x;
        gen_params.latent_interposer_phase_y = params.latent_interposer_phase_y;
        if (!params.latent_interposer_source_image_base64.empty()) {
            latent_interposer_source_image = createLatentInterposerSourceImage(params);
            gen_params.latent_interposer_source_image = latent_interposer_source_image;
        }
        LOG_INFO("Using staged Latent Interposer source %d with phase %d,%d",
                 static_cast<int>(params.latent_interposer_source),
                 params.latent_interposer_phase_x,
                 params.latent_interposer_phase_y);
    }

    // Reference images for vision-based models (Qwen, etc.)
    input_resources.references = createRefImages(params);
    auto& ref_images_vec = input_resources.references;
    std::string ref_image_args;
    if (!ref_images_vec.empty()) {
        gen_params.ref_images = ref_images_vec.data();
        gen_params.ref_images_count = static_cast<int>(ref_images_vec.size());
        if (!params.auto_resize_ref_image) {
            ref_image_args = "resize_before_vae=0";
            gen_params.ref_image_args = ref_image_args.c_str();
        }
        LOG_INFO("Using %d reference image(s)", gen_params.ref_images_count);
    }

    // A startup tiling flag is an installation-level memory safety requirement
    // and must not be disabled by the request schema's default false value.
    // Without the startup flag, the per-render UI option remains authoritative.
    bool vae_tiling_enabled = vae_tiling_;
    if (parsed_options && parsed_options.has("vae_tiling")) {
        if (parsed_options["vae_tiling"].t() == crow::json::type::True) {
            vae_tiling_enabled = true;
        } else if (!vae_tiling_ && parsed_options["vae_tiling"].t() == crow::json::type::False) {
            vae_tiling_enabled = false;
        }
    }
    configureVaeTiling(gen_params.vae_tiling_params, vae_tiling_enabled);

    // Generate images
    {
        std::lock_guard<std::mutex> interrupt_lock(interrupt_mutex_);
        if (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted) return {};
        sd_cancel_generation(sd_ctx_, SD_CANCEL_RESET);
        gen_params.preserve_cancel_state = true;
        active_generation_ctx_ = sd_ctx_;
        cancel_requested_ = false;
    }
    sdkit::ImageResultResources output_resources;
    auto& result = output_resources.images;
    auto& result_count = output_resources.count;
    const bool generation_succeeded = generate_image(sd_ctx_, &gen_params, &result, &result_count);
    const auto generation_finished_at = std::chrono::steady_clock::now();
    const double generation_seconds =
        std::chrono::duration<double>(generation_finished_at - request_started_at).count();
    LOG_INFO("Native image request completed in %.3fs (%d requested steps, previews %s every %d steps)",
             generation_seconds,
             params.steps,
             live_previews_enabled ? "enabled" : "disabled",
             live_preview_interval);
    bool generation_cancelled = false;
    {
        std::lock_guard<std::mutex> interrupt_lock(interrupt_mutex_);
        generation_cancelled = cancel_requested_;
        active_generation_ctx_ = nullptr;
    }

    input_resources.reset();

    if (generation_cancelled || (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted)) return {};

    if (!generation_succeeded || !result || result_count <= 0) {
        output_resources.reset();

        generation_state_guard.reset();

        if (generation_cancelled) {
            LOG_INFO("Image generation cancelled");
            return {};
        }

        LOG_ERROR("Image generation failed");

        // CUDA graph workspaces cannot be split between device and host
        // memory. Model parameters are already RAM-backed when offloading is
        // enabled, but VAE encode/decode may still require one monolithic CUDA
        // buffer. Rebuild this checkpoint with only the VAE runtime on CPU and
        // retry once; diffusion remains accelerated on the GPU.
        if (allow_ram_fallback && !image_vae_on_cpu_ && current_vae_uses_cpu_ == false) {
            cpu_vae_fallback_configuration_key_ = current_model_configuration_key_;
            LOG_WARNING("CUDA generation failed; retrying VAE encode/decode on CPU/RAM");
            lock.unlock();
            return generateInternal(params, is_img2img, task_id, false);
        }

        throw std::runtime_error("Image generation failed");
    }

    // Convert results to base64
    std::vector<std::string> result_images;
    result_images.reserve(static_cast<size_t>(result_count));
    for (int i = 0; i < result_count; i++) {
        if (!task_id.empty() && task_state_manager_->getTaskState(task_id).interrupted) return {};
        std::string img_base64 = imageToBase64(result[i]);
        if (img_base64.empty()) {
            throw std::runtime_error("Failed to encode generated image at index " + std::to_string(i));
        }
        result_images.push_back(std::move(img_base64));
    }

    output_resources.reset();

    generation_state_guard.reset();

    LOG_INFO("Generated %zu images successfully", result_images.size());

    return result_images;
}

sd_image_t ImageGenerator::createInitImage(const ImageGenerationParams& params) {
    sd_image_t init_image = base64ToImage(params.init_image_base64);
    if (!init_image.data) {
        throw std::runtime_error("Failed to decode init image");
    }

    if (!resizeImage(init_image, params.width, params.height, true)) {
        freeImage(init_image);
        throw std::runtime_error("Failed to resize init image");
    }

    return init_image;
}

sd_image_t ImageGenerator::createMaskImage(const ImageGenerationParams& params) {
    return prepareMaskImage(params.mask_base64, params.width, params.height,
                            params.mask_blur, params.inpainting_mask_invert);
}

sd_image_t ImageGenerator::createControlImage(const ImageGenerationParams& params) {
    sd_image_t control_image = {0, 0, 0, nullptr};

    if (params.control_image_base64.empty()) {
        return control_image;
    }

    // Decode control image from base64
    control_image = base64ToImage(params.control_image_base64);
    if (!control_image.data) {
        throw std::runtime_error("Failed to decode control image");
    }

    // Resize control image to match generation dimensions
    if (!resizeImage(control_image, params.width, params.height, true)) {
        freeImage(control_image);
        throw std::runtime_error("Failed to resize control image");
    }

    // Only Canny consumes an edge map generated by this backend. Other
    // semantic controls (depth, pose, segmentation, global/content, etc.) use
    // the supplied condition image directly.
    if (params.control_net_type == CONTROL_NET_TYPE_CANNY) {
        sd_image_t processed_image = image_filters_->applyControlNetFilter(control_image, "canny");
        if (!processed_image.data) {
            LOG_WARNING("Failed to apply ControlNet preprocessing to control image, using original");
        } else {
            freeImage(control_image);
            control_image = processed_image;
            LOG_INFO("Applied Canny preprocessing to ControlNet image");
        }
    }

    return control_image;
}

sd_image_t ImageGenerator::createControlNetLLLiteImage(const ImageGenerationParams& params) {
    sd_image_t image = base64ToImage(params.control_net_lllite_image_base64);
    if (!image.data) {
        throw std::runtime_error("Failed to decode ControlNet-LLLite image");
    }
    if (!resizeImage(image, params.width, params.height, true)) {
        freeImage(image);
        throw std::runtime_error("Failed to resize ControlNet-LLLite image");
    }
    return image;
}

sd_image_t ImageGenerator::createLatentInterposerSourceImage(const ImageGenerationParams& params) {
    sd_image_t image = base64ToImage(params.latent_interposer_source_image_base64);
    if (!image.data) {
        throw std::runtime_error("Failed to decode Furception latent source image");
    }
    if (!resizeImage(image, params.width, params.height, true)) {
        freeImage(image);
        throw std::runtime_error("Failed to resize Furception latent source image");
    }
    return image;
}

std::vector<sd_image_t> ImageGenerator::createRefImages(const ImageGenerationParams& params) {
    std::vector<sd_image_t> ref_images;
    sdkit::ImageListGuard refs_guard(ref_images);

    if (params.ref_images_base64.empty()) {
        return ref_images;  // Return empty vector if no ref images
    }

    LOG_INFO("Processing %zu reference image(s)", params.ref_images_base64.size());

    for (size_t i = 0; i < params.ref_images_base64.size(); i++) {
        if (params.ref_images_base64[i].empty()) {
            LOG_WARNING("Skipping empty reference image at index %zu", i);
            continue;
        }

        // Decode reference image from base64
        sd_image_t ref_image = base64ToImage(params.ref_images_base64[i]);
        sdkit::ImageBufferGuard current_guard(ref_image);
        if (!ref_image.data) {
            LOG_ERROR("Failed to decode reference image at index %zu", i);
            throw std::runtime_error("Failed to decode reference image at index " + std::to_string(i));
        }

        // Resize reference image if auto_resize_ref_image is enabled
        if (params.auto_resize_ref_image) {
            if (!resizeImage(ref_image, params.width, params.height, true)) {
                LOG_ERROR("Failed to resize reference image at index %zu", i);
                throw std::runtime_error("Failed to resize reference image at index " + std::to_string(i));
            }
        }

        LOG_DEBUG("Loaded reference image %zu: %ux%u channels", i, ref_image.width, ref_image.height,
                  ref_image.channel);
        ref_images.push_back(ref_image);
        ref_image = {}; // Ownership moved to the guarded list.
    }

    LOG_INFO("Successfully loaded %zu reference image(s)", ref_images.size());
    refs_guard.dismiss();
    return ref_images;
}

void ImageGenerator::freeImage(sd_image_t& image) {
    if (image.data) {
        free(image.data);  // Works for both stbi allocated and manually allocated memory
        image.data = nullptr;
    }
    image.width = 0;
    image.height = 0;
    image.channel = 0;
}
bool ImageGenerator::needsModelReload(const std::string& model_path) const {
    // If not initialized, we need to load
    if (!initialized_ || !sd_ctx_) {
        return true;
    }

    // If model path changed, we need to reload
    if (model_path != current_model_path_) {
        return true;
    }

    return false;
}

static void prepend_backend_assignment(std::string& spec, const char* assignment) {
    spec = spec.empty() ? assignment : std::string(assignment) + "," + spec;
}

static std::string merge_backend_assignments(const std::string& defaults,
                                             const std::string& request_overrides) {
    if (defaults.empty()) {
        return request_overrides;
    }
    if (request_overrides.empty()) {
        return defaults;
    }
    // The parser applies later module entries over earlier ones. Keep the
    // startup wildcard/device selection as the fallback, then layer the UI's
    // explicit per-module choices on top.
    return defaults + "," + request_overrides;
}

static std::string make_model_configuration_key(std::initializer_list<std::string> parts) {
    std::string key;
    for (const std::string& part : parts) {
        // Length-prefix each field so paths containing separators cannot make
        // two different configurations compare equal.
        key.append(std::to_string(part.size()));
        key.push_back(':');
        key.append(part);
        key.push_back(';');
    }
    return key;
}

bool ImageGenerator::ensureModelLoaded(const std::string& controlnet_model,
                                       const std::string& control_net_lllite_model_path,
                                       const std::string& ip_adapter_model_path,
                                       const std::string& ip_adapter_clip_vision_path,
                                       const std::string& latent_interposer_model_path,
                                       const std::string& furception_vae_path,
                                       const std::string& latent_interposer_encode_model_path,
                                       const std::string& latent_interposer_decode_model_path,
                                       sd_vae_format_t latent_interposer_vae_format,
                                       bool native_video_request,
                                       const std::string& request_compute_backend,
                                       const std::string& request_params_backend,
                                       const std::string& audio_vae_path,
                                       const std::string& embeddings_connectors_path,
                                       const std::string& load_task_id,
                                       const std::string& motion_module_path) {
    std::lock_guard<std::mutex> lock(mutex_);

    for (const auto& path : {audio_vae_path, embeddings_connectors_path, motion_module_path}) {
        if (!path.empty() && !fs::is_regular_file(path)) {
            throw std::invalid_argument("Video companion file not found: " + path);
        }
    }

    // Get options
    auto options_wvalue = options_manager_->getOptions();
    std::string options_json = options_wvalue.dump();
    auto options = crow::json::load(options_json);

    if (!options) {
        LOG_ERROR("Failed to load options");
        return false;
    }

    // Get model path from options
    std::string model_path;
    if (options.has("sd_model_checkpoint")) {
        std::string model_name = std::string(options["sd_model_checkpoint"].s());

        if (!model_name.empty()) {
            // Get full path from model manager
            ModelInfo model_info = model_manager_->getModelByName(model_name, ModelType::CHECKPOINT);
            if (!model_info.full_path.empty()) {
                model_path = model_info.full_path;
            } else {
                LOG_ERROR("Model not found: %s", model_name.c_str());
                return false;
            }
        } else {
            LOG_ERROR("No model selected. Please configure sd_model_checkpoint in options.");
            return false;
        }
    } else {
        LOG_ERROR("No model selected. Please configure sd_model_checkpoint in options.");
        return false;
    }

    // Automatic mode uses the configured SD1.x + SDXL pair instead of resolving
    // a per-request model. The native loader selects the compatible weights only
    // after identifying the base checkpoint family from its tensors.
    std::string controlnet_path_str;
    const bool automatic_control_net_requested = controlnet_model == AUTOMATIC_CONTROL_NET_MODEL;
    if (automatic_control_net_requested &&
        (control_net_sd1_path_.empty() || control_net_sdxl_path_.empty())) {
        LOG_ERROR("Automatic Uni / Union mode requires both ControlNet paths in System Settings");
        return false;
    }
    const bool use_automatic_control_net = automatic_control_net_requested;
    const std::string automatic_control_net_sd1_path =
        use_automatic_control_net ? control_net_sd1_path_ : std::string();
    const std::string automatic_control_net_sdxl_path =
        use_automatic_control_net ? control_net_sdxl_path_ : std::string();
    if (!controlnet_model.empty() && !automatic_control_net_requested) {
        ModelInfo controlnet_info = model_manager_->getModelByName(controlnet_model, ModelType::CONTROLNET);
        if (!controlnet_info.full_path.empty()) {
            controlnet_path_str = controlnet_info.full_path;
            LOG_INFO("Found ControlNet model: %s -> %s", controlnet_model.c_str(), controlnet_path_str.c_str());
        } else {
            LOG_WARNING("ControlNet model not found: %s", controlnet_model.c_str());
        }
    }

    // Collect additional modules for comparison
    std::string vae_path_str;
    std::string clip_l_path_str;
    std::string clip_g_path_str;
    std::string clip_vision_path_str;
    std::string t5xxl_path_str;
    std::string llm_path_str;

    if (options.has("forge_additional_modules")) {
        auto modules = options["forge_additional_modules"];
        if (modules.t() == crow::json::type::List) {
            for (size_t i = 0; i < modules.size(); i++) {
                std::string module_full_path = std::string(modules[i].s());
                if (module_full_path.empty()) {
                    continue;
                }

                LOG_DEBUG("Processing forge_additional_module: %s", module_full_path.c_str());

                // Inspect the model to determine its type
                std::string model_type = inspectModelType(module_full_path);

                if (model_type == "vae") {
                    vae_path_str = module_full_path;
                } else if (model_type == "clip_l") {
                    clip_l_path_str = module_full_path;
                } else if (model_type == "clip_g") {
                    clip_g_path_str = module_full_path;
                } else if (model_type == "t5xxl") {
                    t5xxl_path_str = module_full_path;
                } else if (model_type == "llm") {
                    llm_path_str = module_full_path;
                } else {
                    throw std::runtime_error("Cannot load companion model '" + module_full_path +
                        "': unsupported or unrecognized model format/type (" + model_type +
                        "). Select a compatible VAE or text encoder in Options.");
                }
            }
        }
    }

    if (options.has("uni_controlnet_clip_vision_path") &&
        options["uni_controlnet_clip_vision_path"].t() == crow::json::type::String) {
        clip_vision_path_str = std::string(options["uni_controlnet_clip_vision_path"].s());
    }
    if (!ip_adapter_clip_vision_path.empty()) {
        clip_vision_path_str = ip_adapter_clip_vision_path;
    }
    if (clip_vision_path_str.empty() && !controlnet_path_str.empty()) {
        std::string controlnet_name_lower = controlnet_path_str;
        std::transform(controlnet_name_lower.begin(),
                       controlnet_name_lower.end(),
                       controlnet_name_lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (controlnet_name_lower.find("uni-controlnet") != std::string::npos) {
            const fs::path auto_clip_path =
                "/mnt/84760EBC760EAECC/ControlNetPreprocessor/clip_vision/openai-clip-vit-large-patch14/model.safetensors";
            if (fs::is_regular_file(auto_clip_path)) {
                clip_vision_path_str = path_to_utf8(auto_clip_path);
                LOG_INFO("Using Uni-ControlNet CLIP vision model: %s", clip_vision_path_str.c_str());
            }
        }
    }

    std::string lora_dir_str = model_manager_->getLoraDir();
    std::string embeddings_dir_str = model_manager_->getEmbeddingsDir();
    const bool use_cpu_text_encoder = (!native_video_request && image_clip_on_cpu_) ||
                                      (native_video_request && video_clip_on_cpu_);
    const bool offload_params_to_cpu = offload_to_cpu_ ||
                                       (native_video_request && video_offload_to_cpu_);
    const bool use_mmap_weights = mmap_weights_ ||
                                  (native_video_request && video_mmap_weights_);
    const bool use_stream_layers = stream_layers_ ||
                                   (native_video_request && video_stream_layers_);
    const std::string effective_compute_backend =
        merge_backend_assignments(compute_backend_, request_compute_backend);
    const std::string model_configuration_key = make_model_configuration_key({
        native_video_request ? "video" : "image",
        effective_compute_backend,
        request_params_backend,
        model_path,
        vae_path_str,
        clip_l_path_str,
        clip_g_path_str,
        clip_vision_path_str,
        t5xxl_path_str,
        llm_path_str,
        audio_vae_path,
        embeddings_connectors_path,
        motion_module_path,
        controlnet_path_str,
        automatic_control_net_sd1_path,
        automatic_control_net_sdxl_path,
        control_net_lllite_model_path,
        ip_adapter_model_path,
        latent_interposer_model_path,
        latent_interposer_encode_model_path,
        latent_interposer_decode_model_path,
        std::to_string(static_cast<int>(latent_interposer_vae_format)),
        furception_vae_path,
        embeddings_dir_str,
        use_cpu_text_encoder ? "clip-cpu" : "clip-default",
        image_clip_vision_on_cpu_ ? "clip-vision-cpu" : "clip-vision-default",
        image_ip_adapter_on_cpu_ ? "ip-adapter-cpu" : "ip-adapter-default",
        offload_params_to_cpu ? "params-cpu" : "params-default",
        use_mmap_weights ? "mmap" : "no-mmap",
        use_stream_layers ? "stream" : "no-stream",
    });
    const bool use_cpu_vae = (!native_video_request && image_vae_on_cpu_) ||
                             (native_video_request && video_vae_on_cpu_) ||
                             (!native_video_request && !cpu_vae_fallback_configuration_key_.empty() &&
                              model_configuration_key == cpu_vae_fallback_configuration_key_);

    // Check if we need to reload the model (check all paths including controlnet)
    bool needs_reload = !initialized_ || !sd_ctx_ || model_configuration_key != current_model_configuration_key_ ||
                        model_path != current_model_path_ ||
                        vae_path_str != current_vae_path_ || clip_l_path_str != current_clip_l_path_ ||
                        clip_g_path_str != current_clip_g_path_ ||
                        clip_vision_path_str != current_clip_vision_path_ ||
                        t5xxl_path_str != current_t5xxl_path_ ||
                        llm_path_str != current_llm_path_ || controlnet_path_str != current_controlnet_path_ ||
                        automatic_control_net_sd1_path != current_control_net_sd1_path_ ||
                        automatic_control_net_sdxl_path != current_control_net_sdxl_path_ ||
                        control_net_lllite_model_path != current_control_net_lllite_path_ ||
                        ip_adapter_model_path != current_ip_adapter_path_ ||
                        latent_interposer_model_path != current_latent_interposer_path_ ||
                        latent_interposer_encode_model_path != current_latent_interposer_encode_path_ ||
                        latent_interposer_decode_model_path != current_latent_interposer_decode_path_ ||
                        latent_interposer_vae_format != current_latent_interposer_vae_format_ ||
                        furception_vae_path != current_furception_vae_path_ ||
                        embeddings_dir_str != current_embeddings_dir_ ||
                        use_cpu_vae != current_vae_uses_cpu_ ||
                        use_cpu_text_encoder != current_text_encoder_uses_cpu_ ||
                        offload_params_to_cpu != current_params_offloaded_to_cpu_ ||
                        use_mmap_weights != current_mmap_weights_ ||
                        use_stream_layers != current_stream_layers_;

    if (!needs_reload) {
        LOG_DEBUG("Model already loaded: %s", model_path.c_str());
        return true;
    }

    LOG_INFO("Model change detected, loading new model: %s", model_path.c_str());

    // Free old context if exists
    if (sd_ctx_) {
        LOG_INFO("Freeing old SD context for model switch");
        free_sd_ctx(sd_ctx_);
        sd_ctx_ = nullptr;
        initialized_ = false;
    }

    // Initialize with new model (mutex already held, don't call initialize which would deadlock)
    sd_set_log_callback(sd_log_cb, nullptr);

    if (model_path.empty()) {
        LOG_ERROR("Model path is empty");
        return false;
    }

    LOG_INFO("Initializing SD context with model: %s", model_path.c_str());

    // Initialize context parameters
    sd_ctx_params_t params;
    sd_ctx_params_init(&params);

    // Match the familiar WebUI precision controls while using the native
    // stable-diffusion.cpp weight-type overrides. A global F32 override also
    // includes the VAE, while the selective rule keeps all other components
    // at the checkpoint's stored precision.
    static constexpr const char* FULL_PRECISION_VAE_TENSOR_RULES =
        "(^|\\.)vae\\.|first_stage_model=f32";
    if (no_half_) {
        params.wtype = SD_TYPE_F32;
        LOG_WARNING("No-half model mode enabled: all model weights will be converted to F32 (high memory use)");
        if (no_half_vae_) {
            LOG_INFO("No-half VAE mode is also enabled; the global F32 model override already includes VAE weights");
        }
    } else if (no_half_vae_) {
        params.tensor_type_rules = FULL_PRECISION_VAE_TENSOR_RULES;
        LOG_INFO("No-half VAE mode enabled: VAE weights will be converted to F32");
    }

    // Check if we have additional modules (VAE, CLIP, etc.)
    bool has_additional_modules =
        !clip_l_path_str.empty() || !clip_g_path_str.empty() || !t5xxl_path_str.empty() || !llm_path_str.empty();

    if (has_additional_modules) {
        if (isFullCheckpoint(model_path)) {
            // Keep embedded VAE and secondary text encoders. The separately
            // loaded module overwrites the matching tensor namespace only.
            LOG_INFO("Using additional modules with a full checkpoint container");
            params.model_path = model_path.c_str();
            params.diffusion_model_path = nullptr;
        } else {
            LOG_INFO("Using additional modules with a standalone diffusion model");
            params.model_path = nullptr;
            params.diffusion_model_path = model_path.c_str();
        }
    } else {
        // Standard loading from checkpoint
        params.model_path = model_path.c_str();
        params.diffusion_model_path = nullptr;
    }

    params.vae_path = vae_path_str.empty() ? nullptr : vae_path_str.c_str();
    // stable-diffusion.cpp normally enables its overflow-safe Conv2D scaling
    // for the VAE embedded in an SDXL checkpoint, but disables it as soon as
    // an external VAE is supplied. Low-precision SDXL/PonyXL VAEs can then
    // overflow during decode and produce a blank image. The library still
    // gates this flag on SDXL internally, so enabling it for an external VAE
    // does not alter SD1, SD2, SD3, or Flux decoding.
    params.force_sdxl_vae_conv_scale = !vae_path_str.empty();
    params.clip_l_path = clip_l_path_str.empty() ? nullptr : clip_l_path_str.c_str();
    params.clip_g_path = clip_g_path_str.empty() ? nullptr : clip_g_path_str.c_str();
    params.clip_vision_path = clip_vision_path_str.empty() ? nullptr : clip_vision_path_str.c_str();
    params.ip_adapter_path = ip_adapter_model_path.empty() ? nullptr : ip_adapter_model_path.c_str();
    params.t5xxl_path = t5xxl_path_str.empty() ? nullptr : t5xxl_path_str.c_str();
    params.llm_path = llm_path_str.empty() ? nullptr : llm_path_str.c_str();
    params.audio_vae_path = audio_vae_path.empty() ? nullptr : audio_vae_path.c_str();
    params.embeddings_connectors_path = embeddings_connectors_path.empty() ? nullptr : embeddings_connectors_path.c_str();
    params.motion_module_path = motion_module_path.empty() ? nullptr : motion_module_path.c_str();
    params.taesd_path = nullptr;
    params.control_net_path = controlnet_path_str.empty() ? nullptr : controlnet_path_str.c_str();
    params.control_net_sd1_path = automatic_control_net_sd1_path.empty() ? nullptr : automatic_control_net_sd1_path.c_str();
    params.control_net_sdxl_path = automatic_control_net_sdxl_path.empty() ? nullptr : automatic_control_net_sdxl_path.c_str();
    params.control_net_lllite_path = control_net_lllite_model_path.empty() ? nullptr : control_net_lllite_model_path.c_str();
    params.latent_interposer_path = latent_interposer_model_path.empty() ? nullptr : latent_interposer_model_path.c_str();
    params.latent_interposer_encode_path = latent_interposer_encode_model_path.empty() ? nullptr : latent_interposer_encode_model_path.c_str();
    params.latent_interposer_decode_path = latent_interposer_decode_model_path.empty() ? nullptr : latent_interposer_decode_model_path.c_str();
    params.vae_format = latent_interposer_vae_format;
    params.furception_vae_path = furception_vae_path.empty() ? nullptr : furception_vae_path.c_str();

    // Build embeddings
    std::map<std::string, std::string> embedding_map;
    std::vector<sd_embedding_t> embedding_vec;
    buildEmbeddingMap(embeddings_dir_str, embedding_map);

    if (!embedding_map.empty()) {
        embedding_vec.reserve(embedding_map.size());
        for (const auto& kv : embedding_map) {
            sd_embedding_t item;
            item.name = kv.first.c_str();
            item.path = kv.second.c_str();
            embedding_vec.emplace_back(item);
        }
        params.embeddings = embedding_vec.data();
        params.embedding_count = static_cast<uint32_t>(embedding_vec.size());
        LOG_INFO("Loading %zu embedding(s)", embedding_vec.size());
    } else {
        params.embeddings = nullptr;
        params.embedding_count = 0;
    }

    // Log what we're loading
    if (!vae_path_str.empty()) {
        LOG_INFO("Loading VAE model: %s", vae_path_str.c_str());
    }
    if (!clip_l_path_str.empty()) {
        LOG_INFO("Loading CLIP-L model: %s", clip_l_path_str.c_str());
    }
    if (!clip_g_path_str.empty()) {
        LOG_INFO("Loading CLIP-G model: %s", clip_g_path_str.c_str());
    }
    if (!clip_vision_path_str.empty()) {
        LOG_INFO("Loading CLIP vision model: %s", clip_vision_path_str.c_str());
    }
    if (!t5xxl_path_str.empty()) {
        LOG_INFO("Loading T5XXL model: %s", t5xxl_path_str.c_str());
    }
    if (!llm_path_str.empty()) {
        LOG_INFO("Loading LLM model: %s", llm_path_str.c_str());
    }
    if (!controlnet_path_str.empty()) {
        LOG_INFO("Loading ControlNet model: %s", controlnet_path_str.c_str());
    }
    if (use_automatic_control_net) {
        LOG_INFO("Automatic ControlNet routing enabled (SD1.x: %s, SDXL: %s)",
                 automatic_control_net_sd1_path.c_str(),
                 automatic_control_net_sdxl_path.c_str());
    }
    if (!control_net_lllite_model_path.empty()) {
        LOG_INFO("Loading ControlNet-LLLite model: %s", control_net_lllite_model_path.c_str());
    }
    if (!ip_adapter_model_path.empty()) {
        LOG_INFO("Loading native IP-Adapter model: %s", ip_adapter_model_path.c_str());
    }
    if (!latent_interposer_model_path.empty()) {
        LOG_INFO("Loading Latent Interposer model: %s", latent_interposer_model_path.c_str());
    }
    if (!latent_interposer_encode_model_path.empty()) {
        LOG_INFO("Loading Encode Latent Interposer: %s", latent_interposer_encode_model_path.c_str());
    }
    if (!latent_interposer_decode_model_path.empty()) {
        LOG_INFO("Loading Decode Latent Interposer: %s", latent_interposer_decode_model_path.c_str());
    }
    if (!furception_vae_path.empty()) {
        LOG_INFO("Loading Furception latent VAE: %s", furception_vae_path.c_str());
    }
    if (!lora_dir_str.empty()) {
        LOG_DEBUG("LoRA model directory: %s", lora_dir_str.c_str());
    }
    if (!embeddings_dir_str.empty()) {
        LOG_DEBUG("Embeddings directory: %s", embeddings_dir_str.c_str());
    }

    // Set RNG type
    params.rng_type = CUDA_RNG;

    // Apply CLI parameters for SD context
    std::string backend = effective_compute_backend;
    std::string model_args;
    const std::string backend_params =
        merge_backend_assignments(offload_params_to_cpu ? "*=cpu" : "", request_params_backend);
    if (use_cpu_text_encoder) {
        prepend_backend_assignment(backend, "te=cpu");
    }
    if (!native_video_request && image_clip_vision_on_cpu_) {
        prepend_backend_assignment(backend, "clipvision=cpu");
    }
    if (!native_video_request && image_ip_adapter_on_cpu_) {
        prepend_backend_assignment(backend, "ipadapter=cpu");
    }
    if (use_cpu_vae) {
        prepend_backend_assignment(backend, "vae=cpu");
    }
    if (control_net_cpu_) {
        prepend_backend_assignment(backend, "controlnet=cpu");
    }

    params.backend = backend.c_str();
    params.params_backend = backend_params.c_str();
    if (chroma_disable_dit_mask_) {
        model_args = "chroma_use_dit_mask=0";
        params.model_args = model_args.c_str();
    }
    // CPU offload used to allocate a second, fully committed copy of the
    // checkpoint in host memory. A read-only mapping gives ggml the same
    // params-backend storage while letting the kernel reclaim clean model
    // pages under memory pressure. Converted tensors still fall back to an
    // allocated buffer, as handled by ModelManager.
    params.enable_mmap = use_mmap_weights;
    params.keep_compute_params = keep_model_loaded_;
    // Keep one params-backend copy of every registered component. This turns
    // the checkpoint into a real model-context cache: the diffusion model,
    // text encoders, and VAE are read together at model load and subsequent
    // stages/generations only stage their already-cached tensors.
    params.eager_load = keep_model_loaded_;
    params.flash_attn = flash_attention_;
    params.diffusion_flash_attn = diffusion_fa_;
    params.diffusion_sage_attn = sage_attention_;
    params.stream_layers = use_stream_layers;

    if (use_cpu_vae) {
        const char* reason = native_video_request ? "native video"
                                                   : (image_vae_on_cpu_ ? "image generation"
                                                                        : "automatic CUDA fallback");
        LOG_INFO("VAE compute will use CPU/RAM (%s)", reason);
    }
    if (offload_params_to_cpu) {
        LOG_INFO("%s parameters default to CPU offload unless overridden by a device profile",
                 native_video_request && video_offload_to_cpu_ && !offload_to_cpu_ ? "Native video" : "Model");
    }
    if (use_mmap_weights) {
        LOG_INFO("Model weights will use reclaimable read-only mmap storage");
    }
    if (keep_model_loaded_ && !use_stream_layers) {
        LOG_INFO("Model components will be preloaded and staged weights kept resident until model switch");
    } else if (keep_model_loaded_) {
        LOG_INFO("Denoiser streaming disables eager load and retained accelerator staging; host parameters can be reused");
    }
    if (diffusion_fa_ || flash_attention_) {
        LOG_INFO("Flash attention pipeline enabled for compatible model components");
    }
    if (sage_attention_) {
        LOG_INFO("Native SageAttention SM80 preference enabled with automatic ggml fallback");
    }
    if (use_stream_layers) {
        LOG_INFO("%s denoiser streaming requested; native backend checks device and graph suitability",
                 native_video_request ? "Native video" : "Image");
    }
    if (control_net_cpu_) {
        LOG_INFO("ControlNet will be kept on CPU");
    }
    if (use_cpu_text_encoder) {
        LOG_INFO("%s text encoder will be kept on CPU", native_video_request ? "Native video" : "Image");
    }
    if (!native_video_request && image_clip_vision_on_cpu_) {
        LOG_INFO("CLIP Vision will be kept on CPU");
    }
    if (!native_video_request && image_ip_adapter_on_cpu_) {
        LOG_INFO("IP-Adapter projection will be kept on CPU; diffusion attention weights remain with diffusion");
    }
    if (chroma_disable_dit_mask_) {
        LOG_INFO("DiT mask disabled for Chroma models");
    }

    // Create SD context
    struct LoadCancellation {
        TaskStateManager* manager;
        const std::string& task;
    } load_cancellation{task_state_manager_.get(), load_task_id};
    params.load_cancel_user_data = &load_cancellation;
    params.load_cancel_callback = [](void* data) -> bool {
        const auto& state = *static_cast<LoadCancellation*>(data);
        return state.manager && !state.task.empty() &&
               state.manager->getTaskState(state.task).interrupted;
    };
    if (!load_task_id.empty()) task_state_manager_->updateTaskPhase(load_task_id, "loading", 0, 0);
    params.load_progress_callback = [](int current, int total, void* data) {
        const auto& state = *static_cast<LoadCancellation*>(data);
        if (state.manager && !state.task.empty()) state.manager->updateTaskPhase(state.task, "loading", current, total);
    };
    sd_ctx_ = new_sd_ctx(&params);
    if (sd_ctx_ && !load_task_id.empty()) task_state_manager_->updateTaskPhase(load_task_id, "preparing", 0, 0);
    if (!sd_ctx_) {
        LOG_ERROR("Failed to create SD context");
        return false;
    }

    // Track currently loaded model paths
    current_model_path_ = model_path;
    current_vae_path_ = vae_path_str;
    current_clip_l_path_ = clip_l_path_str;
    current_clip_g_path_ = clip_g_path_str;
    current_clip_vision_path_ = clip_vision_path_str;
    current_t5xxl_path_ = t5xxl_path_str;
    current_llm_path_ = llm_path_str;
    current_taesd_path_ = "";
    current_lora_model_dir_ = lora_dir_str;
    current_embeddings_dir_ = embeddings_dir_str;
    current_controlnet_path_ = controlnet_path_str;
    current_control_net_sd1_path_ = automatic_control_net_sd1_path;
    current_control_net_sdxl_path_ = automatic_control_net_sdxl_path;
    current_control_net_lllite_path_ = control_net_lllite_model_path;
    current_ip_adapter_path_ = ip_adapter_model_path;
    current_latent_interposer_path_ = latent_interposer_model_path;
    current_latent_interposer_encode_path_ = latent_interposer_encode_model_path;
    current_latent_interposer_decode_path_ = latent_interposer_decode_model_path;
    current_latent_interposer_vae_format_ = latent_interposer_vae_format;
    current_furception_vae_path_ = furception_vae_path;
    current_model_configuration_key_ = model_configuration_key;
    current_vae_uses_cpu_ = use_cpu_vae;
    current_text_encoder_uses_cpu_ = use_cpu_text_encoder;
    current_params_offloaded_to_cpu_ = offload_params_to_cpu;
    current_mmap_weights_ = use_mmap_weights;
    current_stream_layers_ = use_stream_layers;

    initialized_ = true;
    LOG_INFO("SD context initialized successfully");

    return true;
}
