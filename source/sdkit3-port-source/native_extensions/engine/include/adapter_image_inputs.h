#pragma once
#include "stable-diffusion.h"
void freeImage(sd_image_t& image);
namespace sdkit {
// Adapter owns extended input descriptors, not upstream parameter layout.
struct AdapterImageInputs {
    sd_image_t init_image{}, mask_image{}, control_image{}, control_net_lllite_image{};
    struct { sd_image_t image{}; } ip_adapter;
    sd_image_t latent_interposer_source_image{};
    sd_image_t* ref_images = nullptr;
    int ref_images_count = 0;
};
}
