# Compatibility matrix

All proposed tests are unverified on hardware.

| Target | Constraint / risk | Gate |
|---|---|---|
| Xavier SM72 | JetPack 5 CUDA 11.4; optional CUDA 12 attention unavailable | Clean build and fallback |
| RTX 3090 SM86 | BF16 candidate; no native FP8 Tensor Cores | Numerical and memory tests |
| Vulkan | Runtime Shaderc, CMake 3.22.1, static/shared restrictions | Offline build and cold/warm tests |
| Intel SG1/SYCL | Do not assume XMX | Non-XMX build, GroupNorm and convolution |
| CPU | Numerical reference | Compare every backend |
| Unified middleware | Mixed GGML symbols, types, scheduler ownership | Exact matching headers and libraries; ABI checks |
