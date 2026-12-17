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

### 2026-12-16 additions

| Target | New compatibility gate |
|---|---|
| Unified GGML | 1.3.0 includes child schedulers; protect persistent MoE cache from workspace reuse |
| Xavier / RTX 3090 | SSM_CONV dtype contract and new CUDA MoE dispatch; compile SM72 CUDA 11.4 separately |
| CPU | Asymmetric quantized K/V and planner scratch sizing |
| SYCL | Per-tile PVC memory budget and allocation refusal; SG1 unverified |
| Vulkan | Large fused Snake dispatch and push-constant cache consistency |

See [report](reports/2026-12-16.md); no project-level tests passed or claimed.

### 2026-12-17 additions

| Target | New compatibility gate |
|---|---|
| Native quantization | Rebuild for changed llama_model_quantize_params layout |
| Vulkan | Runtime epilogue codegen, Shaderc export, 128-byte alignment, copy lifetimes and context fences |
| CUDA SM72/SM86 | Independent K/V MLA and one-column expert row bounds |
| Unified resources | Per-device MoE bindings, KV reserve growth, zero-size allocator and mmap prefetch |
| CPU / SYCL | Compute-flag planner, LoRA validation, scalar transpose and custom-op gating |

See [report](reports/2026-12-17.md); project testing outstanding.
