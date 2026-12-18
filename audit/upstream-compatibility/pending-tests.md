# Pending tests

- [ ] Build SM72 CUDA 11.4 and SM86 separately; disable unsupported optional kernels.
- [ ] Compare CPU/CUDA/Vulkan/SYCL attention, shared masks, convolution, GroupNorm, activations and padding.
- [ ] Verify Vulkan Shaderc static/shared and offline builds; cold/warm cache latency.
- [ ] Test child schedulers sequentially, graph invalidation, growth, destruction and synchronization.
- [ ] Audit pinned memory registration, prefetch, scratch buffers and VAE OOM retry ownership.
- [ ] Validate GGML enum holes, extension symbols, BF16 capabilities and exact dependency hashes.
- [ ] Round-trip GGUF dimensions and mixed-dtype Safetensors alignment.
- [ ] Test multimedia errors across C adapter boundaries and decoder formats.
- [ ] Verify RPC protocol matching if adopted.

No tests are marked complete without recorded evidence.

### Added 2026-12-16

- [ ] Verify standalone GGML 1.3.0 child scheduler symbols in isolated cross-engine link; do not assume version compatibility.
- [ ] Protect persistent MoE expert cache borrowing scheduler workspace; test prefill/decode and cross-engine handoff, disable sharing if cache active.
- [ ] Verify SSM_CONV output dtype follows sx, GATED_DELTA_NET BF16/F32 contract, bytes and strides.
- [ ] Test CPU quantized/asymmetric K/V tiled attention and updated per-thread scratch allocation.
- [ ] Check SYCL VRAM refusal and old/new environment variable precedence on supported devices; fallback on allocation error.
- [ ] Test large Vulkan fused Snake dispatch and shader cache invalidation if adopted.
- [ ] If RPC adopted, regression-test server graph cache eviction after freeing buffers.

### Added 2026-12-17

- [ ] Verify quantization struct sizeof/offsetof and default params across matching native libraries; run quantization smoke test.
- [ ] Validate Vulkan codegen source lists, Shaderc export, alignment, dynamic batches, cache/fallback and explicit debug SPIR-V validation.
- [ ] Test cross-device staging lifetime and same-device concurrent context fences with performance logging.
- [ ] Compare CUDA independent/aliased MLA K/V and short-K one-token expert row bounds with CPU; test skipped experts.
- [ ] Test per-device MoE cache mapping, unified KV reserve growth and zero-size allocator coalescing; constrain RAM during mmap prefetch.
- [ ] Test CPU inactive branches, invalid MoE LoRA expert counts and IDs; SYCL scalar transpose and internal-op gating; Vulkan IQ1_M old/new dispatch and Intel quantized K/V scratch.


### Added 2026-12-18

- [ ] Test NextN/MTP vs normal embedding width and warmup without tensor overread.
- [ ] Verify llama-ext memory-breakdown layout and shareability queries; test no-alloc fit, manual overrides, cgroup caps, integrated/discrete memory budget and handoff.
- [ ] Inventory cpp-httplib versions and TLS definitions before embedding HTTP components; test progress and cancellation.
- [ ] Test oneAPI SYCL 2020 barriers, AOT DPAS gating and graph-record threshold with dynamic shapes.
- [ ] Test CUDA indexed bias per head and private attention build integration on SM72/SM86.
- [ ] Check Shaderc CMake cache isolation and update grouped upstream test harness import if used.
- [ ] If adopting service/example server, test lifecycle, offline downloads, authorization and cancellation.
