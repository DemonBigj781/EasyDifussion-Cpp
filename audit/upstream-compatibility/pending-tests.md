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
