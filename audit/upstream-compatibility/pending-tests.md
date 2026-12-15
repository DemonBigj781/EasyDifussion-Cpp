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