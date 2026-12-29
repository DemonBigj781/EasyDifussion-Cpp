# Upstream compatibility audit

Historical reports are condensed from the December 11–15 chat audits, not independently revalidated in this documentation pass. No hardware or ABI tests were performed. Keep exact commit pins; do not upgrade production dependencies based on this audit alone.

- [Compatibility matrix](compatibility-matrix.md)
- [Dependency pins](dependency-pins.md)
- [Pending tests](pending-tests.md)
- [Resolved issues](resolved-issues.md)
- Reports: [11](reports/2026-12-11.md), [12](reports/2026-12-12.md), [13](reports/2026-12-13.md), [14](reports/2026-12-14.md), [15](reports/2026-12-15.md).

Priority: shared GGML child schedulers, CUDA 11.4 preservation, Vulkan Shaderc build requirements, memory ownership and enum compatibility. Future audits should record exact revisions, source links, severity, evidence and tests; notify only on material changes.

Latest audit: [2026-12-16](reports/2026-12-16.md). Standalone GGML 1.3.0 now includes shared scheduler APIs; llama.cpp 1.2.0 adds a potential workspace-ownership conflict with persistent MoE caching. Published pins unchanged.

Latest audit: [2026-12-17](reports/2026-12-17.md). New quantization struct layout, Vulkan codegen/linkage and transfer lifetime fixes, CUDA expert/attention correctness and resource ownership changes. Standalone GGML and published project pins unchanged.


### December 18, 2026 update

[Latest report: 2026-12-18](reports/2026-12-18.md) — 41 new commits, standalone GGML unchanged. Key findings: MoE memory-fit extension layout and shareability API, NextN embedding width correction, cpp-httplib 0.71.0 integration, SYCL AOT and CUDA attention changes. Retain production pins; tests pending.


### 2026-12-19 update

[Daily report](reports/2026-12-19.md): 57 upstream commits; priority is deferred diffusion submissions and fork-specific GGML extensions, tensor-split pool exclusion, GPU VAE fallback and device memory placement. Existing project pins unchanged; hardware tests pending.


### 2026-12-20 update

[Daily report](reports/2026-12-20.md): 41 new upstream commits. Priority: SageAttention capability gates, Vulkan device-loss recovery and graph replay, device-backed multimodal embeddings, streamed weight budget and BF16 build changes. Standalone GGML and published project pins unchanged; tests pending.

### 2026-12-21 update

[Daily report](reports/2026-12-21.md): 26 upstream commits. Priority: explicit diffusion preloading API, older CUDA driver and x86 compiler fixes, default MoE cache warmup/projector reserves, meta graph optimization and new CUDA numeric paths. Published pins and standalone GGML unchanged; tests pending.

## December 22 update

[Report](reports/2026-12-22.md): Main now has explicit source gitlinks and isolated candidate staging. Prioritize CUDA MMQ Volta layout tests, llama context-params ABI and mapped KV resource budgets, and recoverable SD allocation behavior. GGML 1.3.0 unchanged; no new hardware qualification by this audit.

## December 23 update

[Report](reports/2026-12-23.md): 50 upstream commits; priorities are mapped file ranges and reader/transfer ownership, CUDA aligned GEMM and grouped Volta+ MMVQ, Vulkan copy synchronization and FP8 capability gates, cpp-httplib 0.72.0 and degenerate SYCL OUT_PROD. Main/Theory pins and standalone GGML 1.3.0 unchanged. No new project qualification.

### 2026-12-24

[Daily report](reports/2026-12-24.md): 45 new upstream commits plus one SD GGML fork commit; Vulkan quantized attention, segmentation and convolution fallback, shared allocator and embedding ownership, CUDA non-CUB kernels and optional HGGC discovery. Pins unchanged; hardware qualification pending.

### 2026-12-25

[Daily report](reports/2026-12-25.md): 26 new upstream commits; CPU softmax planner/kernel contract, MoE host-expert mmap policy, SYCL local memory correctness and optional Xe2 attention, SD conditional graph/extension and VAE cache contracts, pooled embedding range API. Main/Theory pins and standalone GGML unchanged; no hardware qualification.


### 2026-12-26

[Daily report](reports/2026-12-26.md): 40 top-level upstream commits; SD fork sync adds 522 ancestry commits including historical imports (partial review). Priority: fork GGML 1.3.0 ABI/extension isolation, graph dry-run memory estimation and empty-result contract, CUDA/NVML and optional media builds, Vulkan on-demand shaders, SYCL indexed KV and buffer reuse. Actual project pins and standalone GGML unchanged; no hardware qualification.


### 2026-12-27

[Daily report](reports/2026-12-27.md): 24 upstream commits; SD source-build F16-only KV FlashAttention default requires explicit shared-GGML configuration, automatic shared input retention and dry-run overlap fix, SYCL same-device copy hang mitigation and Xe2 dispatch, CUDA/Vulkan kernel changes, LoRA and MoE fit recovery. Actual pins and standalone GGML unchanged. No hardware qualification.

## 2026-12-28 audit

[Daily report](reports/2026-12-28.md): 23 new top-level commits and one SD fork commit; native context ABI, CUDA build/compiler fixes, scheduler reservation and SYCL gates. Pins unchanged; no hardware tests.

## 2026-12-29 audit

[Daily report](reports/2026-12-29.md): 48 new llama.cpp commits; SD and standalone GGML unchanged. Highest priorities: host expert-cache tier and context ABI, Volta attention dispatch, Vulkan Shaderc probe and buffer ownership, SYCL/CPU correctness, KV state and GGUF alignment. Published pins unchanged; no hardware qualification.
