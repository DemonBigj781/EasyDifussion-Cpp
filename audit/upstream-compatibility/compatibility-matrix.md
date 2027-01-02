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


### 2026-12-18 additions

| Target | New conditional integration risk | Gate |
|---|---|---|
| Shared middleware | MoE memory-breakdown extension layout and borrow/shareability APIs; NextN width differs from output embedding | Matching headers and exact libraries; independent width and memory-budget tests |
| Xavier / RTX 3090 | MoE automatic fit may conflict with global engine reservations; indexed-bias FA dispatch | CUDA 11.4 SM72 and SM86 builds, reference correctness, integrated vs discrete RAM accounting |
| Intel SYCL | AOT DPAS guard, SYCL 2020 barriers, optional graph recording threshold | Actual oneAPI and SG1/non-XMX build; graph stability tests |
| Vulkan | Shaderc IR check cache override | Isolated CMake settings and explicit validation |
| Embedded HTTP/UI | cpp-httplib 0.71.0 progress API replacement | Inventory versions, avoid duplicate symbols and test callbacks |

See [report](reports/2026-12-18.md); no hardware verification.


### 2026-12-19 additions

| Target | New conditional integration risk | Gate |
|---|---|---|
| Shared middleware | SD fork-specific deferred submissions; llama tensor split excludes sharing; first-reserve KV recreation | Feature gate, event/ownership checks, separate tensor-split pools, no pre-reserve KV pointers |
| Xavier / RTX 3090 | GPU VAE tiles require bundled extensions; FP32 workspace, CUDA row-to-layer fallback in SD | Host tiling and CPU fallback; SM72 CUDA 11.4 and SM86 builds; effective placement |
| Vulkan | Transfer events, CM2 batch alignment and 16 MiB scratch growth | Queue lifetime, odd strides, device limits and actual allocated capacity |
| SYCL / CPU | Mixed precision, permuted GEMV, opt-in fast communication; ARM SVE Q4_K | SG1/non-XMX, non-SVE Xavier CPU, reference comparisons |

See [report](reports/2026-12-19.md); no hardware verification.


### 2026-12-20 additions

| Target | Conditional integration risk | Gate |
|---|---|---|
| Xavier / RTX 3090 | Explicit Sage versions and optional toolkit/architecture gates | SM72 CUDA 11.4 standard attention; SM86 Sage1 only with CUDA 12+ and matching fork; reject unavailable modes |
| Vulkan | Device loss status, graph replay, BF16 shader features | Error propagation, device cleanup, replay opt-out, exact shader compiler and capability checks |
| Unified middleware | Device-backed multimodal embeddings, cached graph buffer ownership, streamed weight budgets | Exact extension symbols, callback and allocation lifetime, synchronized cross-engine handoff |
| CPU / CUDA | Exact GELU tail, MMQ tile requantization and normalization launch bounds | CPU reference and architecture-specific dispatch checks |
| SYCL | No material new gate | Retain existing oneAPI and non-XMX tests |

See [report](reports/2026-12-20.md); no hardware verification.

### 2026-12-21 additions

| Target | Conditional integration risk | Gate |
|---|---|---|
| SD library and middleware | Explicit preload API; eager server startup changes | Symbol probe, lazy fallback, load failure and readiness tests |
| Xavier / RTX 3090 | CUDA driver/runtime distinction, host callbacks, small-K and IQ2 tile paths | Actual CUDA 11.4 SM72 and SM86 builds, precision and callback tests |
| x86 Linux Mint | GCC AMX header conflict with nvcc | Test installed compiler/toolkit pair |
| Unified resources | Default MoE cache warmup; mmproj margin; meta scratch remap | Reserve all engines before fitting, isolate split pools, test graph ownership and cold-load budgets |
| Attention abstraction | HIP Sage capability expansion | Backend-specific gates, no new mandatory HIP dependency |
| Vulkan / SYCL | No new source change in compared range | Existing tests remain pending |

See [report](reports/2026-12-21.md); no hardware verification.

## 2026-12-22 delta

| Target | New risk / opportunity | Gate |
|---|---|---|
| Main staged CPU worker | Project-reported SD + GGML 1.3.0 pair; separate candidate gitlinks | Exact recursive checkout and common runtime link checks; no new qualification inferred |
| Xavier SM72 / RTX 3090 SM86 | CUDA MMQ layout rewrite, distinct Volta config; optional SD fusion extensions | Separate clean builds, CPU numeric reference, scratch ownership and fallback |
| Middleware | llama_context_params layout change; mapped sparse KV files; paired draft fitting | Rebuild consumers; RAM/disk budget and lifecycle tests |
| SD LoRA/load | Retry smaller workloads before terminal allocation failure; padding/reuse | False precheck vs real OOM, configured limits, repeated graphs |
| Vulkan | BF16 stride checks, DG2 prefill and mask specialization | Validate actual device; SG1 not implied; numerical and shader cache tests |
| CPU ARM64 | SVE/i8mm guarded Q8_0; Xavier has no SVE | Preserve NEON/generic fallback |

All new upstream changes untested on project hardware. See [report](reports/2026-12-22.md).

## 2026-12-23 delta

| Target | Conditional risk/opportunity | Gate |
|---|---|---|
| Unified resources | Page-aligned device file ranges, dual reader queues, reservations and transfer lifetime | Map/reader ownership, partial mapping fallback, physical UMA accounting and cancellation |
| CUDA SM72/SM86 | Batch pointer alignment, grouped MMVQ on Volta+ | Offset and broadcast views, grouped/unfused comparison, alias/event guards, CUDA 11.4 build |
| Vulkan | Async copy barrier, graph view ordering, FP8 KV capability, NVIDIA optimizer default | Fence/handoff, partial KV tiles, shader cache key and non-native FP8 tests |
| Intel SYCL / CPU | Degenerate OUT_PROD leading dimension, device capability fallback | Single row/column, non-XMX, reference parity |
| HTTP / converter | cpp-httplib 0.72.0, example SD port 8368, duplicate shards and samefile rejection | Matching headers, explicit port, invalid-file fixtures |

No hardware validation. See [report](reports/2026-12-23.md).

## 2026-12-24 delta

| Target | Conditional risk/opportunity | Gate |
|---|---|---|
| Shared GGML / Vulkan | SD Sage/INT8 requires fork; new FP8 matrix reporting; standalone unchanged | Matching extension symbols and glslc/driver probes; no assumed SM86 native FP8 or SG1 eligibility |
| Middleware / CPU fallback | Segmented compute enum option, oversized convolution direct/strip fallback, upload reserve and graph-cut lifetime | Option compatibility, full graph capability, strip parity, UMA budgets and deferred completion |
| Shared resources | GLU in-place aliasing, MoE async reorder, physical offload layer count, source-backed embedding lifetime | Live consumer and transfer ownership, optional symbol, tensor-split fallback |
| CUDA SM72/SM86 | Fewer FA instantiations, non-CUB wide sort/scan, ConvRot variance clamp; MMQ cutoff SM80 only | Clean CUDA 11.4 SM72 and separate SM86 builds; CPU reference and scratch tests |
| Backend discovery | Optional HGGC vendor sharing CUDA code; Intel Xe2 Vulkan INT8 | HGGC off by default; vendor isolation, capability-off fallback; SG1/non-XMX qualification still pending |

No hardware validation. See [report](reports/2026-12-24.md).

## 2026-12-25 delta

| Target | Conditional risk/opportunity | Gate |
|---|---|---|
| CPU / unified GGML | SOFT_MAX writes directly to destination; planner drops scratch | Match exact planner/kernel, verify masks, aliases, non-SVE ARM64 and x86 reference |
| Shared resources / MoE | Host expert placement suppresses startup mmap prefetch | Test placement, mmap/mlock, physical UMA budget and cold/warm page faults |
| Intel SYCL | Local softmax allocation fix, opt-in Xe2 F16-KV and Q8_0 retile | Both local-memory paths, actual toolchain, DPAS shape/capability gates, SG1 native fallback |
| SD Vulkan / shared middleware | Fork-specific F32 V source rewrite, FP16/BF16 shader variants; internal VAE tile-cache callback | Matching extension libraries, capability-off fallback, shader dependencies and cache-null/cleanup |
| CUDA / CPU fallback | No new llama CUDA source changes; SD shared HIP changes and timestep clamp | Clean SM72 CUDA 11.4 / SM86 builds, HIP disabled, schedule endpoints |
| Middleware API | Optional pooled embedding ranges, batch-scoped spans; Pixtral view strides | Version gate, no span request splitting, range validation and reference scheduling |

No hardware validation. See [report](reports/2026-12-25.md).


## 2026-12-26 delta

| Target | Conditional risk/opportunity | Gate |
|---|---|---|
| Shared GGML | SD fork now 1.3.0; capability struct layout and scheduler/allocator contracts | Exact headers, symbol/enum/ABI checks, patched vs standalone and llama isolation; outstanding fork review |
| Middleware / CPU fallback | Dry-run estimates and typed empty results; loader conversion errors | Explicit mode, free results, no gallery output, actual memory measurements and worker recovery |
| Xavier SM72 / RTX SM86 | New x64 CUDA 12.8.1 CI and NVML headers; fork CUDA changes, tiled audio scratch | CUDA 11.4 ARM64 clean build, independent SM86 build, CPU fallback, NVML and scratch checks |
| Vulkan | GGML on-demand BF16 shader recipes, llama explicit BF16 casts | Cold/warm compilation, capability-off and CPU parity |
| Intel SYCL | Indexed KV rows, mask broadcast, removed reset hook, expanded XMX | Row/mask parity, graph reuse and non-XMX fallback; no SG1 qualification |
| Native linkage | Static bundled media libs; optional Opus | PIC, symbols, media disabled/system/bundled, packaging |

No hardware validation. See [report](reports/2026-12-26.md).


## 2026-12-27 delta

| Target | Conditional risk/opportunity | Gate |
|---|---|---|
| Shared GGML / middleware | SD source-build F16-only KV FA default; potential omission of llama quantized KV kernels | Explicit required kernel types, both configure orders, source and system builds, dispatch and CPU fallback |
| Resource manager / CPU fallback | Automatic shared read-only host inputs across graph segments; dry-run false overlap correction | Alias/binding/last-use, fallback and measured versus actual scratch |
| Xavier SM72 / RTX SM86 | CUDA broadcast GEMM, ConvRot/INT8 tile selection | Exact CUDA 11.4 and SM86 builds, reference parity, unsupported-path fallback |
| Intel SYCL | Same-device copy hang workaround; Xe2 F16 decode and Q8 pipeline | Queue completion, cross-device behavior, unified/indexed cache fallback, SG1 non-XMX |
| Vulkan | New IQ2/IQ3/IQ4_NL mat-vec shaders | Shader compile, indexed MoE, batch parity and capability fallback |
| Middleware error handling | Unsupported LoRA merge rejection; MoE fit retry changes | Cleanup/rollback, subsequent request, budget and slot fit |

No hardware validation. See [report](reports/2026-12-27.md).

## 2026-12-28 delta

| Target | Conditional risk/opportunity | Gate |
|---|---|---|
| Native llama adapter / CPU fallback | Public context type_act field; BF16 eligibility and F32 fallback | Matching headers/library, layout checks, requested/effective type and reserve parity |
| Xavier SM72 / RTX SM86 | SD ConvTranspose1D build fix, older nvcc unroll workaround, skinny CUDA matmul | Clean CUDA 11.4 and separate SM86 builds, spills, scratch and reference tests |
| Shared middleware | Device embeddings invalidate scheduler reserve | Alternating embedding/text workload, ownership and peak memory |
| Intel SYCL | oneDNN deterministic API, chunked GDN, invalid precision settings, strided/odd shapes and skipped slices | Actual headers and non-XMX fallback, config validation, numerical and queue tests |
| Video / worker cache | LTX template paths and masked blend, outgoing prompt caching | Template compatibility, alias checks, quotas and ownership |

No new Vulkan source change or hardware validation. [Report](reports/2026-12-28.md).

## 2026-12-29 delta

| Target | Conditional integration risk/opportunity | Gate |
|---|---|---|
| Unified resources / middleware | New experimental host expert LRU tier and context ABI; memory-breakdown extension | Matching headers/lib, physical UMA and discrete budgets, pin fallback, disk I/O, concurrent SD |
| Xavier SM72 / RTX 3090 | Volta FA 16-column exclusion; per-architecture MMVQ and staged MMQ; FP8 expert scaling | CUDA 11.4 SM72 and separate SM86 builds, fallback and numerical parity |
| Vulkan | Shaderc all-extension build probe, device-specific host allocation, lazy shader race, changed internal epilogues | Native/cross compiler gate, cache invalidation, concurrent dispatch and owner-specific free |
| Intel SYCL / CPU | Strided quant layout, inactive expert rows, conditional AMX free | Non-XMX SG1, ARM64 and x86 reference; AMX only if present |
| KV / adapters | YaRN shifts, SWA state retention, cpp-httplib 0.73.0 and singleton CLI service; GGUF shard alignment | Shift/save/restore, HTTP/link and process isolation, shard round trip |

See [report](reports/2026-12-29.md); all project tests pending.

## 2026-12-30 delta and migration baseline

| Target | Conditional change / opportunity | Gate |
|---|---|---|
| DGL migration | Direct/composed candidates and unresolved stock-only parity gaps | [Coverage map](migration-map.md); complete call graph, exact commit, legacy parity, no custom built-in additions |
| CUDA SM72/SM86 | Small-K MMVQ loop early exit, shared HIP paths changed | Clean CUDA 11.4 and separate RTX builds; narrow/normal block coverage and up/gate reference |
| Intel SYCL / Vulkan | Reordered Q4_0 fused GEMM; small subgroup Q8_1 fallback and Xe2 Mesa tuning | Layout parity, subgroup and column boundaries; SG1 and CPU fallback |
| CPU / cross-engine memory | Draft-block reservation, optional OpenVINO cache/alias/placement fixes | Actual bytes vs estimates; source/shape/scale cache identity, layer placement and lifetime |
| Model tools | Converter protobuf 7.x requirement; manual quant type override counter correction | Isolated Python env, ARM64 availability, mixed quantization types and offsets |
| Shared GGML | No new SD/standalone change; llama bundled delta | Retain isolation pending existing ABI, fork and feature gates |

No qualification by hardware tests. [Report](reports/2026-12-30.md); [adoption catalog](adoption-catalog.md).


## 2026-12-31 delta

| Target | Conditional change | Gate |
|---|---|---|
| Shared GGML | Standalone 1.4.0 HEAD, 290 commits; SD fork unchanged | Exact headers/symbols, allocator/scheduler ownership, fork feature checks |
| Intel SYCL | Compile FP16 flag removed; runtime precision selection | Clean oneAPI build, process precision isolation, SG1 non-XMX and CPU parity |
| CUDA SM72/SM86 | FP16 FA overflow mitigation, misaligned paired matmul reads | Long uniform attention, high V, odd offsets, CUDA 11.4 and independent SM86 builds |
| UMA / middleware | iGPU lazy mmap fit; optional C++ DFly2 extension | Physical budget, disk pressure, C++ ABI |
| Vulkan / tooling | BF16 variants, Xe2 tile reuse, floating-default quant overrides | Capability-off fallback, numerical and GGUF round trip |
| DGL | Context event and resource cache anchors | Pre-run cancellation, borrowed results, frame/step cadence |

[Report](reports/2026-12-31.md); all runtime gates untested.

## 2027-01-01 candidate delta (unqualified)

| Area | Source-confirmed change | Project qualification |
|---|---|---|
| Shared GGML / ABI | GGML v1.4.0 released; llama v1.3.0 with bundled 1.4.0 | Keep SD patched fork separate pending symbols, types, extension ops and ownership; old pins untouched. |
| CUDA SM72 / SM86 | Non-MMA Q8_1 scale FP32 correction | CUDA 11.4 build and small K-quant numerical path selection unverified; separately test RTX 3090. |
| Vulkan | Device-side MoE cache, RMS norm codegen | BDA/int64, shader regeneration, driver fallback, row alignment, CPU share; Xavier unqualified. |
| Intel SYCL | DPAS grouped KV bound | Test partial/empty lists, precision runtime options and non-DPAS fallback. |
| CPU/host | Topology arenas / shared buffers, media guard | Test reserve invalidation, x64/ARM64 fallback, context lifetime, quotas; no hardware test. |
| DGL | Existing exact Canny and ESRGAN composition identified | Candidate only; exact legacy behavior and failure parity needed. |

[Exact refs, tests and limitations](reports/2027-01-01.md).

### 2027-01-02 additions

| Target | New conditional gate |
|---|---|
| Shared GGML | Fork graph scratch pointer and flags, matching headers, graph allocation offsets, replay and direct fallback; compare llama broadcast alias fix, no assumption of standalone coverage |
| Xavier SM72 / RTX 3090 SM86 | Separate CUDA 11.4 and SM86 builds; test VAE direct conv3d/attention fallback and optional CUTLASS-disabled build; MoE MMQ CP_ASYNC path not SM72 |
| Vulkan | glslc integer-dot-product capability, cooperative matrix and shader limits, CPU fallback; direct VAE and wave scheduling qualification |
| CPU | x86 AVX2/AVX-VNNI INT8/W4 dispatch versus scalar; ARM64 separate reference |
| SYCL | No new delta; prior runtime precision and non-XMX gates remain |
| Media/GGUF | temporal tile join, U8 frame layout, rank and >2^31 element conversion; cancellation and disk failure |

[Report](reports/2027-01-02.md); no tests run.
