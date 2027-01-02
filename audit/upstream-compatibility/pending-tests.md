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


### Added 2026-12-19

- [ ] Probe SD deferred-submission extension symbols; test synchronous fallback, queue completion, LoRA versions, cancellation and failed scheduler cleanup before cross-engine reuse.
- [ ] Disable parent workspace sharing for tensor split; test draft/target graph reuse, first-reserve KV recreation when FA auto disables, and mmap expert pinning ownership.
- [ ] Compare GPU vs host VAE tiles for image/video, FP32 workspace OOM and edge/overlap correctness; check SD effective row-to-layer split and discrete/integrated auto-fit.
- [ ] Test Vulkan CM2 odd batch offsets, transfer-event reuse and actual rounded scratch capacity.
- [ ] Test CUDA TQ1/TQ2 and MXFP4 few-row kernels, sparse masks, and ARM non-SVE fallback on SM72 host; test SYCL mixed precision, permuted GEMV and fast communication opt-in.
- [ ] If embedding server/tokenizer, test unified-KV preemption and cancellation, tokenization parity and new source targets.


### Added 2026-12-20

- [ ] Gate Sage1/2/2++/3 and INT8 modes by exact toolkit, architecture and patched backend; test lazy load errors, SM72 standard attention and SM86 Sage1 eligibility.
- [ ] Exercise Vulkan device-loss propagation, lost-device invalidation and safe fallback; replay cache invalidation under allocator growth, buffer reuse, async copies and GGML_VK_DISABLE_GRAPHS=1.
- [ ] Test device embedding tensor API and range callback, mixed text/image batches, CPU fallback, cancellation and DFlash draft-device placement.
- [ ] Verify Vulkan BF16 glslc and Shaderc requirements separately; native/non-native paths, tensor strides and streamed staging budgets under integrated/discrete memory constraints.
- [ ] Compare Q2_K/Q3_K MMQ tile conversions, indexed bias GQA padding, normalization launch bounds and exact GELU tails with reference results.
- [ ] Validate named Safetensors loading and conversion memory costs; GGUF pooling metadata round-trip and rejection of invalid values.

### Added 2026-12-21

- [ ] Probe sd_ctx_preload_models symbol; test lazy fallback, idle/busy, run_once, unsupported workflow, partial failure cleanup, startup timeout and missing component status.
- [ ] Test actual driver/runtime version reporting and host callback fallback, SM72 CUDA 11.4 and SM86 builds; x86 GCC/nvcc AMX header regression.
- [ ] Compare MoE warmup on/off, cold load/first request, peak physical RAM/VRAM, disk I/O, no_alloc and child exclusions; reserve mmproj with --fit off and avoid double-counting on resume.
- [ ] Test meta graph optimization, alloc_dep views, scratch extra remap, zero-sized slices and unrelated branches across device splits; maintain tensor-split pool exclusion.
- [ ] Extend MMQ test to IQ2_XS/IQ2_S; compare small-K FP16/BF16/FP32 strided/scaled matrices and near-zero cancellation to reference; validate HIP capability mapping only if adopted.

## 2026-12-22 additions (not executed)

- [ ] Verify new Main gitlinks, clean recursive checkout, one selected common GGML runtime; qualify single-dependency candidates against cumulative audit gap.
- [ ] CUDA MMQ Volta/Ampere quantization scratch layout, forced/fallback paths, odd shapes, strided IM2COL on SM72 CUDA 11.4 and SM86.
- [ ] Rebuild llama C clients against new context params; test mapped sparse KV unsupported models, RAM/disk pressure, cleanup and paired draft fit fallback.
- [ ] SD recoverable allocation prechecks vs terminal OOM, LoRA split/reduced residency, padded CUDA reuse and graph-cut workspace estimates.
- [ ] Meta source-only view rotation and server request lease/child cleanup; no tensor-split pool sharing.
- [ ] Vulkan BF16 batch alignment, DG2 masked/unmasked pipeline keys and multi-add fusion rounding; preserve SG1 and CPU fallback; ARM SVE guard and cancellation.

## 2026-12-23 additions (not executed)

- [ ] SD page-aligned range merging, partial mapping failure, per-device reservations, concurrent readers, cancellation, last-reader completion and UMA accounting; measure NVMe and pageable/pinned host pools.
- [ ] CUDA pointer-array GEMM/OUT_PROD 16-byte offsets and broadcast/strided batches, grouped MMVQ alias and concurrent-stream exclusions; clean SM72 CUDA 11.4 and SM86 build and CPU reference.
- [ ] Vulkan async tensor copy barrier and view-before-reader ordering under meta scheduling, partial KV tiles with coopmat2 disabled, native/non-native FP8 KV and unsupported devices; cold/warm shader cache with SPIRV optimizer both settings; SD fused/unfused BF16 paths.
- [ ] SYCL/CPU single-row and single-column OUT_PROD, oneMKL leading dimension and device support fallback; SG1 non-XMX test.
- [ ] Extend existing HTTP inventory to 0.72.0, verify response reasons and explicit sd-server port when adopted; test duplicate local model shards and samefile GGUF rewrite rejection (including aliases).

## 2026-12-24 additions (not executed)

- [ ] Verify SD Vulkan Sage/INT8 exact fork capability, glslc shader gates, forced mode failure, masked fallback, grouped/odd shapes, split QKV packing and scratch ownership; upstream-GGML mode and no-native-FP8 paths.
- [ ] SD segmented_compute auto/on/off and old alias precedence, multibackend exclusion, oversized 2D/3D conv direct/strip/CPU fallback with padding/stride/dilation and numerical seam checks; three-block host reserve, Flux3 prelude graph invalidation and deferred completion.
- [ ] GLU allocator in-place aliasing with live consumers and offloaded fused inputs; CUDA MoE async reorder with GGML_CUDA_CACHE_OVERLAP on/off and cancellation; test physical/logical layer fitting and optional llama_model_n_layer_offload, NextN and shared layer placement.
- [ ] Source-backed mtmd sub-batch transfer lifetime, prior batch release and DFlash source-device row gather, same/separate GPU and tensor-split fallback.
- [ ] Clean SM72 CUDA 11.4 / SM86 builds; trimmed FA head variants and fallback, non-CUB wide argsort and segmented cumsum, ConvRot near-constant variance; verify SM80 cutoff does not affect SM86/SM72; CPU reference.
- [ ] HGGC disabled vendor-isolated builds and discovery, Xe2 INT8 cooperative matrices with capability-off fallback on SG1, Vulkan CM1 FA alignment.

## 2026-12-25 additions (not executed)

- [ ] CPU SOFT_MAX exact planner/kernel match, zero op scratch, mask/sinks/alias variants, odd lengths and non-SVE ARM64/x86; compare old/new reference and concurrent graph reuse.
- [ ] Mixed host expert mmap startup prefetch, all-GPU/dense/CPU-only controls, mlock and mmap modes; measure RSS/page faults, physical UMA and cold/warm disk latency.
- [ ] SYCL wide softmax subgroup local allocation in both paths; Xe2 DPAS F16-KV/Q8_0 retile settings off/on/invalid, G and tile boundaries, long context and native SG1/non-XMX fallback.
- [ ] SD Vulkan direct F32 V vs cast path, exact fork and upstream modes, shader include dependencies, vendor capability fallback and tensor lifetimes; internal VAE cache-null path, optional cache admission and cleanup (HIP only if adopted); clean NVIDIA builds without HIP.
- [ ] Optional embedding pool_groups token/byte ranges, 64-span and batch limits, concurrency and old API behavior; Pixtral im2col view strides, CompVis timestep endpoints and CPU/GPU parity.


## 2026-12-26 additions (not executed)

- [ ] Complete cumulative SD fork merge review (522 ancestry commits, partial API response) against standalone 1.3.0 and llama bundled tree; deduplicate prior tracked upstream changes. Check exact header layouts, extension symbols, enum values, shared-library link/runtime identity, allocator/scheduler ownership in patched and upstream modes.
- [ ] Dry-run native/DGL/upscaler options, old-version fallback, typed empty success and result free, no gallery/preview writes, cancellation and concurrent cache lifetime; compare measured vs actual peak physical RAM/VRAM, UMA, VAE retry/tiles, LoRA and discrete-GPU fits.
- [ ] Clean JetPack 5 ARM64 CUDA 11.4 SM72 and SM86 builds with actual NVML availability; CPU-only regression and CUDA ConvTranspose1D 16 MiB scratch/direct fallback, FP32 reference; fused audio path if adopted.
- [ ] Vulkan on-demand shader recipes and BF16 compile/cache cold/warm, capability-off and numerical parity.
- [ ] SYCL indexed KV rows, partial/duplicate rows and shared masks, native/DPAS fallback; compute-buffer reset/free and repeated shared graphs; dense XMX flags, Xe3 guards and non-XMX SG1.
- [ ] Media static PIC/symbol/packaging and optional bundled/system Opus; concurrent name conversion, unsupported conversion failure and cleanup; img2img strength modes and Gemma4 split traffic if adopted.


## 2026-12-27 additions (not executed)

- [ ] Shared GGML configure order and clean/reused cache with explicit required GGML_CUDA_FA_QUANTS; installed/source builds; F16/quantized KV dispatch and CPU fallback. Keep prior fork ABI review open.
- [ ] Shared-input residency: repeated and duplicate-name roots, aliases/in-place writes, host/device rebinding, low-memory per-segment upload and last-use release; dry-run distinct synthetic ranges and measured/actual scratch on UMA/discrete devices.
- [ ] SYCL same-device copy completion/timeout and cross-device regression; Xe2 head-size-128 F16 decode thresholds, indexed/unified fallback and Q8 partial tiles; non-XMX SG1.
- [ ] CUDA broadcast GEMM contiguous/noncontiguous and dtype/capability cases; ConvRot/INT8 chunk/align/scratch and exact CUDA 11.4 SM72 versus SM86. Vulkan IQ2/IQ3/IQ4_NL shaders, ordinary/indexed/batched parity and fallback.
- [ ] Unsupported LoRA merge error propagation, partial merge cleanup/rollback, explicit forward mode and worker survival; MoE cache fit retries with slot rounding and tight budgets.

## 2026-12-28 additions (not executed)

- [ ] llama_context_params type_act layout on ARM64/x86, matching native library; default F32 and opt-in BF16 with model/device/LoRA/eval callback/tensor split/host KV/MoE cache/CPU-layer fallback, effective dtype and peak memory.
- [ ] SD ConvTranspose1D header fix and older nvcc FA/MMVF unroll workaround; clean SM72 CUDA 11.4 and SM86 builds, ptxas spills, skinny matrix shapes and strides, CPU reference and scratch.
- [ ] Device embedding followed by maximal text prefill, repeated scheduler reservations, buffer ownership, cancellation and concurrent resource accounting.
- [ ] SYCL oneDNN deterministic API availability and repeatability; invalid precision settings, chunked/recurrent GDN with SG1 non-XMX fallback, weak decay, skipped allreduce slices and convolution aliases; strided unary/ARGMAX/loss and odd timestep padding.
- [ ] LTX old template paths, masked blend aliases/broadcast; outgoing prompt-cache thresholds, quotas and isolation.

## 2026-12-29 additions (not executed)

- [ ] Rebuild C clients for moe_cache_host_size; sizeof/offsetof, host tier default zero and memory-breakdown APIs. Test GPU/host/disk/CPU misses, 512 MiB chunk pressure, partial pin/pageable fallback, direct I/O alignment, draft/prompt cache and concurrent SD budgets; physical UMA accounting and disk reads.
- [ ] SM72 CUDA 11.4 Volta 16-column FA exclusion and SM86 control; per-architecture MMVQ/MMQ selection, staged cp.async capability and synchronization, per-expert FP8 scaling and 16-byte BF16/F32 prompt alignment. Keep prior explicit FA and fork ABI gates.
- [ ] Vulkan Shaderc all-extension build probe native/cross (with/without emulator); lazy shader tile-selector race, per-device host buffers and CPU fallback, cache invalidation and generated epilogues on permuted/strided and scaled inputs; Xe capability split, FP8 indexer stride and packed IQ parity.
- [ ] SYCL strided src1 quantizer layout and non-XMX SG1; CPU inactive expert IDs in offset/shared row views, ARM64 and x86 parity, AMX allocation/free if supported.
- [ ] Repeated YaRN K-shift vs fresh reference, quantized KV; full/normal SWA save/restore with long divergence and quotas; HTTP 0.73.0 inventory and singleton serve/independent server lifecycle; GGUF nondefault alignment metadata in every shard and merged round trip.

## 2026-12-30 additions (not executed)

- [ ] Complete source-linked [DGL migration map](migration-map.md) with every active Main and historical Theory entry point, model variant and exclusive. Prove stock-only composition or record blockers; do not extend DGL, drop features or infer implementation from directories.
- [ ] Exact DGL snapshot static checks, named input/type validation, borrowed result/preview retain/free, host path and metadata privacy, cancellation, dry-run void result, raw/Base64 delivery; compare legacy versus stock prompt/seed/RNG, intermediate tensors, output shape and quality, memory/latency, rollback.
- [ ] AnimateDiff motion module/LoRA, frame count/FPS/context, latent broadcast and strength schedule; distinct learned interposer/Furception, VAE bridge, LLLite, IP-Adapter schedule, ToMe, negative-guidance cutoff and TeaCache proofs. See migration map for details.
- [ ] CUDA small-K MMVQ narrow config, one-iteration boundary, up/gate parity, clean SM72 CUDA 11.4 and SM86; SYCL reordered Q4_0 vs plain/fallback; Vulkan Q8_1 subgroup <8/8/32 and BF16 path, Xe2 Mesa columns 1–4, non-Xe2 fallback.
- [ ] DFlash per-sequence reservation and no_alloc actual peak, shared workspace failure; optional OpenVINO shape/source/scale keys, alias writes, CPU layer placement, memory bounds if adopted; keep distinct from SYCL. Optional Intel OpenCL single-column strided load.
- [ ] Converter isolated protobuf 7.36.1–<8 with sentencepiece 0.2.3, T5/XLM-R/InternLM2 import and ARM64 wheels; quant manual override only changes targeted tensor, compare mixed ftype and offsets.
- [ ] Reference-only Modular Diffusers stage/input/output manifest mapped to stock DGL without second runtime or remote-code trust; no installs.


## 2026-12-31 additions (not executed)

- [ ] Complete standalone 1.4.0 range review, dedup original PRs; exact shared headers/symbols/extensions and allocator ownership vs SD fork and llama.
- [ ] SYCL removed GGML_SYCL_F16/LLAMA_SYCL_F16 and runtime GGML_SYCL_OPT_BY_F16, independent default/FP16 processes, SG1 non-XMX; strided SSM_CONV, BF16 oneDNN m=k=1 and group_barrier toolchain.
- [ ] CUDA long near-uniform logits/high V, masked tile/MMA vs CPU, misaligned views; clean SM72 CUDA 11.4 and SM86 builds; expert sort order and scratch.
- [ ] UMA lazy mmap fit, physical RAM reserve, disk pressure and cancel; optional DFly2 ABI only if adopted; Vulkan BF16 variants/capability-off fallback; floating-default quant overrides and GGUF offsets.
- [ ] DGL queued/preparing/running cancellation, context lifetime, preview retain/release, first-frame JPEG/Base64, frame/step cadence, no stale userdata/dry-run gallery output, model/LoRA cache revision.
See [report](reports/2026-12-31.md).

## 2027-01-01 additions (not executed)

- Qualify newly released GGML 1.4.0 / llama 1.3.0 pair, then latest HEAD independently; keep earlier SD fork/ABI gates open.
- Topology arenas: alternate graph shapes, adapter/memory changes, cancel/re-reserve, disable flag, pipeline and tensor split, peak memory and output correctness.
- Vulkan MoE: duplicate IDs, cache miss/eviction, host CPU share, unaligned rows, BDA/int64 unavailable, llvmpipe, synchronization and CPU/CUDA parity; RMS norm codegen clean shader rebuild and 128-byte push-constant gate.
- CUDA small-magnitude K-quant non-MMA test on SM72 CUDA 11.4 and SM86 separately; SYCL grouped DPAS KV partial/empty list and non-DPAS fallback.
- DGL Canny explicit legacy and strict settings, invalid input and batch slots; ESRGAN native vs requested factor, interpolation, cache path and output parity; bounded media and file-root policy.
- VMA reference only: physical heap budgets and UMA accounting without new allocation owner; no dependency or hardware test authorized.

[Report](reports/2027-01-01.md).

### Added 2027-01-02

- [ ] Qualify fork graph-scratch ABI, offsets, lifetime, replay key, callback/multiple-copy and direct fallback; workspace reservation shadow graph, UMA and cancellation.
- [ ] Compare video VAE tiled/untiled, temporal history and overlap, odd shapes, packed U8 outputs and preview cadence; compare CPU reference and peak memory.
- [ ] Test SM72 CUDA 11.4 (including optional CUTLASS disabled), SM86, Vulkan shader integer dot product and actual driver matrix support; verify unsupported kernel fallback and x86 AVX2/VNNI versus ARM64 CPU.
- [ ] GGUF rank/zero/singleton, >2^31 elements, quant block boundaries, alignment removal, changed sources, disk-full and incomplete export readback.
- [ ] LoRA same-root canonical symlink accepted, escape/dangling/swap denied; consistent discovery/run policy.
- [ ] Compare llama broadcast allocation aliasing against SD fork, MoE CP_ASYNC gating and Vulkan fusion-group lifetime; no raw shared pointers.

See [report](reports/2027-01-02.md).
