# GGML provider comparison on Xavier

November 30, 2026. This compares three modern, untouched source trees. The original Stable Diffusion.cpp snapshot and GGML 0.19.0 are a separate VAE diagnostic baseline, not candidates for the production middleware by default.

| Tree | Exact provenance | Declared version |
| --- | --- | --- |
| Standalone | ggml-org/ggml `bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4` | 1.1.1 |
| llama.cpp bundled | ggml-org/llama.cpp `e1b9f46453a9145b8b932761af7451b52e0d0a08`, git tree `75185a4b1e47596188250dbed341f601783316c4` at `ggml/` | 1.1.1 |
| Stable Diffusion.cpp fork | leejet/ggml `e9e6fe2c4c460eb7e6293c512acd6df777b4a7ac`, the gitlink in leejet/stable-diffusion.cpp `a5b83a9be2c160807ed812b96329d028bfa8f4bc` | 1.0.0 |

Compared source/header hashes in `src/` and `include/`, and public function names declared by `GGML_API` in top-level include headers. These counts are source differences, not semantic, binary ABI, or hardware compatibility claims.

| Pair | Identical common files | Changed common files | Left-only | Right-only |
| --- | ---: | ---: | ---: | ---: |
| Standalone / llama | 1040 | 179 | 4 | 18 |
| Standalone / diffusion fork | 820 | 320 | 83 | 54 |
| llama / diffusion fork | 789 | 350 | 98 | 55 |

- **Build-proven blocker:** current llama.cpp fails against standalone at `llama-graph.cpp`. The issue is missing `ggml_mul_mat_ext`, `ggml_mul_mat_id_ext`, `ggml_flash_attn_ext_set_bias`, `ggml_flash_attn_ext_set_sinks`, and `ggml_needs_scale`. All five are declared by the bundled llama tree, and none by the other two pinned trees. Matching 1.1.1 labels are insufficient.
- **Diffusion fork:** 17 public function names absent from both others, spanning extension registration, graph copying and use counts, scheduling callbacks, and allocator controls (e.g. `ggml_ext_register_op`, `ggml_graph_cpy_mapped`, `ggml_backend_sched_set_compute_callback`), plus `GGML_TYPE_F8_E5M2`. Modern Stable Diffusion.cpp owns an official `SD_USE_UPSTREAM_GGML=ON` compatibility path. Its configure warning says INT8 tensorwise and convrot are disabled and FP8 weights are converted to F16 at load time. These are limitations to test and surface, not SDKIT3 capabilities that are already restored. Do not assume old fork symbols still exist under their old names.
- **Current candidate:** consume the exact llama bundled GGML as one target before adding either engine. Enable Stable Diffusion.cpp's official compatibility option. Disable upstream CLIs, servers, and examples. Both provider trees stay unmodified; the only application target in this scratch build is EasyDiffusion's probe. Configure succeeded. Build, linking, execution, GPU and model-level behavior remain unverified as of this entry.
- **Go/no-go:** check the probe's compile, link, public API smoke and actual shared-library dependencies before pinning this tree. Then exercise workloads and profile relevant backends separately. Keep SDKit3-only features out until evidence shows they need a supplemental adapter; do not restore them by patching GGML or by linking a second GGML.

Build workspace: `/mnt/xavier-ssd/build/ed-migration/vae-probe/`. `ggml-three-way-latest` points to the raw `comparison.json`; `modern-upstream-latest` points to the standalone-failure logs; `modern-llama-ggml-latest` points to the new test's `config.log`, `build.log`, `status`, and, if successful, `run.log` and `ldd.log`.

## Middleware capability inventory

`source/middleware/ggml_features.json` records all three upstream source references and groups the non-common declarations. `python3 source/middleware/ggml_capabilities.py /path/to/ggml` reports header evidence for the supplied tree without copying functions, linking providers, or enabling features. The audit covered all 27 differing public function names and one type across the three pinned trees; tensorwise INT8 and convrot are a separate manual check. A declared feature still requires link, backend, and behavior tests before use. The one-GGML build experiment is separate from retaining all three upstream references.

## File selection target

Jack's rule: choose **one tree as the base** for shared GGML code. Reference a file from another pinned tree only to supply a distinct capability the base lacks. Compile the chosen source set into a single GGML library. Do not build three full runtimes, recreate upstream functions, or edit the source checkouts. Any build adapters and missing integration glue belong in EasyDiffusion. A file hash difference is not evidence of a unique capability or a reason to select both implementations.

Start with the llama.cpp bundled tree as the candidate base because both standalone 1.1.1 and the diffusion fork lack the five public calls needed by pinned llama.cpp. The standalone tree has no additional public function or tensor type name versus this candidate; it remains a reference for potential file/backend-level differences, not a source we must link just to involve all three. The diffusion fork provides plausible donor groups, including `src/ggml-ext.cpp` and `src/ggml-graph.cpp`. Preserve a single owner for core files, headers, op/type IDs, and exported symbols. For a donor, inspect the full dependency group; require a build and behavior test before selecting it.

First donor check: compiling those two untouched diffusion files individually with the candidate base's include paths and the donor's public headers failed at compile time with duplicate core declarations (for example, `ggml_status`, `ggml_type`, and `ggml_op`). Logs: `ggml-ext.syntax.log`, `ggml-graph.syntax.log` under the directory in `ggml-three-way-latest`. This is an include/ABI boundary to resolve in EasyDiffusion's external build wiring; it does not prove the donors are impossible to use. Do not suppress the error and mix the layouts without validating them. The in-progress single-tree test proves only whether the proposed base can link both consumers; it is **not** the selected-source composition.

## First source-path conflict resolved

- The two raw donor paths originally mixed both forks' headers through quoted includes. The build-directory projection references only the donor files selected and keeps llama's ABI headers authoritative.
- `ggml-graph.cpp` now compiles unchanged. Linking it as an object outside GGML failed because it calls the internal non-exported `ggml_graph_view`. Linking the same donor into the existing `ggml-base` target resolves that symbol without copying or exporting it. A scratch relink with `-z defs` exposed all seven expected graph APIs; a structural smoke test passed leaf count/order, mapped node and copied use counts, and rejected self-copy. This did not execute the async-range API or run real inference.
- An opt-in `ED_GGML_GRAPH_DONOR_SOURCE` in `source/middleware/CMakeLists.txt` now configures this source projection, verifies the donor inputs and key base ABI headers, and gives Stable Diffusion.cpp the selected graph header so its fallback doesn't also define those APIs. Default remains unchanged. The actual CMake donor target is building separately.
- `ggml-ext.cpp` clears the duplicate-header errors under projection but fails on `ggml_backend_graph_optimize_params::skip_alloc`. The fork uses this optional hook to skip backing storage for eligible fused intermediates. The llama base's private struct has a different layout and provides `add_scratch` instead. Neither is a substitute for the other. Keep this donor out; if needed, test one EasyDiffusion-owned bridge covering the full allocation/lifetime contract after checking whether an existing upstream path can provide it. No no-op, duplicate symbol, or second GGML.

CMake verification completed: the opted-in `ggml-base` target compiled and linked the exact upstream graph source and exported all seven APIs. The linked CPU probes passed graph leaf order/mapping/use-count and invalid self-copy checks, plus invalid/empty range handling and numerical execution of an addition range (1, 4, 7, 10). The extension donor is not enabled. Full application linking, backend coverage, and inference with the combined target remain unverified.

## Custom CPU fit for the allocator conflict

The fork's private `skip_alloc` hook is not used or emulated. `ED_GGML_FUSED_CPU_BRIDGE=ON` builds an EasyDiffusion-owned adapter for explicit contiguous FP32 CPU pointwise kernels. It uses one native GGML custom node rather than materializing separate intermediate tensors. GGML still allocates all inputs and the output and holds them until synchronous compute/readback completes. The fit does not change the scheduler ABI or enable the fork's extension registry; non-CPU backends are rejected and existing inference dispatch is untouched. Do not mark this as support for the fork's INT8, FP8, CUDA, or general extension/fusion behavior.

With the selected graph donor enabled, `cmake --build <build> --target ed-ggml-fused-cpu-test` and `ctest -R '^ed-ggml-fused-cpu-bridge$' --output-on-failure` passed on Xavier. The test covered fused numerical output, unchanged inputs, safe output aliasing, repeated calls, and invalid-input rejection. The executable resolved one GGML base and its CPU backend from that build. The adapter stays opt-in pending a specific consumer and workload parity test. No upstream source edits, push, or deploy.

## Combined CPU build and inference gates

With the graph donor and CPU bridge enabled on Xavier, the selected-source `ggml`, `ggml-base`, and `ggml-cpu` targets all built successfully and the bridge CTest passed. CUDA and Vulkan were disabled in this build. The EasyDiffusion probe now calls the CPU bridge when opted in, and `ED_SD_MODERN_API_SMOKE=ON` adds a public SD context-creation check. The combined build compiles the two provider libraries and the EasyDiffusion probe only. The probe checks missing-model handling, llama backend startup, and a known fused numerical result; it does not run model inference. See `combined-middleware-latest` in the probe workspace for `combined-ggml-status`, `combined-ggml.log`, `combined-engine-status`, and `combined-engine.log`.

After the combined link and smoke pass, exercise model-backed image generation and a small llama decode with existing local weights in scratch. Test real pipeline integration and GPU backends separately. Do not treat the pointwise CPU bridge as a replacement for the diffusion extension registry or enable it in production dispatch before a specific workload proves parity.

### Combined context smoke corrected

Both pinned engine libraries and the single-provider GGML build with graph donor linked successfully. The first smoke run exited 1 because it incorrectly expected context creation to reject the absence of a checkpoint. The pinned SD API intentionally creates an idle context. Updated the smoke to open it, verify it reports neither image nor video support, and submit an image request with a prefilled prompt. It rejects the request and returns no image without a model. The corrected `ed_middleware_probe` exited 0; llama backend initialization and fused CPU numerical checks passed. The follow-up log is `combined-context-contract.log` in the combined build directory; the original failure log is preserved. No placeholder weights, live model inference, or GPU test were used.

### Real model CPU image smoke

A scratch harness linked against the combined build and used the existing `models/checkpoints/Dreamshaper.safetensors` in place. It detected the model, executed two sampling steps and VAE decode on CPU, and saved a nonconstant 128×128 RGB tensor as NumPy data. The save API writes NumPy regardless of suffix; the scratch output was correctly named `output.npy` and converted losslessly to `preview.png`. Exit 0; checkpoint size, modification time and inode remained unchanged. See `real-model-cpu-latest` under the probe workspace for source, logs and output. This verifies a model-backed Stable Diffusion API path with the selected GGML build; it does not exercise the production REST pipeline, cross-provider resource sharing, llama decoding, or GPU inference.
