# Technology adoption catalog — initial 2026-12-30

New catalog baseline (not claims that upstream features appeared today). See [migration map](migration-map.md) and [daily report](reports/2026-12-30.md). All entries proposals; no code, pins, installs or tests authorized.

| ID / technology | Evidence and maturity | Strategy, project fit and gate |
|---|---|---|
| DGL-001 stock DGL | [guide](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/dgl.md), [C API](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/guides/c_api.md); commit 400a53052b71177602590abfb33f8a39829d7d0a, development 0.0.0, no snapshot compatibility guarantee | Adopt as candidate base, not proved superior. Replace orchestration only after full parity; keep patched GGML requirements explicit and host thin. Cost unknown until mapping. |
| DGL-002 template schema and explicit media | [AnimateDiff example](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/dgl-templates/animatediff/animatediff-realisticvision-v6-img2video.dgl), [server API](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/examples/server/api.md); named input annotations, paths, media dict and bytes | Adapt pattern for UI schema and output delivery; no new server dependency; confirm privacy, raw/Base64/oversize, previews and native app contract. |
| DGL-003 lifecycle and resource planning | [backend guide](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/guides/backend.md), [build](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/build.md); current SD commit, patched vs upstream modes | Replace duplicate diffusion-local planning where equal; retain host admission control across llama and SD; dry-run vs real memory, UMA, failover, and cache lifetime gates. Prior audit findings referenced rather than counted as new. |
| EXT-001 Modular Diffusers | [exact design](https://github.com/huggingface/diffusers/blob/a3159a156ea2e7de15ec981de18517ead8ba8a36/docs/source/en/conceptual/philosophy.md), [Apache-2.0 license](https://github.com/huggingface/diffusers/blob/a3159a156ea2e7de15ec981de18517ead8ba8a36/LICENSE), head a3159a156ea2e7de15ec981de18517ead8ba8a36. Documented composable pipeline system in established Python/PyTorch project. Optional accelerate/safetensors/ONNX. CPU/CUDA ecosystem documented; JetPack 5 CUDA 11.4, Vulkan and SYCL not qualified. | **Adapt pattern/reference only**: stateless stage declarations, explicit component/input/output contracts and workflow selection. Map to DGL functions and host schema, not second execution framework; no Python/PyTorch dependency or remote-code trust. Potential lower maintenance if stock DGL covers semantics. License verified; third-party model licenses separate. Novel as catalog entry only; not proved absent in project or previous historical discussion. Gate: one workflow manifest and equivalent DGL script; check no duplicate model weights/engine. Effort unknown. |
| LLM-001 DFlash reservation and OpenVINO graph resource patterns | [DFlash](https://github.com/ggml-org/llama.cpp/commit/f7415fd02db02b0b1e0285cebf85ea1eddb6130c), [OpenVINO](https://github.com/ggml-org/llama.cpp/commit/e5a20b0c0a5a891c64dcd2b03514d39d8821fbe6), llama bundled backend only | Adapt reservation/cache-key/invalidation principles for cross-engine budget; defer additional OpenVINO dependency/device enablement. No claim of diffusion support. |
| EXT-002 Colibri | separate watch | Reference separate Colibri watch; no duplicate review, not active dependency. |

No evidence-based LOC or effort estimate yet. Additional external candidate screening, release/license checks for all upstream components, exhaustive novelty review and actual module mapping remain open. No Anthropic/Claude tools or dependencies proposed.


## 2026-12-31 additions

| ID / technology | Evidence and maturity | Strategy / gate |
|---|---|---|
| EXT-003 OpenVINO GenAI heterogeneous diffusion | [C++ sample](https://github.com/openvinotoolkit/openvino.genai/blob/33f550d26c0d1f0b17c239eb06286cfa96dae002/samples/cpp/image_generation/heterogeneous_stable_diffusion.cpp), [Apache-2.0](https://github.com/openvinotoolkit/openvino.genai/blob/33f550d26c0d1f0b17c239eb06286cfa96dae002/LICENSE); established OpenVINO Runtime-based project; reshape then compile, per-stage CPU/GPU/NPU and cache properties | Adapt pattern only, analogous to DGL placement; explicit effective devices/shape/cache identity. Defer engine adoption: runtime/plugins, model conversion, second memory pool, no qualified CUDA 11.4/Xavier/Vulkan/SYCL. Effort unknown. |
| LLM-002 integrated GPU fit | [09bbb6aea6fb99cab053a082e757f9ac5831fa0e](https://github.com/ggml-org/llama.cpp/commit/09bbb6aea6fb99cab053a082e757f9ac5831fa0e), iGPU measurement and lazy mmap | Adapt cross-engine budget pattern; physical UMA accounting and paging, conditional Xavier device reporting. |

New catalog evidence, not proof existing project lacks these capabilities. [Report](reports/2026-12-31.md). Colibri separate.

## 2027-01-01 additions

| ID | Evidence | Strategy / gate |
|---|---|---|
| LLM-003 topology-keyed arenas | [llama 9965d267ddb48a24f3031691528c0a02b622bd99](https://github.com/ggml-org/llama.cpp/commit/9965d267ddb48a24f3031691528c0a02b622bd99), internal graph results with scheduler identity and shared compute buffers | Adapt pattern only where stock DGL leaves gap; no raw cross-engine pointers; shape alternation, invalidation, re-reserve and memory peaks. |
| LLM-004 Vulkan device-side expert cache | [621e704f5143386f4639770ad9c48aad1491a1af](https://github.com/ggml-org/llama.cpp/commit/621e704f5143386f4639770ad9c48aad1491a1af), BDA/int64, host fallback | Study LLM backend coverage, not generic diffusion cache; verify driver capability, cache correctness and CPU share. |
| EXT-004 VMA | [3.5.0](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/releases/tag/v3.5.0), exact [0f1a757da579831283413295cc7f3b47eb521c77](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/commit/0f1a757da579831283413295cc7f3b47eb521c77), [MIT](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/blob/0f1a757da579831283413295cc7f3b47eb521c77/LICENSE.txt), mature header C++/Vulkan library | Adapt per-heap budget/virtual allocation pattern, defer library dependency; cannot manage GGML allocations it does not own, no CUDA/SYCL/CPU allocator claim. Test UMA accounting, extension absence, competing engines and fallback. |
| DGL-004 bounded media input | [image guard](https://github.com/ggml-org/llama.cpp/commit/10bca5f4060f04e1841e6d40a8161a193834b123), [audio guard](https://github.com/ggml-org/llama.cpp/commit/7f5d6806daf908a21f9ce87afc5ef23eb6e5086e) | Adapt pre-allocation checks to host/DGL admission, not hard-coded upstream limits; test malformed/oversized media and failure isolation. |

No new dependency recommended. Novel relative to catalog only; full historical novelty and effort unquantified. [Report](reports/2027-01-01.md).

## 2027-01-02 additions

| ID | Evidence | Strategy / gate |
|---|---|---|
| DGL-005 upstream graph-owned scratch and VAE optimizations | [SD #2804](https://github.com/leejet/stable-diffusion.cpp/commit/ec7ae4c1cd891f5a7e86b104f325faac8c5cb0f4), [fork](https://github.com/leejet/ggml/commit/029222dded0e3789eea5dce580a86784cd493968); SD MIT project, fork-specific ABI | Adopt as candidate base via stock runtime; replace redundant decode and local workspace orchestration only after parity; exact library matching and fallback. |
| EXT-005 Vulkan conformance test patterns | [VK-GL-CTS](https://github.com/KhronosGroup/VK-GL-CTS), [6343a79c01cdd888ac292a9288dc8daaa1dac210](https://github.com/KhronosGroup/VK-GL-CTS/commit/6343a79c01cdd888ac292a9288dc8daaa1dac210), Apache-2.0, mature C++ driver test suite | Adapt qualification pattern / defer dependency; Vulkan loader, build tools and test data, no runtime integration or CUDA/SYCL claim. Target shader/device limits and fallback; Xavier ARM64 unqualified. |
| IO-001 rank-preserving and chunked GGUF export | [rank fix](https://github.com/leejet/stable-diffusion.cpp/commit/e8a7d56467bf53259b3bbd5fab0a3ef7d79f4ae8), [chunked export](https://github.com/leejet/stable-diffusion.cpp/commit/46b35a91792ea73ba31313020ab2fbc63a20a4f9) | Evaluate replacement or selective reuse of existing writer (outside DGL), only after rank, alignment, large tensor and failure parity; no implementation. |

Novel relative to catalog; effort unknown. [Report](reports/2027-01-02.md).
