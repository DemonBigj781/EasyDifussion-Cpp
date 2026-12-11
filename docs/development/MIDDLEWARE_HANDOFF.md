# Middleware migration — authoritative local handoff

## Objective and non-negotiable constraints
EasyDiffusion owns the application, REST API, orchestration, compatibility adapters and custom extensions. Stable Diffusion.cpp is the primary diffusion provider; SDKit3 supplies only features absent from the primary provider; llama.cpp supplies language inference. All must consume one shared, pristine GGML source revision. Do not patch upstream GGML or engine sources to make integration work. Use external build configuration, adapters and explicit compatibility boundaries. Do not build upstream standalone applications. Do not push or deploy until integration and regression testing are complete. Preserve unrelated local changes; do not reset or clean the working tree.

## Three distinct engine states

| State | Meaning |
| --- | --- |
| **Original upstream snapshot** | Pristine Stable Diffusion.cpp at `6b3edaaf` with its original GGML 0.19.0 dependency. This predates EasyDiffusion's custom modifications and is used only as a diagnostic baseline for independent VAE construction and execution. |
| **Existing consolidated engine** | The current EasyDiffusion implementation with accumulated local modifications and SDKit3 integration. It is the reference for behavior to preserve, not an untouched upstream tree. |
| **New unified middleware** | The migration target. EasyDiffusion owns the adapters, custom features, and sole application executable. It links updated, unmodified provider sources as libraries using one shared, unmodified GGML. |

A passing baseline probe is evidence about independent VAE execution only. It does not choose the production engine, revert the existing implementation, or show that the new unified middleware works.

## Environment
Host tegra-ubuntu (Jetson Xavier, ARM64, JetPack 5/CUDA 11.4 SM72).
Repository ~/projects/EasyDifussion-Cpp (local Main).
Build workspace /mnt/xavier-ssd/build/ed-migration/vae-probe.
Original SD snapshot: /mnt/xavier-ssd/build/ed-migration/ed-engine-audit/stable-diffusion.cpp-6b3edaaf32cc19e5bb2d819c788bd557eddc8eba.
Original GGML: /tmp/ed-ggml-audit/ggml-e20c3a14aa70ee84ca58499814206dd08d8026bc (0.19.0).
Candidate pristine GGML: /tmp/ed-ggml-audit/ggml-bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4 (1.1.1).
Local llama.cpp: source/llama.cpp (bundled GGML 0.22.0).
Node 22: /mnt/xavier-ssd/build/node-runtime/node-v22.16.0-linux-arm64/bin/node.
Use grep rather than rg if unavailable.

## Build resume
Inspect engine-status and shared-status (exit codes, absent while running), engine-build.log and shared-build.log in the workspace. Check process existence if status is absent. Do not restart active builds. The original upstream snapshot's diagnostic target is `vae_probe` in `engine-build`. The initial shared-library experiment used `ed_middleware_probe` in `shared-build`. Neither CPU-only probe is a production build.
Private GGML include layout is supplied via build-directory compat/ggml symlink, not an upstream patch. Original constructor compiled externally; GGML-only linking failed on engine-private symbols. Full engine library is needed. Header/constructor compilation is not proof of actual weight loading or inference.
Middleware CMake lives in source/middleware; inventory.py compares file hashes, providers.py selects verified providers. Provider selection is not yet connected to CMake source selection. SDKit3 exclusive features are not integrated. Do not infer exclusivity from file differences alone; compare pristine upstream versions and local modifications separately.

## Required pipeline
Encode VAE -> Initial Interpose if needed -> ordered controls -> hidden automatic sampler compatibility interpose if needed -> K-sampler -> Final Interpose if needed -> Decode VAE.
Encode None = model native VAE. Decode None = model native VAE independently; Match Encode = resolved encoder; explicit decoder allowed. Existing UI defaults Match Encode temporarily for legacy compatibility.
ControlV Interpose can appear anywhere, repeatedly, in the user-defined queue; each selects a target VAE, not a manual architecture. Subsequent controls inherit its latent family. Preserve exact order and cache intermediate results. Do not silently carry incompatible conditioning across architectures. The sampler must always receive its native latent format; automatic correction is invisible in editable controls but recorded in diagnostics/cache. Missing converter is an explicit error. City96 operates on raw unscaled latents; normalize for sampler and undo normalization before final conversion. No second sampling pass or post-sampling control queue yet.

## Privileged model maintenance
Testing tab only for authenticated admin/developer (access levels 1/2), with server-side enforcement. Metadata, weight fingerprints, behavioral tests and optional relocation belong here, never in ordinary inference. Users trust directory classification (sd15, sdxl, sd3, flux); failures are reported, not silently reclassified. Same topology cannot distinguish SD1.5 and SDXL. Behavioral statistics are probabilistic; do not hardcode variance or FP16 overflow as definitive. Unknown stays unknown. Relocation must prevent collisions, traversal and active-use races; preserve sidecars and references. Current relocation helper is offline only. Existing root-level VAEs are unsorted; do not move without verification.

## Implementation map and actual readiness
- source/sdkit3-port-source/native_extensions/engine/include: VAE resolver, resource manager, typed preparation/cache, latent architecture and sampler compatibility planner. Tests use simulated resources for VAE execution; actual neural execution pending.
- engine/catalog/vae_identity.py: conservative metadata/topology classifier; not live catalog integrated.
- ui/easydiffusion/vae_maintenance.py: directory assignment, metadata inspection, offline relocation.
- ui/easydiffusion/vae_selection.py: request resolver and guard against unsupported independent execution.
- ui/media/js/model-testing.js: privileged Testing tab; behavioral tests/live move pending.
- ui/media/js/advanced-controls.js: ordered UI preview and target VAE selector; native execution deliberately blocked.
- UI Encode/Decode selectors and request fields wired; server rejects differing resources until actual native support works.
- Existing production engine still contains transitional/local GGML modifications; do not confuse it with pristine experimental source trees.
- Adapter CTest build: /mnt/xavier-ssd/build/ed-migration/engine-test-project/build (last 11/11).
- Provider tests: cd source/middleware && python3 test_providers.py (last 8/8).
- VAE request tests last 9/9; identity tests last 9/9. No end-to-end generation validation of migration.

## Resume priorities
1. Read current build logs/status and resolve actual compiler/linker errors externally.
2. Use the original upstream snapshot only as the diagnostic control. The constructor, real SD1 weight load and CPU encode/decode have passed there; rerun independent VAE validation against the modern provider before lifting execution guards.
3. Validate shared GGML with both engines, including consistent compile definitions/ABI.
4. Integrate SDKit3-only features via explicit source manifest and adapters.
5. Connect native control queue, sampler correction and independent VAEs; keep guards until proven.
6. Complete Testing behavioral runner and safe relocation; resolve unsorted models.
7. Regression-test ordinary and advanced generation, permissions, cache and cancellation; review unrelated diffs before any commit.

## Live snapshot at documentation update
2026-11-30T16:15:50+00:00
main
cf5adcde6e7fe93d74998799182814f452426d3c

### engine
Exit code: 0
~~~
[ 87%] Building CXX object sd/CMakeFiles/stable-diffusion.dir/src/tokenizers/t5_unigram_tokenizer.cpp.o
[ 89%] Building CXX object sd/CMakeFiles/stable-diffusion.dir/src/tokenizers/tokenize_util.cpp.o
[ 90%] Building CXX object sd/CMakeFiles/stable-diffusion.dir/src/tokenizers/tokenizer.cpp.o
[ 92%] Building CXX object sd/CMakeFiles/stable-diffusion.dir/src/tokenizers/vocab/vocab.cpp.o
[ 93%] Building CXX object sd/CMakeFiles/stable-diffusion.dir/src/upscaler.cpp.o
[ 95%] Building CXX object sd/CMakeFiles/stable-diffusion.dir/src/version.cpp.o
[ 96%] Linking CXX static library libstable-diffusion.a
[ 96%] Built target stable-diffusion
Scanning dependencies of target vae_probe
[ 98%] Building CXX object CMakeFiles/vae_probe.dir/mnt/xavier-ssd/build/ed-migration/vae-probe/construct.cpp.o
[100%] Linking CXX executable vae_probe
[100%] Built target vae_probe
~~~

### shared
Exit code: 2
~~~
      |             ^~~~~~~~~~~~~~~~~~~~~
      |             ggml_mul_mat_set_hint
/home/USER/projects/EasyDifussion-Cpp/source/llama.cpp/src/llama-graph.cpp: In member function ‘ggml_tensor* llm_graph_context::build_attn(llm_graph_input_attn_k*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, float, int) const’:
/home/USER/projects/EasyDifussion-Cpp/source/llama.cpp/src/llama-graph.cpp:2932:13: error: ‘ggml_mul_mat_set_prec’ was not declared in this scope; did you mean ‘ggml_mul_mat_set_hint’?
 2932 |             ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
      |             ^~~~~~~~~~~~~~~~~~~~~
      |             ggml_mul_mat_set_hint
make[3]: *** [language/src/CMakeFiles/llama.dir/build.make:167: language/src/CMakeFiles/llama.dir/llama-graph.cpp.o] Error 1
make[3]: *** Waiting for unfinished jobs....
make[2]: *** [CMakeFiles/Makefile2:513: language/src/CMakeFiles/llama.dir/all] Error 2
make[1]: *** [CMakeFiles/Makefile2:352: CMakeFiles/ed_middleware_probe.dir/rule] Error 2
make: *** [Makefile:165: ed_middleware_probe] Error 2
~~~

### Working tree (before documentation)
~~~
 M docs/plugin-manager.md
 M scripts/test_prompt_assist_toggle.cjs
 M source/Build.sh
 M source/sdkit3-port-source/stable-diffusion.cpp/docs/animatediff.md
 M source/sdkit3-port-source/stable-diffusion.cpp/ggml/src/CMakeLists.txt
 M source/sdkit3-port-source/stable-diffusion.cpp/ggml/src/ggml-backend.cpp
 M source/sdkit3-port-source/stable-diffusion.cpp/src/model/common/block.hpp
 M tools/test_anima_ip_ui.cjs
 M training/README.md
 M ui/easydiffusion/backends/webui_common.py
 M ui/easydiffusion/model_manager/list_models.py
 M ui/easydiffusion/server.py
 M ui/easydiffusion/types.py
 M ui/index.html
 M ui/media/data/civitai-enums.json
 M ui/media/js/engine.js
 M ui/media/js/main.js
 M ui/plugins/server/Browse_files/model_manager/list_models.py
 M ui/plugins/ui/controlnet_plugin/controlnet.plugin.html
 M ui/plugins/ui/image_plugin/image-settings.plugin.html
 M ui/plugins/ui/interpose_pugin/latent-interposer-encode.plugin.js
?? docs/development/
?? scripts/test_animatediff_gif_output.py
?? source/middleware/
?? source/sdkit3-port-source/native_extensions/
?? ui/easydiffusion/vae_maintenance.py
?? ui/easydiffusion/vae_selection.py
?? ui/media/js/advanced-controls.js
?? ui/media/js/model-testing.js
~~~

## Later verified outcome
The original upstream snapshot's constructor probe and subsequent CPU SD1 VAE weight-load and encode/decode probe exited 0. The initial shared-library experiment exited 2. Neither result changes the migration target. See [BUILD_VALIDATION.md](BUILD_VALIDATION.md) for evidence and [README.md](README.md) for the document index.
