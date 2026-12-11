# Working tree inventory

Snapshot; not a staging list. Preserve unrelated changes.
~~~
cf5adcde6e7fe93d74998799182814f452426d3c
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
 docs/plugin-manager.md                             | 206 +-------
 scripts/test_prompt_assist_toggle.cjs              |  17 +-
 source/Build.sh                                    |  48 +-
 .../stable-diffusion.cpp/docs/animatediff.md       | 118 ++++-
 .../stable-diffusion.cpp/ggml/src/CMakeLists.txt   |   3 +
 .../stable-diffusion.cpp/ggml/src/ggml-backend.cpp |   8 +
 .../src/model/common/block.hpp                     |   1 +
 tools/test_anima_ip_ui.cjs                         |  85 +---
 training/README.md                                 |  20 +-
 ui/easydiffusion/backends/webui_common.py          |   4 +-
 ui/easydiffusion/model_manager/list_models.py      |   4 +-
 ui/easydiffusion/server.py                         |  44 +-
 ui/easydiffusion/types.py                          |   2 +
 ui/index.html                                      |   2 +
 ui/media/data/civitai-enums.json                   | 520 ++++++++++-----------
 ui/media/js/engine.js                              |   2 +
 ui/media/js/main.js                                |   7 +
 .../Browse_files/model_manager/list_models.py      |   4 +-
 .../ui/controlnet_plugin/controlnet.plugin.html    |   2 +
 .../ui/image_plugin/image-settings.plugin.html     |   8 +-
 .../latent-interposer-encode.plugin.js             |   2 +
 21 files changed, 533 insertions(+), 574 deletions(-)
~~~

## Native extension and middleware files
~~~
source/middleware/CMakeLists.txt
source/middleware/inventory.py
source/middleware/probe.cpp
source/middleware/providers.py
source/middleware/test_providers.py
source/sdkit3-port-source/native_extensions/CMakeLists.txt
source/sdkit3-port-source/native_extensions/cuda/CMakeLists.txt
source/sdkit3-port-source/native_extensions/cuda/sage/attn_utils.cuh
source/sdkit3-port-source/native_extensions/cuda/sage/cp_async.cuh
source/sdkit3-port-source/native_extensions/cuda/sage/math.cuh
source/sdkit3-port-source/native_extensions/cuda/sage/mma.cuh
source/sdkit3-port-source/native_extensions/cuda/sage/numeric_conversion.cuh
source/sdkit3-port-source/native_extensions/cuda/sage/permuted_smem.cuh
source/sdkit3-port-source/native_extensions/cuda/sage/sage-attention-sm80.cu
source/sdkit3-port-source/native_extensions/cuda/sage/sage-attention-sm80.cuh
source/sdkit3-port-source/native_extensions/cuda/sage/sage-attention-stub.cu
source/sdkit3-port-source/native_extensions/cuda/xformers/README.md
source/sdkit3-port-source/native_extensions/cuda/xformers/xformers-attention.cu
source/sdkit3-port-source/native_extensions/cuda/xformers/xformers-attention.cuh
source/sdkit3-port-source/native_extensions/engine/catalog/test_vae_identity.py
source/sdkit3-port-source/native_extensions/engine/catalog/vae_identity.py
source/sdkit3-port-source/native_extensions/engine/CMakeLists.txt
source/sdkit3-port-source/native_extensions/engine/include/adapter_image_inputs.h
source/sdkit3-port-source/native_extensions/engine/include/device_cli.h
source/sdkit3-port-source/native_extensions/engine/include/generation_admission.h
source/sdkit3-port-source/native_extensions/engine/include/generation_options.h
source/sdkit3-port-source/native_extensions/engine/include/image_generation_resources.h
source/sdkit3-port-source/native_extensions/engine/include/latent_architecture.h
source/sdkit3-port-source/native_extensions/engine/include/latent_budget.h
source/sdkit3-port-source/native_extensions/engine/include/latent_tensor.h
source/sdkit3-port-source/native_extensions/engine/include/native_prompt_validation.h
source/sdkit3-port-source/native_extensions/engine/include/pipeline_modifiers.h
source/sdkit3-port-source/native_extensions/engine/include/preparation_cache.h
source/sdkit3-port-source/native_extensions/engine/include/prompt_validation.h
source/sdkit3-port-source/native_extensions/engine/include/sampler_compatibility.h
source/sdkit3-port-source/native_extensions/engine/include/task_state.h
source/sdkit3-port-source/native_extensions/engine/include/typed_preparation.h
source/sdkit3-port-source/native_extensions/engine/include/vae_resolver.h
source/sdkit3-port-source/native_extensions/engine/include/vae_resources.h
source/sdkit3-port-source/native_extensions/engine/src/native_prompt_validation.cpp
source/sdkit3-port-source/native_extensions/engine/src/prompt_validation.cpp
source/sdkit3-port-source/native_extensions/engine/src/task_state.cpp
source/sdkit3-port-source/native_extensions/engine/tests/generation_admission_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/generation_options_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/image_generation_resources_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/latent_architecture_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/latent_budget_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/latent_tensor_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/pipeline_modifiers_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/preparation_cache_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/prompt_validation_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/sampler_compatibility_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/test_device_cli.cpp
source/sdkit3-port-source/native_extensions/engine/tests/typed_preparation_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/vae_resolver_test.cpp
source/sdkit3-port-source/native_extensions/engine/tests/vae_resources_test.cpp
source/sdkit3-port-source/native_extensions/resource_registry.cpp
source/sdkit3-port-source/native_extensions/resource_registry.h
source/sdkit3-port-source/native_extensions/test_resource_registry.cpp
source/sdkit3-port-source/native_extensions/training/forward.h
source/sdkit3-port-source/native_extensions/training/gradients.h
source/sdkit3-port-source/native_extensions/training/group_norm.h
source/sdkit3-port-source/native_extensions/training/test_autodiff.cpp
source/sdkit3-port-source/native_extensions/training/test_gradients.cpp
source/sdkit3-port-source/native_extensions/training/test_group_norm.cpp
source/sdkit3-port-source/native_extensions/training/test_precise_forward.cpp
source/sdkit3-port-source/native_extensions/upstream_migration/conflicts/CMakeLists.txt
source/sdkit3-port-source/native_extensions/upstream_migration/conflicts/include/ggml.h
source/sdkit3-port-source/native_extensions/upstream_migration/conflicts/src/CMakeLists.txt
source/sdkit3-port-source/native_extensions/upstream_migration/conflicts/src/ggml.c
source/sdkit3-port-source/native_extensions/upstream_migration/conflicts/src/ggml-cuda/CMakeLists.txt
source/sdkit3-port-source/native_extensions/upstream_migration/conflicts/src/ggml-cuda/fattn.cu
source/sdkit3-port-source/native_extensions/upstream_migration/conflicts/src/ggml-cuda/ggml-cuda.cu
source/sdkit3-port-source/native_extensions/upstream_migration/conflicts/src/ggml-sycl/ggml-sycl.cpp
source/sdkit3-port-source/native_extensions/upstream_migration/conflicts/tests/test-backend-ops.cpp
source/sdkit3-port-source/native_extensions/upstream_migration/engine/sdkit/inventory.json
source/sdkit3-port-source/native_extensions/upstream_migration/engine/sdkit/modified.patch
source/sdkit3-port-source/native_extensions/upstream_migration/engine/stable-diffusion/inventory.json
source/sdkit3-port-source/native_extensions/upstream_migration/engine/stable-diffusion/modified.patch
source/sdkit3-port-source/native_extensions/upstream_migration/inventory.json
source/sdkit3-port-source/native_extensions/upstream_migration/legacy-ggml.patch
source/sdkit3-port-source/native_extensions/upstream_migration/three-way-review.json
~~~
