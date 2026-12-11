# Experimental assisted editing backends

## Text

Assisted Text editing is an opt-in local llama.cpp operation. It sends one
independent entry and its explicit instruction to the managed loopback worker's
native `/v1/chat/completions` endpoint. It does not use TIPO prompt expansion, the
Image Critic, a cloud provider, or an image diffusion text encoder. Generated
text is returned only for user review; the backend does not edit or save an entry.

A server operator can set `ED_TEXT_EDITOR_MODEL_DIR` to a **dedicated, trusted**
directory containing instruction/chat-capable GGUF checkpoints. Only top-level
GGUF files with the expected file signature are listed; symlinks, arbitrary path
IDs, and undocumented settings are rejected. A signature alone does not certify
a model can load or follow instructions. Only put tested, intended
instruction/chat models in this directory. The local worker can be selected
with the existing `LLAMA_CPP_SERVER` setting if it is not in the managed build
locations. `ED_TEXT_EDITOR_GPU_LAYERS` optionally opts into native GPU
acceleration. It defaults to zero to avoid unexpected contention.

The existing unified diffusion model catalog is organized by model task and
component folders; the same `.gguf` suffix is also used by diffusion
checkpoints, motion modules, text encoders, and unrelated resources. A generic
installed catalog entry or TIPO prompt model is not proof that a GGUF is approved
for private conversational editing. The Image Critic also has its own scoped
inventory, not a general editing capability. This phase intentionally does not
auto-select those paths, set host-specific model paths, or import existing
catalog entries. An operator may point the dedicated setting at an existing
trusted directory that contains only intended chat models.

The same-origin capability and edit routes are gated by an authenticated
account and reject kiosk. Demo and anonymous sessions carry no account.
The service lists only basenames. Output is not logged, stored, written into
history, or sent outside the worker. A private worker starts with a
single slot, no prompt cache, no slot inspection endpoint, disabled native
logs, and discarded stdout/stderr. Inherited `LLAMA_ARG_*` and `LLAMA_LOG_*`
overrides are removed, and the HTTP client has no proxy or redirect access.
An ephemeral owner-only API key file is removed after startup; the worker is
closed at the end of each operation. An older executable missing required
privacy flags is unavailable instead of running in an unsafe configuration.
The current worker is not preempted by a browser abort: the interaction
drops stale replies and the isolated worker closes on completion or timeout.

The exposed llama.cpp arguments are Temperature (0–2) and Maximum output tokens
(1–1024). These are bounded by the application, not presented as the complete
llama.cpp parameter catalog. The route bounds request sizes and rejects truncated
and empty responses, rather than presenting them as successful edits.

## Image

No verified instruction-guided image generation checkpoint and transport were
available in the recovered Xavier deployment for this phase. The adapter returns
an explicit unavailable state. Generic img2img, image analysis, and
ControlNet preparation do not implement an instruction-guided image edit and
are not silently used instead. No image operation is posted when unavailable.

## Verification

- `node --test tests/ui/experimental-advanced-backend.test.cjs`
- `python scripts/test_advanced_editor_api.py` with the app's installed Python
  environment. It uses a temporary loopback FastAPI server and a fake worker, so
  it tests real permission, validation, response and cleanup boundaries without
  claiming inference results.
- Scratch Xavier verification used the existing llama-server and an existing
  Qwen3-Coder instruction GGUF. No host-specific path is a production default.
