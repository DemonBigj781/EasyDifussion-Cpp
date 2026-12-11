# Experimental UI, Part 5: advanced editing and placeholders

## Lineage and scope

This change extends Part 4 at 06abc9d in a separate worktree from the recovered Xavier NVMe source. The original checkout, legacy layout, opt-in layout preference, shared Settings, Generate, Floor, inventories, and stable input references are retained. The SD reconstruction is not a source for this change. Nothing in Part 5 installs a model, enables an editor in a running deployment, or adds a new generation mode to the inference API.

## Desired Output

An Advanced checkbox in the second bookmark reveals one option immediately after each standard mode. Image Editing and Text Inferencing enter the corresponding Image or Text base output while activating an editor in the universal drawer. Generate retains its own model and standard output context. Turning Advanced off returns to that standard context without discarding drafts.

Video to Video and Animation to Animation each have a separate keyboard-accessible lock button. An unlocked placeholder can be selected for display, but does not send a workflow change or change the effective editor, drawers, Generate configuration, or inference routing. Relocking clears that placeholder selection. The two locks are independent. Advanced visibility, lock states and placeholder selection live in the page only; a new document or account transition restores the defaults. Only the existing standard workflow preference is stored.

## Text Inferencing

All four Text drawers reuse a per-entry editor with separate instructions and manual or model-supported revision history. The pencil opens the instructions; Undo and Redo act only on that entry. This history retains up to 64 recent revisions in the page and follows the same stable ID across reordering. Existing Text inventory remains an inventory of prompt content, not edit instructions or history. An overwrite that replaces entries retains the existing explicit reference-missing behavior. Inputs, instructions, and model drafts remain separate from Generate; a successful edit updates the original ID, not its position. Switching modes or accounts, deleting the entry, or editing the source or instruction cancels the pending browser request and ignores late results.

The Text gear retains ToMe and NGMS and adds the local LLM selector and supported settings in Text Inferencing. Submit is absent in other modes and hidden when the instruction is cleared; it is disabled if there is no verified capability, model, usable source, or valid configuration. Models and settings come from the backend capability response, not name matching in the interface.

The text editor reuses the recovered llama.cpp/TIPO worker launcher, with its own short-lived local chat-completion job rather than treating TIPO prompt expansion as a text editor. The operator must explicitly configure ED_TEXT_EDITOR_MODEL_DIR with chat/instruction GGUFs and provide a supported llama-server. It does not assume all GGUFs in the generation, vision or TIPO catalogs are chat models; it does not add model entries to those catalogs. CPU is default; ED_TEXT_EDITOR_GPU_LAYERS is optional. The route only exposes the supported llama arguments temperature (0–2, default 0.2) and integer max_tokens (1–1024, default 384). These are the editing endpoint's accepted bounds and defaults, not a claim that every parameter in llama.cpp or every model is supported. Text/instructions are length-bounded; a truncated model response is not silently applied. Only one assisted edit runs on the host at a time.

The integration requires a signed-in, non-kiosk session; anonymous and demo keep manual Text behavior. It uses a private authenticated loopback worker, disables logging and prompt/slot persistence, rejects unsupported inputs on the server, and never sends text to a hosted model. There are no new persistent user data or settings tables for this integration.

## Image Editing and the archive

In Image Editing, the universal Image drawer adds a button after an image is loaded. The instruction/model UI is collapsible and keeps its draft. The capability schema is separate from generic image-to-image, inpainting, image analysis and the primary Generate model. The result path reuses the source/derived comparison and Adopt behavior already used for other Image operations; adopting keeps the original image and allows successive edits, while Scrap discards the proposal. Owner changes clear state and stale results are ignored.

The recovered runtime and installed model set do not supply verified dedicated instruction-driven image editing. The real backend advertises it as unavailable and submits no image inference. The comparison and disposition UI is covered with an adapter fixture; no production image result is simulated. Archive for Later is explicitly a bounded, in-memory session holding area, separate from both the Gallery and ControlNet inventory; no saved model result enters either. Persistent storage, quotas/retention, organization and the retrieval interface are undecided. There is no cross-session retrieval in this phase.

## Validation

- Firefox uses the production picker and scripts at desktop and narrow widths. It covers the four standard/advanced pairs, keyboard access, independent locks, selection without an operational workflow event, relocking, owner changes, a fresh document and Legacy isolation.
- Text and Image browser fixtures exercise editor state and result lifecycle through a controlled adapter, including preserved old features and fail-closed capabilities. These fixtures do not represent live image inference.
- On Xavier, an isolated signed-in full-app Firefox smoke used the configured Qwen3-Coder 30B-A3B Instruct Q4_K_M GGUF and the private llama.cpp worker with 20 GPU layers. The real selector listed the model, a browser-submitted instruction edited its original stable Text entry, Undo and Redo worked, and the production Image capability reported unavailable. The fixture stopped after the check. It did not test diffusion rendering or touch hardware.
- All 33 Node tests passed. The 22 desktop/narrow browser fixture runs for wall, floor, inventories, Image, Text, Generate, Plugins and the Advanced picker passed, along with the six Settings role/width runs and Text Inferencing tests at both widths. Twelve Python regression cases passed for inventory, filters, plugin inventory and permissions; three focused loopback editor API cases covered gating, validation, no fake Image route and worker cleanup. The loopback fixture mocks the worker; the full-app run above verifies actual text inference.
## Integration with GitHub main

The Parts 1–5 publication integrates the experimental feature set, not the entire NVMe recovery snapshot. It preserves main's per-account gallery routes, autosave ownership, history/Perchance restrictions, and existing legacy render delivery. Keyed ephemeral image delivery is opt-in for the Experimental Floor; neither its results nor Image Editing experiments enter account galleries. Encrypted account vault and admin-escrow changes from the recovery archive were not merged.

The integration passed the existing 11 gallery isolation tests, three encrypted Floor delivery tests and a new isolated signed-in browser run with the real local Qwen model. The old access-mode fixture has five stale assertions expecting 401 instead of the existing login-page response; the identical failures were reproduced without these changes on the original main access layer. Publishing source does not deploy or update the Xavier service.
