# Experimental UI, Part 4: settings and sampling optimizations

## Source and boundaries

The implementation extends the Parts 1–3 candidate at `8e21ae8`, derived from the recovered Xavier NVMe repository. Work is isolated from the live NVMe checkout and does not incorporate the reconstructed SD card branch. The layout stays behind the original experimental setting, defaults to Legacy, and adds no new datastore, dependency, inference engine, or Part 5 surface.

## Text: request-scoped optimizations

The gear in the Text header opens an inline disclosure above the existing four Text drawers. Independent prompt entries and references are unchanged. Values are page-local and survive closing or retracting the drawer and changing modes/models. An account change clears them. An incompatible selection disables the affected control and keeps its draft value for later; it does not submit the value for that selection. Nothing is written into a prompt or its reusable inventory.

| Control | Recovered request key | Default | Supported bounds |
|---|---|---|---|
| Token Merging Ratio (ToMe) | `tome_ratio` | 0 (off) | Finite 0–0.5 inclusive |
| Negative Guidance Minimum Sigma (NGMS) | `negative_guidance_min_sigma` | 0 (off) | Finite non-negative value representable by the native float |

`s_min_uncond` is not the recovered API key. NGMS skips alternating negative evaluations when sigma is strictly below the threshold; it does not permanently edit or remove the negative prompt. It requires standard CFG greater than 1 and the existing native compatibility checks also exclude sample cache, CFG++, image guidance, APG, SLG and scheduled CFG. ToMe requires a supported UNet and is incompatible with ControlNet-LLLite. Experimental Generate currently uses an Euler path and single Canny support, not those excluded features. The native runtime retains the final validation. New binaries advertise the two features through a versioned native capability response relayed by `/get/sampling_optimizations`; absence, unknown schema and errors fail closed. The interface checks the chosen catalog model and route (native SD 1.5/SDXL image and compatible SD 1.5 AnimateDiff). Wan video and local Text do not advertise these options. Generate snapshots and validates the values, sends only positive, supported settings, and uses the existing render or video task. Neither zero nor omission changes Legacy request behavior.

## Settings wall and classification

Settings is the last bookmark, pinned at the bottom even when optional Gallery is visible. The four nested drawers contain the same existing HTML nodes where possible. Native listeners, element IDs, authorization, loaders and saves are retained; reversing the layout restores each node at its former position. The parameter loader/saver looks in the whole original System Settings subtree so relocating a control does not fork state. The single existing Save button posts to the existing API. Browser preferences use their existing keys. Unknown third-party rows remain in Legacy rather than being guessed into a category.

| Drawer | Existing controls, behavior and placement |
|---|---|
| Backend Configuration | Backend platform, existing optional TensorRT availability-gated installer. Recovered startup argument editor, reload and global attention/precision/quantization/memory switches are not exposed as live controls when they have been retired or were never applied. Inference defaults and supported per-job options remain with their existing backend or Generate. No retired CPU/GPU switch, VRAM presets or profile selector is reinstated. |
| Device Configuration | Existing System Info processor, GPU and current render-device rows, and the existing Device Manager and simple/advanced switch. Category, model type and model override ordering and compute/placement semantics stay in the current profile store. Uses the existing native device inventory to show reported free/total memory without guessing missing measurements; shared memory is not labeled dedicated VRAM. The Legacy Device Manager tab is restored when switching back. Preview-only weight placements retain their existing disabled labeling. |
| Plugin Configuration | Lists enabled registry entries only. Relocates identified browser-local plugin settings with their original listeners and data: Accessibility Improvements, Seed Randomizer, Disable Source Image Zoom, Prompt Translator, Browser Spellcheck, Prompt Assist and Spell Tokenizer. Existing Clear VRAM and Online Model Browser controls are attached to their enabled plugin and role instead of exposing a second maintenance implementation. Settings are put back rather than deleted when a plugin or drawer is disabled. Bespoke plugin tools stay in Legacy, with their existing locations noted where known. No server-saved or unattributed plugin controls are assumed safe to move. The Plugins bookmark alone handles experimental activation. |
| General Settings | Account status and sign-out; existing layout toggle; theme, blur, sound, newest-first order, browser prompt preferences, generation-settings autosave, startup-browser preference and confirmation; original output autosave/metadata rows retain their recovered availability guards. Existing network and directory settings remain server-controlled. No in-app port editing, tunnel enabling, new account editor, or reset action was invented. |

The recovered app has no active Settings control for editing startup arguments or independently controlling all backend memory, precision and quantization defaults, no registered reset action, and no optional plugin schema covering every bespoke interface. Remaining controls should be placed only if their existing backend wiring or ownership is confirmed. Settings that belong to editing and generation are not migrated out of their workspaces.

## Permissions and storage

Server configuration and package mutations require a Developer/Administrator or explicit direct-loopback developer mode; direct-loopback mode does not become an account identity. The kiosk change itself is privileged. Device profiles and VRAM retain their developer/admin guard, and kiosk blocks these writes and persistent application settings even for a privileged browser. The public configuration response omits gated paths, network/configuration values and startup arguments. Port/network and directories remain server-controlled, and protected extras remain filtered at the same server boundary. Saving one setting no longer resets an omitted backend platform.

The layout preference can be tried for the current page in demo/kiosk without changing its saved value. Real General and plugin preference widgets are not writable in those sessions. Normal browser plugin preferences, existing disabled choices and reload semantics are preserved. There is no separate experimental settings database and no data is copied out of the original settings or account stores.

## Validation

- Firefox fixtures at 1280 and 420 px cover bottom anchoring in all four modes (including visible Gallery), nested handles, layout reversal and DOM/control identity. Developer, signed-in user, anonymous, demo and kiosk cases cover visibility and browser preference isolation. Text gear covers disclosure, mode and value retention, absent capabilities and prompt identity.
- Server ASGI tests use real role credentials and a fresh settings database: Developer/Admin saves, category/type/model device inheritance, anonymous/user/demo denial, kiosk isolation, restricted reads and existing server-controlled fields.
- A signed-in full-app Firefox run on Xavier edited the original startup-browser control in Experimental, saved it to the live fixture SQLite store, reversed to Legacy, saved through the same control again, and confirmed a backend platform save. The server, account and database were isolated and stopped after the check.
- Existing Parts 1–3 rail, Text, Floor/Edit, Image/ControlNet, Generate, Plugins and inventory regressions ran alongside the new tests. The plugin fixture verifies original handler reuse, late registration, disabling/re-enabling without erasure and restoration to Legacy.
- Xavier CUDA smoke used an isolated re-linked native binary and real SD 1.5 and AnimateDiff weights: the native server advertised both options, returned HTTP 400 for out-of-range inputs, and returned byte-identical PNGs for omitted settings and explicit zeros with the same seed. With both options enabled, it rendered a PNG and four animation frames, and logged both ToMe application and two skipped negative evaluations per request. No SDXL, Wan or physical touch device was used in this run.
- No deployment, Main merge or publication is part of this change.
