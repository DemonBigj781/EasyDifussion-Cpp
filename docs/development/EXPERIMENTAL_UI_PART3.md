# Experimental UI: Part 3, dynamic Generate and Plugins

## Base and separation

Part 3 is layered on the tested Part 2 commit d71e118, whose history uses
the recovered Xavier NVMe source and recovered navigation implementation.
It leaves the original NVMe worktree, the reconstructed SD lineage,
and the legacy renderer/editor intact. The same off-by-default setting
controls entry to the experimental workspace.

The first two bookmarks still retract all and select the desired output.
The primary wall stays in this order: Text, Image, Generate, Plugins,
Settings. The already-existing experimental Gallery is separate and follows
the primary wall when allowed. Unconverted legacy tabs are not automatically
copied into the experimental wall; disabling the toggle restores their
original navigation and UI.

Text and Image own input preparation and inventories. Generate only configures
a request and consumes explicit live input references. The floor owns
chronological visual results. Edit owns independent artwork and mask layers.
Plugins manages activation, not input or inference settings.
No Video, Animation or Audio input bookmark is introduced.

## Generate

Select desired output → compatible catalog model → supported settings →
explicit input references → validate → submit through the existing renderer.
Keep configuration per output and compatible model; do not quietly reuse
a setting for a model that does not support it. Bind text by its opaque
identifier, not position or flattened drawer contents. A removed or outdated
ID stays missing until the user selects a replacement. Visual task completion
uses the same renderer task events the experimental floor already consumes.
Generate does not add inference functionality; unsupported modes/models/fields
remain unavailable.

The initial sections by mode are:

- **Image:** Model; Input References; Dimensions; Sampling; Parameters; Output.
- **Video:** Model; Input References; Dimensions; Temporal Parameters; Sampling; Output.
- **Animation:** Model; Input References; Sequence Parameters; Sampling; Output.
- **Text:** Model; Input References; Generation Parameters; Output.

These are structural headings, not claims that every backend supports
each field. Standard and colored overlays are separate. No new semantics
for Advanced Inpaint colors are implied. ControlNet uses at most one
explicitly mapped prepared asset and its source preprocessor metadata;
chaining and multi-control are outside this phase.

## Installed plugins

The placeholder uses the registered inventory and the existing activation
controls, permissions, persisted switch state, and reload behavior.
Installation, activation and experimental conversion are different states.
Existing plugins continue to work in legacy; this phase does not auto-enable,
auto-convert, or make plugin scripts available to more accounts.

## Deferred: Video inputs

Video is an output, configured under Generate. The prospective Video
workspace may eventually load a video or its reference, support preview and
playback, a compact timeline, frame and time-range selection, Trim, Extract
Frames, Extract Audio, Upscale, Frame Interpolation and Pre-process.
Extracted frames would go to the existing Image drawer. Audio and temporal
control references are future inputs, not current operational features.

## Deferred: Animation inputs

The proposed workspace uses stable image references, a primary frame preview,
a horizontal thumbnail sequence, Add Frame, selection, reordering, individual
frame duration, frame removal, total duration, sequence preview and saved
sequences. Reordering changes sequence order only; removing a frame never
deletes the source image.

Two approaches remain open: direct frame animation uses every selected image
as an explicit frame; keyframe animation picks compatible generation or
interpolation models to fill intermediate frames. Model choices, inference
parameters and final animation submission belong in Generate. Neither
approach is mandatory, and an unsupported sequence is not exposed as an
operational input.

## Recovered backend capabilities and limits

The adapter recognizes SD1 and SDXL base/inpainting catalog types for
Image, SD1 plus an installed AnimateDiff v2 motion module for Animation,
and native Wan 2.1 text-to-video with matching installed VAE and UMT5 XXL
for Video. It does not offer local Text inference because there is no
compatible existing local execution route. Video and Animation output
must not flow through the legacy image-only encryption branch.
Experimental Image keeps the existing per-render encryption where available
but does not create an archive envelope or capture the image to the local
gallery. Experimental Video/Animation use the same temporary, account-checked
/video stream as the existing backend; they do not add a second API. The
adapter raises explicit failures for unsupported fields, incomplete
companions and missing references. Older catalog types can report an
unrecognized checkpoint as SD1, so native component validation remains
authoritative; an unavailable or rejected render is not a successful result.

An installed SD1 Canny-compatible ControlNet weights file and one active
prepared Canny reference are required for that slot. The prepared pixels
are sent unchanged, with no second preprocessing pass. Standard Inpaint
uses a composited Draw result and its matching independent mask. No
Advanced color semantics, video input, sequence interpolation, Audio
drawer or automatic Text destination selection are introduced.

Plugin preferences and registry loading continue to use existing paths.
Manually installed nested scripts discovered by the opt-in inventory are
displayed but are read-only where no existing activation hook exists.
Role and kiosk restrictions apply before enabling privileged controls.
No plugin code is installed, injected or converted by the placeholder.

## Verification

The adapter, panel, reference registry, delivery policy and Plugin
inventory have independent fixture tests. Firefox covers the wall,
Generate layouts, Plugins, and the inherited Text/Image/floor workspace at
desktop and narrow widths. In an isolated recovered Xavier app using the
actual catalog and native CUDA renderer, a payload built by the new adapter
produced a 128×128 SD1 PNG through /render and an AnimateDiff GIF through
/video. That live test does not validate Wan or an installed ControlNet
model. These are local checks, not a production deployment.

The same isolated app also passed a signed-in Firefox smoke test of delivery
end to end: a real encrypted SD1 PNG and a real AnimateDiff GIF both appeared
on the Floor. The fixture used the recovered test crypto dependency because
the old Xavier virtual environment did not include the already-declared
cryptography package. No packages were installed into the original environment.

### Split SD 1.5 GGUF image template

A standalone Diffusers-layout SD 1.5 UNet is identified by its tensor layout,
not merely by the GGUF extension. Full checkpoints continue to use their
embedded components. In the experimental Image generation Model section,
**Unspecified** selects the installed SD 1.5 VAE
(`vae-ft-mse-840000-ema-pruned`) or CLIP-L (`clip_l`) independently.
An explicit choice is validated against the matching component type; it
never silently falls back to another model. Missing defaults are reported
before queueing and are not downloaded automatically. Kiosk policy, video
routing, and AnimateDiff are unchanged; other split architectures need
their own verified templates.

Validation on Xavier: real split Q4 UNet with explicit components and,
separately, with both components omitted, delivered valid encrypted PNGs.
An explicitly missing companion was rejected with HTTP 422.
