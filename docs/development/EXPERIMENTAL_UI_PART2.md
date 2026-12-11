# Experimental UI, Part 2

## Base and scope

Part 2 extends Part 1 at 4dc9f95, on the recovered Xavier NVMe lineage, in an
isolated worktree. It does not replace, deploy to, or merge the original
checkout or the rebuilt AnimateDiff branch. The existing setting is still
off by default. Legacy editor fields, generation APIs and legacy gallery
permissions are not redirected to the new workspace.

## Which part owns which data

| Part | Owns | Does not do |
| --- | --- | --- |
| Text | Four live drawer entry lists, plus reusable saved entries and ordered sets | Conflate entry order with identity or use a saved set as one string |
| Image | Source, active image, and one active ControlNet reference | Rewrite the source or silently route inputs to Generate |
| Floor | Current workspace's newest-first chronological visual results and navigation | Persist results as gallery entries |
| Edit | Per-image original, Draw, standard mask and Advanced overlay | Paint display effects into output or interpret Advanced colors |
| Generate | Per-mode bindings to explicit live input IDs | Select inputs automatically, guess missing IDs, or change inference in this phase |
| ControlNet inventory | Explicitly saved, owner-private derived assets, source preprocessor and arguments | Replace the active image on save or support chains |
| Existing galleries | Existing app policy and behavior | Serve as the new floor or ControlNet storage |

## Text

The same modal saves one item or an ordered set; by default it lists saved
items from the opened role, with an explicit all-roles filter. Applying the
selected item closes the modal. Prepend and Append mint IDs for the copied
entries and retain all existing IDs. Overwrite retires the IDs in the
destination role, creates new IDs, and affects no other role. Any old
Generate binding therefore becomes missing, not silently redirected.
Unapplied workspace entries remain per loaded page and are cleared on
account change. The saved inventory is durable across page sessions.

WD Tagger hands editable text to the same insertion flow. The user chooses
the destination role and the operation explicitly. This adds or replaces
entries by role; deciding whether a result should target one already
existing entry is deliberately deferred. There is no automatic pickup of
tags by Generate.

## Floor and Edit

The floor is the visual workspace next to the wall. It accepts completed
images, animations and videos in the current page/account. It starts on
the newest generation and keeps a small neighborhood mounted while allowing
continuous vertical touch/wheel scrolling and keyboard navigation.
There is no UI page size or fixed item-count cutoff. Authenticated browser
cache entries are encrypted with non-extractable, in-memory workspace
keys; anonymous and encrypted-local results stay in memory. If local
encrypted storage is unavailable, the current page uses memory instead.
Logout/account change releases cards and their object URLs. This is not
cross-session generation history.

Double-click/double-tap an image to open its editor without resetting
the underlying drawer/mode state. The regular wall and desired output
selector are hidden. The editor has a half-opacity back control and four
bottom options: View, Draw, Inpaint, Advanced Inpaint. View hides the
controls; the image gesture restores the editor. The original is immutable.
Draw saves a transparent overlay using the existing brush/eraser primitives.
The two inpaint modes use original-plus-Draw as a reference, each with its
own overlay. Standard Inpaint uses an independent white/alpha mask.
Advanced retains colors without attaching meaning. The checkerboard,
brightness and opacity reductions are display CSS only. The editor
composition API returns nondimmed image and independent mask; callers must
explicitly bind them in a later phase.

## Image and ControlNet processing

The one Image drawer is available in all modes. It transitions from loaded
asset to a temporary tool panel, then result or error, then back to
the standard drawer. Upscale and Face share the adopt-or-scrap lifecycle
when supported, with original and result compared side by side. The
backend must advertise installed choices and return a real result;
unsupported tools must say why instead of substituting the input.

The recovered backend has WD14 and upscaler pathways, but local models and
backend tools must be installed before those can run. The recovered SAM
entry point accepts points/boxes, not text-guided segmentation, and the
native extras endpoint does not run the available face-restoration fields.
These two tool actions report unavailable instead of pretending to succeed.
The editor's explicit, asset-bound SAM mask transfer is ready for a future
text-guided backend response.

ControlNet Pre-process uses a strict, opt-in Canny request with supported
low/high/invert arguments. The bridge expects an explicit native capability
marker and rejects old or failed renderers rather than treating a passthrough
as a result. Existing non-strict callers keep their old contract. Filter
requests for experimental assets explicitly opt out of disk/gallery saves.
Saving sends the derived image only to the owner-private inventory; it does
not change the loaded asset. Load ControlNet lists compact preprocessor
groups, lazily reads a saved record, selects its originating preprocessor,
and leaves only one active reference. It does not automatically rerun
preprocessing.

## Persistent ownership and tests

Persistent Text and ControlNet records live in a separate server SQLite DB
with per-account rows and bounded payload/record quotas, not localStorage
or the gallery. The existing middleware supplies the authenticated user;
every operation must match it, including binary image reads. Browser owner
checks prevent stale modal and mutation results from crossing logins.
Anonymous, demo and kiosk sessions cannot access these saved inventories.
Images are validated, served same-origin, and responses are not cacheable.

Tests use standalone loopback services and synthetic assets. The inventory
browser smoke uses the existing account login middleware and an isolated
SQLite database. The in-browser tool suites use explicit backend responses
for operations not backed by installed weights; this does not prove a live
Xavier model run. No model files or production data are modified by tests.
