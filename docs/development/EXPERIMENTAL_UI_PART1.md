# Experimental UI: Part 1 (drawer and input syntax)

## Recovery and scope

The authoritative Xavier checkout is the recovered NVMe working tree. This
isolated change uses its published archival snapshot as the patch base, checked
byte-for-byte against that checkout for the legacy HTML, main JS, plugin loader
and CSS before editing. It recovers the existing navigation code from the Dec. 4
NVMe worktree at `f7e92549c4` (provenance only, not a merge). The old toggle
`experimental-sidebar-setting` and its local preference key
`easyDiffusionNavigationSidebar:v1` are retained; default is off. The legacy
renderer, prompt fields, routes, authorization and plugin loader are unchanged.
Experimental shell and session Gallery retain their existing behavior and
Gallery authorization check. This is not a bulk reconciliation of the two
Xavier worktrees: unrelated appearance, startup, and diagnostic work stays in
its original checkout.

## Wall, drawers, and modes

The fixed left wall relocates the one existing tab container, never clones
tabs or editor nodes. The first bookmark only retracts; it also closes nested
text panels and pending drawer transitions without wiping entries. The second
bookmark selects Image, Video, Animation or Text. The mode groups prioritize
existing bookmarks; Text is common to all modes. No new mode-specific drawers
or input-to-output presets are specified. Disabling the preference restores
the original tab order and Generate panel; the user can re-enable it without
losing entries in the current page. The Finder and renderer are not switched
by the desired output selector; it is experimental UI state, not a pipeline
command.

## Text input identities

Positive Prompt, Negative Prompt, Neutral and Edit share one panel builder
and entry store. Each has a title (icon first), divider, and add button.
Entries support editing, deletion, drag on a grip, and accessible move buttons.
The store keeps values in a map keyed by opaque ID and orders IDs separately
per role. Reordering affects the order arrays only. Deleting removes just the
selected input; a stale ID resolves to null and is not reused in the same
workspace. `EDTextProcessing.getInput(id)` and `listInputs(role)` return
detached records. Consumers must store the ID, never array position or an
implicit concatenated prompt. Entries are scoped to a loaded workspace (not
written to storage across reloads or account sessions). The selected output
is a session preference. No generation calls consume these entries and the
legacy prompt fields remain independent. Prior single-draft auto-adoption is
intentionally not restored because it would pick/merge inputs before Part 2.
The prior puzzle preview is not recreated in this foundation; the source is
still available in the Dec. 4 checkout.

## Validation

- `node --test scripts/test_experimental_text_entries.cjs`
- `python3 scripts/test_experimental_sidebar_browser.py --width 1280`
- `python3 scripts/test_experimental_sidebar_browser.py --width 420`

The browser harness uses actual static markup, tab handlers, and drawer
scripts in Firefox on a loopback fixture; it does not start the full
application backend or submit inference. Desktop drag is exercised with DOM
drag events; physical handheld touch gestures and existing account integrations
should be checked on the real deployment before promotion.
