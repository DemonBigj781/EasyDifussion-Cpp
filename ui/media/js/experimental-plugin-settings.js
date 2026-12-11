;(() => {
    "use strict"
    // Opt-in mappings of existing legacy settings, not a second preferences store.
    const parameterRows = (...ids) => ids.map(id =>
        '[data-setting-id="' + id + '"]:not([data-save-in-app-config="true"])')
    const tokenizerIds = ["duplicate_token_highlight", "autocomplete_suggestions", "taglist_sfw_setting"]
        .map(id => "spell-tokenizer-plugin_" + id)
    // These two legacy plugins share field IDs. Match the shape of each plugin's own row;
    // the older Spell Tokenizer adds a second direct label, unlike the Prompt Assist template.
    const spellRow = id => 'div:has(> div:nth-child(3) > label[for="' + id + '"])'
    const promptRow = id => "div:has(> div:nth-child(3) > .input-toggle > [id=\"" + id + "\"]):not(" +
        spellRow(id) + ")"
    const bindings = new Map([
        ["online-model-browser", ["#civitai-downloader-settings"]],
        ["clear-vram", ["#clear-vram-settings"]],
        ["spell-tokenizer", tokenizerIds.map(spellRow)],
        ["prompt-assist", [...tokenizerIds, "prompt-assist_spellcheck"].map(promptRow)],
        ["accessibility-improvements", parameterRows("disable_right_click", "contextual_menu_invocation")],
        ["seed-randomizer", parameterRows("seed_randomizer_behavior")],
        ["disable-source-image-zoom", parameterRows("disable_source_image_zoom")],
        ["prompt-translator", parameterRows("prompt_language")],
        ["toggle-spellcheck", parameterRows("enable_spellcheck")],
    ])
    const legacyLocations = new Map([
        ["native-video", "Model and video parameters remain in the legacy Native Video panel."],
        ["wd14-tagger", "Tagger models and controls stay with the legacy image-tagging panel."],
        ["ai-image-critic", "Model and provider controls stay in the legacy Image Critic dialog."],
        ["inpainting-enhancements", "Brush and magic-wand settings stay in the legacy inpainting editor."],
        ["template-manager", "Template, seed and slideshow settings stay in the legacy Template Manager."],
        ["local-storage-manager", "Browser storage tools stay in their existing legacy editor panel."],
        ["file-parser", "Import and parsing options stay in the legacy File Parser workflow."],
        ["model-tools", "Model operations and their parameters stay in the legacy Model Tools tab."],
        ["training", "Training configuration stays in the legacy Training tab."],
        ["auto-scroll", "The existing toggle remains in the legacy preview toolbar."],
        ["cpp-gifs", "The GIF setting remains in the legacy output-format selector."],
    ])
    const restricted = new Set(["online-model-browser", "clear-vram"])
    const mounted = new WeakMap()

    function mount(container) {
        if (mounted.has(container)) return mounted.get(container)
        const preferences = window.LocalPluginPreferences
        const info = document.createElement("p")
        info.setAttribute("role", "status")
        const list = document.createElement("div")
        container.append(info, list)
        const entries = new Map()
        const moved = new Map()
        const listeners = new AbortController()
        const listenersOption = {signal: listeners.signal}
        const observer = new MutationObserver(() => render())
        let active = false, privileged = false, locked = false, epoch = 0

        function restore(node, marker) {
            marker.replaceWith(node)
            moved.delete(node)
        }
        function render() {
            const enabled = active ? preferences?.getEnabled() ?? new Set() : new Set()
            const allowed = plugin => enabled.has(plugin.id) && (!restricted.has(plugin.id) || privileged)
            const wanted = preferences?.catalog.filter(allowed) ?? []
            const wantedIds = new Set(wanted.map(plugin => plugin.id))
            for (const [node, record] of moved) {
                if (!wantedIds.has(record.id)) restore(node, record.marker)
            }
            for (const [id, row] of entries) if (!wantedIds.has(id)) {
                row.section.remove()
                entries.delete(id)
            }
            for (const plugin of wanted) {
                if (!entries.has(plugin.id)) {
                    const section = document.createElement("section")
                    section.dataset.pluginConfiguration = plugin.id
                    const heading = document.createElement("h4")
                    heading.textContent = plugin.name
                    const hint = document.createElement("p")
                    const controls = document.createElement("div")
                    controls.className = "parameters-table"
                    section.append(heading, hint, controls)
                    entries.set(plugin.id, {section, hint, controls})
                    list.append(section)
                }
                const {hint, controls} = entries.get(plugin.id)
                for (const selector of bindings.get(plugin.id) ?? []) {
                    // Only adopt a known row from the legacy system settings table.
                    const node = document.querySelector("#system-settings-table > " + selector)
                    if (!node) continue
                    const marker = document.createComment("Legacy plugin setting: " + plugin.id)
                    node.before(marker)
                    controls.append(node)
                    moved.set(node, {marker, id: plugin.id})
                }
                hint.hidden = !!controls.children.length
                const message = bindings.has(plugin.id)
                    ? "Existing settings are not available from this session. The plugin may still be loading."
                    : legacyLocations.get(plugin.id) ?? "No settings are bridged here. Any existing controls remain in the legacy interface."
                if (hint.textContent !== message) hint.textContent = message
            }
            const message = wanted.length
                ? "Configure enabled plugins here. Use Plugins to change activation."
                : "No enabled plugins available to configure. Use Plugins to change activation."
            if (info.textContent !== message) info.textContent = message
        }
        async function refreshAccess() {
            privileged = false
            render()
            const attempt = ++epoch
            if (!active || locked) return
            try {
                const response = await fetch("/auth/status", {credentials: "same-origin", cache: "no-store"})
                if (!response.ok) return
                const status = await response.json()
                if (attempt !== epoch || !active || locked) return
                privileged = !!status.authenticated && !status.demo && !status.anonymous &&
                    [1, 2].includes(status.user?.access_level)
                render()
            } catch (_) { /* Leave privileged settings in the legacy view. */ }
        }
        window.addEventListener("local-plugin-preferences-changed", render, listenersOption)
        document.addEventListener("ed:account-signout-start", () => {
            locked = true
            void refreshAccess()
        }, listenersOption)
        document.addEventListener("ed:experimental-owner-changed", () => {
            locked = false
            void refreshAccess()
        }, listenersOption)
        const handle = {
            setActive(next) {
                if (active === !!next) return
                active = !!next
                observer.disconnect()
                const source = document.getElementById("system-settings") || document.getElementById("system-settings-table")
                if (active && source) observer.observe(source, {childList: true, subtree: true})
                void refreshAccess()
            },
            destroy() {
                handle.setActive(false)
                observer.disconnect()
                listeners.abort()
                info.remove()
                list.remove()
                mounted.delete(container)
            },
        }
        mounted.set(container, handle)
        render()
        return handle
    }
    window.ExperimentalPluginSettings = Object.freeze({mount})
})()
