// One catalog and preference store for the Legacy plugin manager.
(() => {
    "use strict"
    if (window.LocalPluginPreferences) return

    const storageKey = "easy-diffusion-enabled-local-plugins-v1"
    const masterKey = "easy-diffusion-optional-plugins-enabled"
    const catalog = Object.freeze([
        { id: "image-modifiers", name: "Image Modifiers (show/hide)", port: "native" },
        { id: "perchance-image", name: "Perchance image", path: "/plugins/core/perchance_plugin/perchance-image.plugin.js", port: "native" },
        { id: "perchance-text", name: "Perchance text", path: "/plugins/core/perchance_plugin/perchance-text.plugin.js", port: "native" },
        { id: "perchance-gallery", name: "Perchance gallery", path: "/plugins/core/perchance_plugin/perchance-gallery.tab.plugin.js", port: "native" },
        { id: "accessibility-improvements", name: "Accessibility improvements", path: "/plugins/core/ui_plugin/accessibility-improvements.plugin.js", port: "native" },
        { id: "animate", name: "Animate", path: "/plugins/core/animate_plugin/animate.plugin.js", port: "native" },
        { id: "daily-folders", name: "Daily output folders", path: "/plugins/core/ui_plugin/daily-folders.plugin.js", port: "native" },
        { id: "disable-source-image-zoom", name: "Disable source-image zoom", path: "/plugins/core/ui_plugin/disable-source-image-zoom.plugin.js", port: "native" },
        { id: "make-image-always-visible", name: "Always-visible Make Image button", path: "/plugins/core/ui_plugin/make-image-button-always-visible.plugin.js", port: "native" },
        { id: "processing-order-quick-toggle", name: "Processing-order quick toggle", path: "/plugins/core/ui_plugin/processing-order-quick-toggle.plugin.js", port: "native" },
        { id: "prompt-diff", name: "Prompt diff", path: "/plugins/core/prompt_plugin/prompt-diff.plugin.js", port: "native" },
        { id: "prompt-translator", name: "Prompt translator (uses Google Translate)", path: "/plugins/core/prompt_plugin/prompt-translator.plugin.js", port: "native" },
        { id: "queue-counter", name: "Queue counter", path: "/plugins/core/ui_plugin/queue-counter.plugin.js", port: "native" },
        { id: "rabbit-hole", name: "Rabbit Hole UI (3.5 / 4 / 4.5)", path: "/plugins/core/rabithole_plugin/rabbithole.plugin.js", port: "native" },
        { id: "random-seed-quick-toggle", name: "Random-seed quick toggle", path: "/plugins/core/ui_plugin/random-seed-quick-toggle.plugin.js", port: "native" },
        { id: "seed-randomizer", name: "Batch seed randomizer", path: "/plugins/core/ui_plugin/seed-randomizer.plugin.js", port: "native" },
        { id: "prompt-assist", name: "Prompt assistance: token estimates, autocomplete and spellcheck (reload)", path: "/plugins/core/prompt_plugin/prompt-assist.plugin.js", port: "native" },
        { id: "spell-tokenizer", name: "Spell tokenizer and merged tag search", path: "/plugins/core/prompt_plugin/spell-tokenizer.plugin.js", port: "native" },
        { id: "stig-image-to-img2img", name: "Stig image-to-img2img tools", path: "/plugins/core/image_plugin/stig-image-to-img2img.plugin.js", port: "native" },
        { id: "stig-image-utilities", name: "Stig image utilities", path: "/plugins/core/image_plugin/stigs-image_utilities.plugin.js", port: "native" },
        { id: "stig-lora-shuttle", name: "Stig LoRA shuttle controls", path: "/plugins/core/lora_plugin/stigs-lora-shuttle-controls.plugin.js", port: "native" },
        { id: "stig-text-to-prompt", name: "Stig text-to-prompt", path: "/plugins/core/prompt_plugin/stig-text2prompt.plugin.js", port: "native" },
        { id: "storyteller", name: "Storyteller tab", path: "/plugins/core/prompt_plugin/storyteller.plugin.js", port: "native" },
        { id: "template-manager", name: "Template manager", path: "/plugins/core/prompt_plugin/template-manager.plugin.js", port: "native" },
        { id: "toggle-spellcheck", name: "Browser spellcheck toggle", path: "/plugins/core/prompt_plugin/toggle-spellcheck.plugin.js", port: "native" },
        { id: "local-storage-manager", name: "LocalStorage Manager", path: "/plugins/core/localstorage_plugin/stig-localstorage.plugin.js", port: "native" },
        { id: "inpainting-enhancements", name: "Inpainting enhancements", path: "/plugins/core/inpaint_plugin/inpainting.plugin.js", port: "native" },
        { id: "ai-image-critic", name: "AI Image Critic", path: "/plugins/core/image_plugin/ai-image-critic.plugin.js", port: "native" },
        { id: "make-very-similar", name: "Make Very Similar", path: "/plugins/core/image_plugin/make-very-similar.plugin.js", port: "native" },
        { id: "modifier-drag-drop", name: "Modifier drag and drop", path: "/plugins/core/modifiers_plugin/Modifiers-dnd.plugin.js", port: "native" },
        { id: "modifier-mouse-wheel", name: "Modifier mouse wheel", path: "/plugins/core/modifiers_plugin/Modifiers-wheel.plugin.js", port: "native" },
        { id: "modifier-toggle", name: "Modifier active/inactive toggle", path: "/plugins/core/modifiers_plugin/modifiers-toggle.plugin.js", port: "native" },
        { id: "pure-noise-image", name: "Pure Noise Image", path: "/plugins/core/image_plugin/pre-noised-image.plugin.js", port: "native" },
        { id: "stig-relocate-modifiers", name: "Stig relocate image modifiers", path: "/plugins/core/modifiers_plugin/stig-relocateModifiers.plugin.js", port: "native" },
        { id: "custom-modifiers", name: "Custom modifiers", path: "/plugins/core/modifiers_plugin/custom-modifiers.plugin.js", port: "native" },
        { id: "tipo-prompt-generator", name: "TIPO Prompt Generator", path: "/plugins/core/tipo_plugin/tipo.plugin.js", port: "native" },
        { id: "clear-vram", name: "Clear VRAM", path: "/plugins/core/ui_plugin/clear-vram.plugin.js", port: "native" },
        { id: "controlnet-architectures", name: "Automatic Uni-ControlNet / ControlNet Union", path: "/plugins/core/controlnet_plugin/controlnet-architectures.plugin.js", port: "native" },
        { id: "controlnet-lllite", name: "ControlNet-LLLite", path: "/plugins/core/controlnet_plugin/controlnet-lllite.plugin.js", port: "native" },
        { id: "ip-adapter", name: "IP-Adapter", path: "/plugins/core/controlnet_plugin/ip-adapter.plugin.js", port: "native" },
        { id: "native-video", name: "Native Video", path: "/plugins/core/video_plugin/native-video.plugin.js", port: "native" },
        { id: "cpp-gifs", name: "Generation-progress GIF", path: "/plugins/core/video_plugin/mads-gifs-cpp.plugin.js", port: "native" },
        { id: "native-image-tools", name: "Native image tools", path: "/plugins/core/image_plugin/native-image-tools.plugin.js", port: "native" },
        { id: "sprite-gpt", name: "SpriteGPT", path: "/plugins/core/image_plugin/sprite-gpt.plugin.js", port: "native" },
        { id: "latent-interposer-encode", name: "Encode latent interposer", path: "/plugins/core/interpose_pugin/latent-interposer-encode.plugin.js", port: "native" },
        { id: "latent-interposer-decode", name: "Decode latent interposer", path: "/plugins/core/interpose_pugin/latent-interposer-decode.plugin.js", port: "native" },
        { id: "wd14-tagger", name: "WD14 Tagger", path: "/plugins/core/wdtagger_plugin/wd14-tagger.plugin.js", port: "native" },
        { id: "post-generation-tools", name: "Post-generation tools", path: "/plugins/core/image_plugin/post-generation-tools.plugin.js", port: "native" },
        { id: "outpaint-tools", name: "Outpainting tools", path: "/plugins/core/outpaint_plugin/OutpaintIt.plugin.js", port: "native" },
        { id: "outpaint-editor", name: "Asymmetric outpainting editor", path: "/plugins/core/outpaint_plugin/outpaint-editor.plugin.js", port: "native" },
        { id: "online-model-browser", name: "Online model browser", path: "/plugins/core/files_plugin/online-model-browser.plugin.js", port: "native" },
        { id: "auto-scroll", name: "Automatic scrolling", path: "/plugins/core/ui_plugin/Autoscroll.plugin.js", port: "native" },
        { id: "lora-prompt-parser", name: "LoRA prompt parser", path: "/plugins/core/lora_plugin/lora-prompt-parser.plugin.js", port: "native" },
        { id: "model-tools", name: "Model tools", path: "/plugins/core/files_plugin/model-tools.plugin.js", port: "native" },
        { id: "training", name: "Training", path: "/plugins/core/training_plugin/training.tab.plugin.js", port: "native" },
        { id: "file-parser", name: "File parser", path: "/plugins/core/files_plugin/fileparser.plugin.js", port: "native" },
    ])
    const knownIds = new Set(catalog.map(plugin => plugin.id))
    let controlInstance = 0
    const visibilityStyle = document.createElement("style")
    visibilityStyle.textContent = `
        html[data-image-modifiers-hidden] #editor-inputs-tags-container,
        html[data-image-modifiers-hidden] #editor-modifiers,
        html[data-image-modifiers-hidden] #modifier-settings-config,
        html[data-image-modifiers-hidden] #cpp-image-modifiers { display: none !important; }
    `
    document.head.append(visibilityStyle)

    function isMasterEnabled() {
        try { return localStorage.getItem(masterKey) === "1" }
        catch { return false }
    }
    function getSelected() {
        try {
            const saved = JSON.parse(localStorage.getItem(storageKey))
            return new Set(Array.isArray(saved) ? saved.filter(id => knownIds.has(id)) : [])
        } catch (error) {
            console.warn("Could not read optional-plugin preferences", error)
            return new Set()
        }
    }
    function getEnabled() {
        return isMasterEnabled() ? getSelected() : new Set()
    }
    function assertWritable() {
        if (window.EDSettingsPolicy && !window.EDSettingsPolicy.current().canPersistBrowser)
            throw new Error("Plugin changes are not available in this session.")
    }
    function setMasterEnabled(enabled) {
        assertWritable()
        if (typeof enabled !== "boolean") throw new TypeError("Plugin state must be a boolean")
        localStorage.setItem(masterKey, enabled ? "1" : "0")
        notify()
    }

    function refreshControls() {
        const enabled = getEnabled()
        document.documentElement.toggleAttribute("data-image-modifiers-hidden", !enabled.has("image-modifiers"))
        if (!enabled.has("image-modifiers")) {
            document.querySelectorAll("dialog#modifier-settings-config[open]").forEach(dialog => dialog.close())
        }
        document.querySelectorAll(".optional-ui-plugin-settings").forEach(container => {
            for (const plugin of catalog) {
                const checkbox = container.querySelector(`[data-optional-plugin-id="${plugin.id}"]`)
                const status = container.querySelector(`[data-optional-plugin-status="${plugin.id}"]`)
                if (checkbox) {
                    checkbox.checked = enabled.has(plugin.id)
                    if (container.pluginCanChange) checkbox.disabled = !container.pluginCanChange(plugin)
                }
                if (status) status.textContent = container.pluginStatusFor
                    ? container.pluginStatusFor(plugin, enabled.has(plugin.id))
                    : enabled.has(plugin.id) ? "enabled" : "disabled"
            }
        })
    }
    function notify() {
        refreshControls()
        window.dispatchEvent(new CustomEvent("local-plugin-preferences-changed", {detail: {enabled: [...getEnabled()]}}))
    }
    function saveEnabled(ids) {
        assertWritable()
        const enabled = new Set([...ids].filter(id => knownIds.has(id)))
        localStorage.setItem(storageKey, JSON.stringify([...enabled]))
        notify()
        return enabled
    }
    function setEnabled(id, enabled) {
        if (!knownIds.has(id)) throw new Error(`Unknown plugin: ${id}`)
        if (typeof enabled !== "boolean") throw new TypeError("Plugin state must be a boolean")
        const ids = getSelected()
        if (enabled) ids.add(id)
        else ids.delete(id)
        return saveEnabled(ids)
    }
    function renderControls(options = {}) {
        const container = document.createElement("div")
        container.className = "optional-ui-plugin-settings"
        container.style.cssText = options.forTab ? "max-width:900px" : "min-width:min(620px,70vw);max-height:45vh;overflow:auto"
        container.pluginStatusFor = options.getStatus
        container.pluginCanChange = options.canChange
        const instance = controlInstance++
        const enabled = getEnabled()
        const errorMessage = document.createElement("p")
        errorMessage.className = "optional-plugin-error"
        errorMessage.setAttribute("role", "status")
        for (const plugin of catalog) {
            const row = document.createElement("div")
            row.className = "optional-ui-plugin-row"
            row.dataset.pluginSearch = `${plugin.name} ${plugin.id}`.toLowerCase()
            row.style.cssText = "display:grid;grid-template-columns:auto 1fr auto;gap:.65rem;align-items:center;padding:.3rem 0"
            const toggle = document.createElement("div")
            toggle.className = "input-toggle"
            const checkbox = document.createElement("input")
            checkbox.id = `optional-plugin-${instance}-${plugin.id}`
            checkbox.type = "checkbox"
            checkbox.checked = enabled.has(plugin.id)
            if (options.canChange) checkbox.disabled = !options.canChange(plugin)
            checkbox.dataset.optionalPluginId = plugin.id
            const switchLabel = document.createElement("label")
            switchLabel.htmlFor = checkbox.id
            switchLabel.title = `Enable or disable ${plugin.name}`
            toggle.append(checkbox, switchLabel)
            const name = document.createElement("label")
            name.htmlFor = checkbox.id
            name.textContent = plugin.name
            const status = document.createElement("small")
            status.dataset.optionalPluginStatus = plugin.id
            status.textContent = options.getStatus ? options.getStatus(plugin, checkbox.checked) : checkbox.checked ? "enabled" : "disabled"
            row.append(toggle, name, status)
            container.append(row)
            checkbox.addEventListener("change", () => {
                errorMessage.textContent = ""
                if (options.canChange && !options.canChange(plugin)) {
                    refreshControls()
                    return
                }
                Promise.resolve().then(() => options.onChange
                    ? options.onChange(plugin, checkbox.checked)
                    : setEnabled(plugin.id, checkbox.checked)
                ).catch(error => {
                    refreshControls()
                    errorMessage.textContent = `Plugin preference was not saved: ${error.message}`
                })
            })
        }
        container.append(errorMessage)
        return container
    }
    window.addEventListener("storage", event => {
        if (event.key === storageKey || event.key === masterKey || event.key === null) notify()
    })
    window.LocalPluginPreferences = Object.freeze({catalog, storageKey, masterKey, isMasterEnabled, setMasterEnabled, getSelected,
        getEnabled, saveEnabled, setEnabled, isEnabled: id => getEnabled().has(id), renderControls, refreshControls})
    refreshControls()
})()
