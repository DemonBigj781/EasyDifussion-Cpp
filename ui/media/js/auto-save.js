// Saving settings
let saveSettingsConfigTable = document.getElementById("save-settings-config-table")
let saveSettingsConfigOverlay = document.getElementById("save-settings-config")
let resetImageSettingsButton = document.getElementById("reset-image-settings")

const SETTINGS_KEY = "user_settings_v2"

const SETTINGS = {} // key=id. dict initialized in initSettings. { element, default, value, ignore }
const SETTINGS_IDS_LIST = [
    "prompt",
    "seed",
    "random_seed",
    "num_outputs_total",
    "num_outputs_parallel",
    "stable_diffusion_model",
    "clip_skip",
    "vae_model",
    "sampler_name",
    "scheduler_name",
    "width",
    "height",
    "num_inference_steps",
    "guidance_scale",
    "tome_ratio",
    "negative_guidance_min_sigma",
    "distilled_guidance_scale",
    "prompt_strength",
    "tiling",
    "output_format",
    "output_quality",
    "output_lossless",
    "negative_prompt",
    "hidden_positive_prompt",
    "hidden_negative_prompt",
    "stream_image_progress",
    "use_face_correction",
    "gfpgan_model",
    "codeformer_fidelity",
    "codeformer_upscale_faces",
    "use_upscale",
    "upscale_amount",
    "latent_upscaler_steps",
    "block_nsfw",
    "show_only_filtered_image",
    "upscale_model",
    "preview-image",
    "modifier-card-size-slider",
    "theme",
    "sound_toggle",
    "vram_usage_level",
    "confirm_dangerous_actions",
    "profileName",
    "auto_save_settings",
    "apply_color_correction",
    "process_order_toggle",
    "thumbnail_size",
    "auto_scroll",
    "zip_toggle",
    "tree_toggle",
    "json_toggle",
    "extract_lora_from_prompt",
    "embedding-card-size-selector",
    "lora_model",
    "text_encoder_model",
    "enable_vae_tiling",
    "controlnet_enabled",
    "controlnet_alpha",
    "controlnet_union_type",
]

const IGNORE_BY_DEFAULT = []

if (!testDiffusers.checked) {
    SETTINGS_IDS_LIST.push("hypernetwork_model")
    SETTINGS_IDS_LIST.push("hypernetwork_strength")
}

const SETTINGS_SECTIONS = [
    // gets the "keys" property filled in with an ordered list of settings in this section via initSettings
    { id: "editor-inputs", name: "Prompt" },
    { id: "editor-settings", name: "Options" },
    { id: "lora-settings-panel", name: "LoRA Settings" },
    { id: "positive-embeddings-settings-panel", name: "Positive Embeddings" },
    { id: "negative-embeddings-settings-panel", name: "Negative Embeddings" },
    { id: "system-settings", name: "System Settings" },
    { id: "container", name: "Other" },
]

async function initSettings() {
    SETTINGS_IDS_LIST.forEach((id) => {
        var element = document.getElementById(id)
        if (!element) {
            return
        }
        if (id in SETTINGS) {
            // don't create it again
            return
        }
        SETTINGS[id] = {
            key: id,
            element: element,
            label: getSettingLabel(element),
            default: getSetting(element),
            value: getSetting(element),
            ignore: IGNORE_BY_DEFAULT.includes(id),
        }
        element.addEventListener("input", settingChangeHandler)
        element.addEventListener("change", settingChangeHandler)
    })
    var unsorted_settings_ids = [...SETTINGS_IDS_LIST]
    SETTINGS_SECTIONS.forEach((section) => {
        var name = section.name
        var element = document.getElementById(section.id)
        var unsorted_ids = unsorted_settings_ids.map((id) => `#${id}`).join(",")
        var children = unsorted_ids == "" ? [] : Array.from(element.querySelectorAll(unsorted_ids))
        section.keys = []
        children.forEach((e) => {
            section.keys.push(e.id)
        })
        unsorted_settings_ids = unsorted_settings_ids.filter((id) => children.find((e) => e.id == id) == undefined)
    })
    loadSettings()
}

function getSetting(element) {
    if (element.dataset && "path" in element.dataset) {
        return element.dataset.path
    }
    if (typeof element === "string" || element instanceof String) {
        element = SETTINGS[element].element
    }
    if (element.type == "checkbox") {
        return element.checked
    }
    return element.value
}
function setSetting(element, value) {
    if (typeof element === "string") element = SETTINGS[element].element
    if (element.dataset && "path" in element.dataset) {
        element.dataset.path = value
        return // no need to dispatch any event here because the models are not loaded yet
    }
    if (typeof element === "string" || element instanceof String) {
        element = SETTINGS[element].element
    }
    SETTINGS[element.id].value = value
    if (getSetting(element) == value) {
        return // no setting necessary
    }
    if (element.type == "checkbox") {
        element.checked = value
    } else {
        element.value = value
    }
    element.dispatchEvent(new Event("input"))
    element.dispatchEvent(new Event("change"))
}

const MODEL_PROFILES_KEY = "model_generation_profiles_v1"
const GLOBAL_SETTINGS = new Set(["auto_save_settings", "stable_diffusion_model", "theme", "sound_toggle", "confirm_dangerous_actions", "profileName", "thumbnail_size", "auto_scroll", "zip_toggle", "tree_toggle", "json_toggle", "modifier-card-size-slider", "embedding-card-size-selector", "process_order_toggle"])
let activeModelProfile = ""
var CURRENTLY_LOADING_SETTINGS = false
function readLocalJSON(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key)) || fallback } catch (_) { return fallback }
}
function modelProfileKey(model = stableDiffusionModelField.value) {
    const tags = (typeof modelsDB !== "undefined" && modelsDB?.["stable-diffusion"]?.[model]?.tags) || []
    for (const tag of tags) {
        if (/^sd_v1_|^sd15$|^sd1\.5$|^instruct_pix2pix$/.test(tag)) return "sd15"
        if (/^sd_v2_/.test(tag)) return "sd2"
        if (/^sd_xl_|^sdxl$/.test(tag)) return "sdxl"
        if (/^sd3/.test(tag)) return "sd3"
        if (/^flux/.test(tag)) return "flux"
        if (/^(chroma|anima|qwen|wan|mochi|ltx|svd)/.test(tag)) return tag
    }
    return "model:" + model
}
function snapshot(global) {
    return Object.values(SETTINGS).filter(s => GLOBAL_SETTINGS.has(s.key) === global)
        .map(s => ({key:s.key, value:getSetting(s.element), ignore:false}))
}
function saveSettings() {
    if (CURRENTLY_LOADING_SETTINGS) return
    if (!document.getElementById("auto_save_settings").checked) {
        localStorage.setItem(SETTINGS_KEY, JSON.stringify([{key:"auto_save_settings",value:false,ignore:false}]))
        localStorage.removeItem(MODEL_PROFILES_KEY)
        return
    }
    const profiles = readLocalJSON(MODEL_PROFILES_KEY, {})
    profiles[activeModelProfile || modelProfileKey()] = snapshot(false)
    localStorage.setItem(MODEL_PROFILES_KEY, JSON.stringify(profiles))
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(snapshot(true)))
}
function applySaved(entries) {
    for (const entry of entries || []) {
        if (SETTINGS[entry.key] && "value" in entry) setSetting(SETTINGS[entry.key].element, entry.value)
    }
}
function restoreModelProfile() {
    if (CURRENTLY_LOADING_SETTINGS || !document.getElementById("auto_save_settings").checked) return
    const key = modelProfileKey()
    if (key === activeModelProfile) return
    activeModelProfile = key
    const profiles = readLocalJSON(MODEL_PROFILES_KEY, {})
    CURRENTLY_LOADING_SETTINGS = true
    try {
        applySaved(snapshot(false).map(s => ({key:s.key,value:SETTINGS[s.key].default})))
        applySaved(profiles[key])
    } finally { CURRENTLY_LOADING_SETTINGS = false }
    saveSettings()
}
function loadSettings() {
    const old = readLocalJSON(SETTINGS_KEY, [])
    CURRENTLY_LOADING_SETTINGS = true
    try {
        if (old.some(s => s.key === "auto_save_settings" && s.value === false)) {
            setSetting("auto_save_settings", false)
            return
        }
        applySaved(old.filter(s => GLOBAL_SETTINGS.has(s.key)))
        activeModelProfile = modelProfileKey()
        const profiles = readLocalJSON(MODEL_PROFILES_KEY, {})
        const history = readLocalJSON("modelNegativePromptHistory", {})
        const mapping = {negativePrompt:"negative_prompt",steps:"num_inference_steps",guidance:"guidance_scale",use_vae_model:"vae_model",use_text_encoder_model:"text_encoder_model"}
        for (const [model, entry] of Object.entries(history).sort((a,b)=>(b[1].timestamp||0)-(a[1].timestamp||0))) {
            const key = modelProfileKey(model)
            if (!profiles[key]) profiles[key] = Object.entries(mapping).filter(([k]) => entry[k] != null).map(([k,v])=>({key:v,value:entry[k]}))
        }
        if (!profiles[activeModelProfile]) profiles[activeModelProfile] = old.filter(s => !GLOBAL_SETTINGS.has(s.key))
        localStorage.setItem(MODEL_PROFILES_KEY, JSON.stringify(profiles))
        applySaved(profiles[activeModelProfile])
    } finally { CURRENTLY_LOADING_SETTINGS = false }
    saveSettings()
}
document.addEventListener("refreshModels", restoreModelProfile)
document.getElementById("stable_diffusion_model")?.addEventListener("change", restoreModelProfile)

function loadDefaultSettingsSection(section_id) {
    CURRENTLY_LOADING_SETTINGS = true
    var section = SETTINGS_SECTIONS.find((s) => s.id == section_id)
    section.keys.forEach((key) => {
        var setting = SETTINGS[key]
        setting.value = setting.default
        setSetting(setting.element, setting.value)
    })
    CURRENTLY_LOADING_SETTINGS = false
    saveSettings()
}

function settingChangeHandler(event) {
    if (!CURRENTLY_LOADING_SETTINGS) {
        var element = event.target
        if (element.id === "stable_diffusion_model") { restoreModelProfile(); saveSettings(); return }
        var value = getSetting(element)
        if (value != SETTINGS[element.id].value) {
            SETTINGS[element.id].value = value
            saveSettings()
        }
    }
}

function getSettingLabel(element) {
    var labelElement = document.querySelector(`label[for='${element.id}']`)
    var label = labelElement?.innerText || element.id
    var truncate_length = 30
    if (label.includes(" (")) {
        label = label.substring(0, label.indexOf(" ("))
    }
    if (label.length > truncate_length) {
        label = label.substring(0, truncate_length - 3) + "..."
    }
    label = label.replace("➕", "")
    label = label.replace("➖", "")
    return label
}

function fillSaveSettingsConfigTable() {
    saveSettingsConfigTable.textContent = ""
    SETTINGS_SECTIONS.forEach((section) => {
        var section_row = `<tr><th>${section.name}</th><td></td></tr>`
        saveSettingsConfigTable.insertAdjacentHTML("beforeend", section_row)
        section.keys.forEach((key) => {
            var setting = SETTINGS[key]
            var element = setting.element
            var checkbox_id = `shouldsave_${element.id}`
            var is_checked = setting.ignore ? "" : "checked"
            var value = setting.value
            var value_truncate_length = 30
            if ((typeof value === "string" || value instanceof String) && value.length > value_truncate_length) {
                value = value.substring(0, value_truncate_length - 3) + "..."
            }
            var newrow = `<tr><td><label for="${checkbox_id}">${setting.label}</label></td><td><input id="${checkbox_id}" name="${checkbox_id}" ${is_checked} type="checkbox" ></td><td><small>(${value})</small></td></tr>`
            saveSettingsConfigTable.insertAdjacentHTML("beforeend", newrow)
            var checkbox = document.getElementById(checkbox_id)
            checkbox.addEventListener("input", (event) => {
                setting.ignore = !checkbox.checked
                saveSettings()
            })
        })
    })
    prettifyInputs(saveSettingsConfigTable)
}

// configureSettingsSaveBtn

var autoSaveSettings = document.getElementById("auto_save_settings")
resetImageSettingsButton.addEventListener("click", (event) => {
    loadDefaultSettingsSection("editor-settings")
    event.stopPropagation()
})

function tryLoadOldSettings() {
    console.log("Loading old user settings")
    // load v1 auto-save.js settings
    var old_map = {
        guidance_scale_slider: "guidance_scale",
        prompt_strength_slider: "prompt_strength",
    }
    var settings_key_v1 = "user_settings"
    var saved_settings_text = localStorage.getItem(settings_key_v1)
    if (saved_settings_text) {
        var saved_settings = JSON.parse(saved_settings_text)
        Object.keys(saved_settings.should_save).forEach((key) => {
            key = key in old_map ? old_map[key] : key
            if (!(key in SETTINGS)) return
            SETTINGS[key].ignore = !saved_settings.should_save[key]
        })
        Object.keys(saved_settings.values).forEach((key) => {
            key = key in old_map ? old_map[key] : key
            if (!(key in SETTINGS)) return
            var setting = SETTINGS[key]
            if (!setting.ignore) {
                setting.value = saved_settings.values[key]
                setSetting(setting.element, setting.value)
            }
        })
        localStorage.removeItem(settings_key_v1)
    }

    // load old individually stored items
    var individual_settings_map = {
        // maps old localStorage-key to new SETTINGS-key
        soundEnabled: "sound_toggle",
        saveToDisk: "save_to_disk",
        useCPU: "use_cpu",
        diskPath: "diskPath",
        useFaceCorrection: "use_face_correction",
        useUpscaling: "use_upscale",
        showOnlyFilteredImage: "show_only_filtered_image",
        streamImageProgress: "stream_image_progress",
        outputFormat: "output_format",
        autoSaveSettings: "auto_save_settings",
    }
    Object.keys(individual_settings_map).forEach((localStorageKey) => {
        var localStorageValue = localStorage.getItem(localStorageKey)
        if (localStorageValue !== null) {
            let key = individual_settings_map[localStorageKey]
            var setting = SETTINGS[key]
            if (!setting) {
                console.warn(`Attempted to map old setting ${key}, but no setting found`)
                return null
            }
            if (
                setting.element.type == "checkbox" &&
                (typeof localStorageValue === "string" || localStorageValue instanceof String)
            ) {
                localStorageValue = localStorageValue == "true"
            }
            setting.value = localStorageValue
            setSetting(setting.element, setting.value)
            localStorage.removeItem(localStorageKey)
        }
    })
}
