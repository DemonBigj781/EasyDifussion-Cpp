// Per-module native backend routing. Controls live in System Settings.

;(async function () {
    "use strict"
    if (window.NativeDeviceRouting) return

    const auth = await fetch("/auth/status", {cache:"no-store"}).then(r => r.ok ? r.json() : {}).catch(()=>({}))
    if (!auth.authenticated || ![1,2].includes(auth.user?.access_level)) return
    const STATE_KEY = "easy-diffusion-native-device-routing-v1"
    const SETTINGS_ID = "native-device-routing-settings"
    const ADVANCED_KEY = "easy-diffusion-advanced-device-configuration-v1"
    const mountedGroups = new Set()
    const selectSets = new Map()
    let devices = []

    const IMAGE_MODULES = [
        ["diffusion", "KSampler / denoising"],
        ["te", "Conditioning / text encoders"],
        ["llm", "LLM conditioning"],
        ["vae_encode", "VAE encoding"],
        ["vae_decode", "VAE decoding"],
        ["controlnet", "ControlNet"],
        ["clip_vision", "CLIP-Vision encoding"],
        ["ip_adapter", "IP-Adapter projection"],
        ["photomaker", "Identity encoding"],
        ["upscaler", "Latent / model upscaling"],
        ["detector", "Detection / detailing"],
        ["latent_interposer_encode", "Encode latent interposer"],
        ["latent_interposer_decode", "Decode latent interposer"],
    ]

    const VIDEO_MODULES = [
        ["diffusion", "KSampler / video denoising"],
        ["te", "Conditioning / text encoders"],
        ["llm", "LLM conditioning"],
        ["vae_encode", "Video VAE encoding"],
        ["vae_decode", "Video VAE decoding"],
        ["clip_vision", "Image / CLIP-Vision encoding"],
        ["latent_interposer_encode", "Encode latent interposer"],
        ["latent_interposer_decode", "Decode latent interposer"],
    ]

    const state = {image:{},video:{}}
    let loadedModel = "", loadVersion = 0, loading = true
    function selectedModel() {
        const model = document.getElementById("device-profile-model")?.value || "*"
        const type = document.getElementById("device-profile-type")?.value || "*"
        return model !== "*" ? model : type !== "*" ? "type:"+type : "*"
    }
    function category() { return document.getElementById("device-profile-category").value }
    function catalog() {
        const source = ["video","video_edit"].includes(category()) ? "video" : "stable-diffusion"
        return Object.entries(modelsDB?.[source] || {}).map(([name,m]) => ({name,type:(m.tags||[]).find(t=>!["stable-diffusion","video"].includes(t))||"unknown"}))
    }
    function populateModels(resetType=false) {
        const type = document.getElementById("device-profile-type"), model = document.getElementById("device-profile-model")
        const oldType = resetType ? "*" : type.value, oldModel = resetType ? "*" : model.value
        const items = catalog()
        type.replaceChildren(new Option("All model types","*"), ...[...new Set(items.map(m=>m.type))].sort().map(t=>new Option(t,t)))
        type.value = [...type.options].some(o=>o.value===oldType) ? oldType : "*"
        model.replaceChildren(new Option("All models","*"), ...items.filter(m=>type.value==="*"||m.type===type.value).map(m=>new Option(m.name,m.name)))
        model.value = [...model.options].some(o=>o.value===oldModel) ? oldModel : "*"
        document.getElementById("device-profile-notice").textContent = category()==="animation_edit" ? "Unused — reserved for future animation editing." : "Assignments inherit from model type, then category defaults."
    }
    async function loadProfiles() {
        const model = selectedModel(), version = ++loadVersion, scope = category()
        loading = true
        for (const selects of selectSets.values()) for (const select of selects) select.disabled = true
        try {
            if (!model) return
            const values = await Promise.all([scope].map(async scope => {
                const r = await fetch("/device-profiles?" + new URLSearchParams({scope,model}), {cache:"no-store"})
                if (!r.ok) throw Error("Device profile load failed")
                return r.json()
            }))
            if (version !== loadVersion) return
            loadedModel = model
            state.image = values[0]
            for (const selects of selectSets.values()) for (const select of selects) {
                select.dataset.savedValue = state[select.dataset.scope]?.[select.dataset.module] || ""
                select.value = select.dataset.savedValue
                populateSelect(select)
            }
        } catch(e) { console.warn(e); loadedModel = "" }
        finally { if(version === loadVersion) { loading = false; for(const selects of selectSets.values()) for(const select of selects) select.disabled = !loadedModel || !devices.length } }
    }

    function humanBytes(bytes) {
        const value = Number(bytes)
        if (!Number.isFinite(value) || value <= 0) return ""
        return `${(value / 1073741824).toFixed(value >= 10737418240 ? 0 : 1)} GiB`
    }

    function deviceLabel(device) {
        const description = String(device.description || device.selector || "device")
        const backend = String(device.backend || "").toUpperCase()
        const memory = humanBytes(device.memory_total)
        return [description, backend, memory].filter(Boolean).join(" · ")
    }

    function selectKey(scope, module) {
        return `${scope}:${module}`
    }

    function populateSelect(select) {
        const current = select.value || select.dataset.savedValue || ""
        select.replaceChildren(new Option("Inherit default", ""), new Option("Automatic", "automatic"))
        for (const device of devices) {
            if (!device?.selector) continue
            select.appendChild(new Option(deviceLabel(device), String(device.selector)))
        }
        const exists = Array.from(select.options).some((option) => option.value === current)
        if (!exists && current) {
            const missing = new Option(`${current} · unavailable in this backend`, current)
            missing.disabled = true
            select.appendChild(missing)
        }
        select.value = current
        select.disabled = loading || devices.length === 0
        select.title = devices.length
            ? "Select the native compute device for this inference module."
            : "No native backend devices are currently available."
    }

    async function synchronize(scope, module, value, source) {
        if (loading || loadedModel !== selectedModel()) return
        const model = loadedModel
        scope = category()
        try {
            const r = await fetch("/device-profiles", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({scope,model,assignments:{[module]:value},co_locate:!advanced.checked})})
            if (!r.ok) throw Error("Device profile save failed")
            if (model !== selectedModel() || scope !== category()) return
        } catch(e) { console.warn(e); await loadProfiles(); return }
        state.image[module] = value
        for (const select of selectSets.get(selectKey("image", module)) || []) {
            if (select !== source) select.value = value
        }

    }

    function createSelect(scope, module, label) {
        const select = document.createElement("select")
        select.className = "native-device-select"
        select.dataset.scope = scope
        select.dataset.module = module
        select.dataset.savedValue = state[scope]?.[module] || ""
        select.setAttribute("aria-label", `${label} device`)
        const key = selectKey(scope, module)
        if (!selectSets.has(key)) selectSets.set(key, new Set())
        selectSets.get(key).add(select)
        select.addEventListener("change", () => synchronize(scope, module, select.value, select))
        populateSelect(select)
        return select
    }

    const DESCRIPTIONS = {
        diffusion: "Runs the denoising steps, regardless of where the checkpoint is loaded.",
        te: "Runs text encoding, regardless of where the encoder weights are loaded.",
        llm: "Runs language-model conditioning.",
        vae_encode: "Converts input images or frames to latents.",
        vae_decode: "Converts latents to images or frames.",
        controlnet: "Applies structural guidance.",
        clip_vision: "Encodes image references.",
        ip_adapter: "Projects image prompt conditioning.",
        photomaker: "Encodes identity references.",
        upscaler: "Increases output resolution.",
        detector: "Finds regions for detailing.",
        latent_interposer_encode: "Adapts latents before sampling.",
        latent_interposer_decode: "Adapts latents before decoding.",
    }

    function mountGroup(container, scope, descriptors, heading = "Compute devices", asTable = false) {
        if (!container) return null
        const groupKey = `${scope}:${container.closest("[id]")?.id || container.id}:${descriptors.map((item) => item.module).join(",")}`
        if (mountedGroups.has(groupKey)) return null
        mountedGroups.add(groupKey)

        const section = document.createElement("div")
        section.className = "native-device-routing-group"
        const title = document.createElement("strong")
        title.className = "native-device-routing-title"
        title.textContent = heading
        section.appendChild(title)
        const grid = document.createElement(asTable ? "table" : "div")
        grid.className = asTable ? "device-manager-table" : "device-manager-grid"
        let rows
        if (asTable) {
            grid.setAttribute("aria-label", heading)
            grid.innerHTML = '<thead><tr><th scope="col">Module</th><th scope="col">Device</th></tr></thead>'
            rows = grid.createTBody()
        }
        for (const descriptor of descriptors) {
            const label = document.createElement("label")
            label.className = "device-manager-card"
            const title = document.createElement("span")
            title.textContent = descriptor.label
            const select = descriptor.preview ? document.createElement("select") : createSelect(scope, descriptor.module, descriptor.label)
            if (descriptor.preview) {
                select.append(new Option("Pending hookup"))
                select.disabled = true
                label.htmlFor = "preview-" + descriptor.module
            } else {
                label.htmlFor = scope + "-" + descriptor.module + "-device-" + selectSets.get(selectKey(scope, descriptor.module)).size
            }
            select.id = label.htmlFor
            if (asTable) {
                const row = rows.insertRow()
                const name = document.createElement("th")
                name.scope = "row"
                label.classList.remove("device-manager-card")
                label.append(title)
                name.append(label)
                if (descriptor.description || DESCRIPTIONS[descriptor.module]) {
                    const detail = document.createElement("small")
                    detail.textContent = descriptor.description || DESCRIPTIONS[descriptor.module]
                    name.append(detail)
                }
                row.append(name)
                row.insertCell().append(select)
            } else {
                label.append(title, select)
                grid.append(label)
            }
        }
        section.appendChild(grid)
        container.appendChild(section)
        return section
    }

    async function refresh() {
        try {
            const response = await fetch("/get/backend_devices", { cache: "no-store" })
            if (!response.ok) throw new Error(`HTTP ${response.status}`)
            const payload = await response.json()
            devices = Array.isArray(payload.devices) ? payload.devices : []
        } catch (error) {
            devices = []
            console.warn("Native device discovery failed", error)
        }
        for (const selects of selectSets.values()) {
            for (const select of selects) populateSelect(select)
        }
        document.dispatchEvent(new CustomEvent("nativeBackendDevices", { detail: { devices } }))
        return devices
    }

    function assignmentFor(scope) {
        const assignments = state[scope] || {}
        return Object.entries(assignments)
            .filter(([, selector]) => typeof selector === "string" && selector)
            .map(([module, selector]) => `${module}=${selector}`)
            .join(",")
    }

    window.NativeDeviceRouting = Object.freeze({ mountGroup, refresh, assignmentFor })

    if (!document.getElementById("native-device-routing-style")) {
        const style = document.createElement("style")
        style.id = "native-device-routing-style"
        style.textContent = `
            #system-settings-table > [data-setting-id="native_device_routing"] { flex-wrap: wrap; }
            #system-settings-table > [data-setting-id="native_device_routing"] > div:nth-child(2) { min-width: 0; }
            #system-settings-table > [data-setting-id="native_device_routing"] > div:nth-child(3) {
                box-sizing: border-box;
                flex: 0 0 100%;
                justify-content: stretch;
                padding: 0 14px 14px 75px;
                text-align: left;
                width: 100%;
            }
            .native-device-routing-settings { display: flex !important; flex-direction: column !important; gap: 12px; min-width: 0; width: 100%; }
            .native-device-routing-group { margin: 0; padding: 10px; border: 1px solid var(--background-color3, #444); border-radius: var(--input-border-radius, 6px); }
            .native-device-routing-title { display: block; margin-bottom: 8px; }
            @media (max-width: 760px) {
                #system-settings-table > [data-setting-id="native_device_routing"] > div:nth-child(3) { padding: 0 10px 14px; }
            }
        `
        document.head.appendChild(style)
    }

    const page = document.createElement("div")
    page.className = "panel-box device-manager-panel"
    page.innerHTML = `<h2>Device Manager</h2>
      <div class="device-manager-grid device-manager-filters" role="group" aria-label="Model filters"><label class="device-manager-card"><span>Model Category</span>
      <select id="device-profile-category"><option value="image">Image</option><option value="image_edit">Image Edit</option><option value="animation">Animation</option><option value="animation_edit">Animation Edit — Unused</option><option value="video">Video</option><option value="video_edit">Video Edit</option></select></label>
      <label class="device-manager-card"><span>Model Type</span><select id="device-profile-type"></select></label>
      <label class="device-manager-card"><span>Model</span><select id="device-profile-model"></select></label></div>
      <p id="device-profile-notice"></p><div id="device-profile-controls" class="device-manager-assignment-grid"></div>`
    createTab({id:"device-manager",label:"Device Manager",icon:"microchip",content:page})
    const controls = page.querySelector("#device-profile-controls")
    const loader = document.createElement("div")
    loader.className = "native-device-routing-group"
    loader.innerHTML = '<strong class="native-device-routing-title">Main Loader</strong>'
        + '<p class="device-manager-section-note" id="weight-routing-note">Where weights are held after loading, not where they run. UI preview only; the backend still handles placement.</p>'
        + '<table class="device-manager-table" aria-label="Main Loader"><thead><tr><th scope="col">Weights</th><th scope="col">Load into</th></tr></thead><tbody>'
        + '<tr><th scope="row"><label for="weight-placement-checkpoint">Checkpoint</label><small>Main model weights.</small></th><td><select disabled id="weight-placement-checkpoint" aria-describedby="weight-routing-note"><option>Backend default</option><option>CPU RAM</option><option>GPU memory</option></select></td></tr>'
        + '<tr><th scope="row"><label for="weight-placement-encoder">CLIP / text encoder</label><small>Bundled encoder or a separate file selected in Image Settings.</small></th><td><select disabled id="weight-placement-encoder" aria-describedby="weight-routing-note"><option>Backend default</option><option>CPU RAM</option><option>GPU memory</option></select></td></tr>'
        + '</tbody></table>'
    loader.classList.add("device-manager-placement")
    controls.appendChild(loader)
    const compute = mountGroup(controls, "image", [
        {module: "diffusion", label: "KSampler"},
        {module: "te", label: "CLIP / text encoder"},
    ], "Main processing", true)
    compute.querySelector("thead th:nth-child(2)").textContent = "Run on"
    compute.classList.add("device-manager-processing")
    const vaeModules = ["vae_encode", "vae_decode", "latent_interposer_encode", "latent_interposer_decode"]
    const vaeRoles = [
        {module: "vae_encode", label: "Encode VAE", description: "Encodes inputs before the chain."},
        {module: "vae_intermediary", label: "Intermediary VAE", description: "Used by a step in the middle of the chain.", preview: true},
        {module: "vae_decode", label: "Decode VAE", description: "Decodes the final output."},
    ]
    const vaeLoader = document.createElement("div")
    vaeLoader.className = "native-device-routing-group"
    vaeLoader.innerHTML = '<strong class="native-device-routing-title">VAE loading</strong>'
        + '<p class="device-manager-section-note">UI preview only; placement is not connected to the backend.</p>'
        + '<table class="device-manager-table" aria-label="VAE loading"><thead><tr><th scope="col">VAE role</th><th scope="col">Load into</th></tr></thead><tbody>'
        + vaeRoles.map(({module,label,description}) =>
            '<tr><th scope="row"><label for="weight-placement-' + module + '">' + label + '</label><small>' + description + '</small></th>'
            + '<td><select disabled id="weight-placement-' + module + '"><option>Backend default</option><option>CPU RAM</option><option>GPU memory</option></select></td></tr>'
        ).join("") + '</tbody></table>'
    vaeLoader.classList.add("device-manager-placement")
    controls.appendChild(vaeLoader)
    const vaeGroup = mountGroup(controls, "image", vaeRoles, "VAE processing", true)
    vaeGroup.querySelector("thead th:nth-child(2)").textContent = "Run on"
    vaeGroup.classList.add("device-manager-processing")
    const latentGroup = mountGroup(controls, "image",
        IMAGE_MODULES.filter(([module]) => module.startsWith("latent_interposer_")).map(([module,label])=>({module,label})),
        "Latent interposer models", true)
    latentGroup.classList.add("device-manager-other")
    latentGroup.querySelector("thead th:nth-child(2)").textContent = "Run on"
    const vaeNote = document.createElement("p")
    vaeNote.className = "device-manager-section-note"
    vaeNote.textContent = "Control VAE is the target VAE for a ControlV Interpose entry. It sets the latent format for following controls without changing the main encode or decode VAE. There is no separate device selector for it yet."
    latentGroup.querySelector("table").after(vaeNote)
    const controlProcessors = [
        {module: "controlnet", label: "ControlNet", description: "Runs ControlNet on the existing shared control backend."},
        {module: "control_uni", label: "Uni-ControlNet", description: "Unified conditioning for SD1.x. Independent routing is pending.", preview: true},
        {module: "controlnet_union", label: "ControlNet Union", description: "Multiple control types in one SDXL model. Independent routing is pending.", preview: true},
        {module: "control_lite", label: "Lite", description: "ControlNet-LLLite. Independent routing is pending.", preview: true},
        {module: "ip_adapter", label: "IP-Adapter", description: "Runs image-reference projection."},
    ]
    const controlGroup = mountGroup(controls, "image", controlProcessors, "Control processing", true)
    controlGroup.classList.add("device-manager-other")
    controlGroup.querySelector("thead th:nth-child(2)").textContent = "Run on"
    const other = mountGroup(controls, "image",
        IMAGE_MODULES.filter(([module]) => !["diffusion", "te", ...vaeModules, ...controlProcessors.map(processor => processor.module)].includes(module)).map(([module,label])=>({module,label})),
        "Other device assignments", true)
    other.classList.add("device-manager-other")
    const setting = document.createElement("div")
    setting.className = "panel-box device-manager-advanced-setting"
    setting.innerHTML = '<label><input type="checkbox" role="switch" id="advanced-device-configuration" aria-describedby="advanced-device-hint"> Advanced Configuration</label>'
        + '<small id="advanced-device-hint">Off: one device choice. On: show separate loading and processing choices. Weight placement is a preview and is not yet applied.</small>'
    const settings = document.getElementById("system-settings")
    if (settings) settings.querySelector("#system-settings-table").before(setting)
    else page.querySelector("h2").after(setting)
    const advanced = setting.querySelector("input")
    try { advanced.checked = localStorage.getItem(ADVANCED_KEY) === "1" } catch {}
    const modeHeadings = [compute, vaeGroup].map(group => group.querySelector("thead th:nth-child(2)"))
    const samplerLabel = compute.querySelector("tbody label span")
    const modeNote = document.createElement("p")
    modeNote.className = "device-manager-section-note"
    compute.querySelector("table").before(modeNote)
    function renderMode() {
        controls.classList.toggle("device-manager-split", advanced.checked)
        for (const section of [loader, vaeLoader]) section.hidden = !advanced.checked
        for (const heading of modeHeadings) heading.textContent = advanced.checked ? "Run on" : "Load & run on"
        samplerLabel.textContent = advanced.checked ? "KSampler" : "Checkpoint / KSampler"
        modeNote.textContent = advanced.checked ? "" : "Saving a device in Simple mode uses it for both loading and processing on supported backends. Existing assignments keep their behavior until saved again."
        modeNote.hidden = advanced.checked
    }
    advanced.addEventListener("change", () => {
        try { localStorage.setItem(ADVANCED_KEY, advanced.checked ? "1" : "0") } catch {}
        renderMode()
    })
    renderMode()
    page.querySelector("#device-profile-category").addEventListener("change",()=>{populateModels(true);loadProfiles()})
    page.querySelector("#device-profile-type").addEventListener("change",()=>{populateModels();loadProfiles()})
    page.querySelector("#device-profile-model").addEventListener("change",loadProfiles)
    populateModels(true)
    await refresh()
    await loadProfiles()
    document.addEventListener("refreshModels",()=>{populateModels();refresh();loadProfiles()})
})()
