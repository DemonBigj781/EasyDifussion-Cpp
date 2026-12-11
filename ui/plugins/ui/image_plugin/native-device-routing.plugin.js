// Per-module native backend routing. Controls live in System Settings.

;(async function () {
    "use strict"
    if (window.NativeDeviceRouting) return

    const auth = await fetch("/auth/status", {cache:"no-store"}).then(r => r.ok ? r.json() : {}).catch(()=>({}))
    if (!auth.authenticated || ![1,2].includes(auth.user?.access_level)) return
    if (window.EDSettingsPolicy && !(await window.EDSettingsPolicy.ready).canWriteServer) return
    const STATE_KEY = "easy-diffusion-native-device-routing-v1"
    const SETTINGS_ID = "native-device-routing-settings"
    const mountedGroups = new Set()
    const selectSets = new Map()
    let devices = []

    const IMAGE_MODULES = [
        ["diffusion", "KSampler / denoising"],
        ["te", "Conditioning / text encoders"],
        ["llm", "LLM conditioning"],
        ["vae_encode", "VAE encoding"],
        ["vae_decode", "VAE decoding"],
        ["controlnet", "ControlNet / LLLite"],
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
            const r = await fetch("/device-profiles", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({scope,model,assignments:{[module]:value}})})
            if (!r.ok) throw Error("Device profile save failed")
            if (model !== selectedModel()) return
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

    function mountGroup(container, scope, descriptors, heading = "Compute devices") {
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
        const grid = document.createElement("div")
        grid.className = "native-device-routing-grid"
        for (const descriptor of descriptors) {
            const label = document.createElement("label")
            label.textContent = descriptor.label
            const select = createSelect(scope, descriptor.module, descriptor.label)
            label.htmlFor = `${scope}-${descriptor.module}-device-${selectSets.get(selectKey(scope, descriptor.module)).size}`
            select.id = label.htmlFor
            grid.append(label, select)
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
            .native-device-routing-grid { display: grid; grid-template-columns: minmax(145px, auto) minmax(180px, 1fr); gap: 7px 10px; align-items: center; }
            .native-device-routing-grid select { width: 100%; min-width: 0; }
            @media (max-width: 760px) {
                #system-settings-table > [data-setting-id="native_device_routing"] > div:nth-child(3) { padding: 0 10px 14px; }
                .native-device-routing-settings, .native-device-routing-grid { grid-template-columns: 1fr; }
            }
        `
        document.head.appendChild(style)
    }

    const page = document.createElement("div")
    page.className = "panel-box"
    page.innerHTML = `<h2>Device Manager</h2>
      <label for="device-profile-category">Model Category</label>
      <select id="device-profile-category"><option value="image">Image</option><option value="image_edit">Image Edit</option><option value="animation">Animation</option><option value="animation_edit">Animation Edit — Unused</option><option value="video">Video</option><option value="video_edit">Video Edit</option></select>
      <label for="device-profile-type">Model Type</label><select id="device-profile-type"></select>
      <label for="device-profile-model">Model</label><select id="device-profile-model"></select>
      <p id="device-profile-notice"></p><div id="device-profile-controls"></div>`
    createTab({id:"device-manager",label:"Device Manager",icon:"microchip",content:page})
    mountGroup(page.querySelector("#device-profile-controls"),"image",IMAGE_MODULES.map(([module,label])=>({module,label})), "Module device assignments")
    page.querySelector("#device-profile-category").addEventListener("change",()=>{populateModels(true);loadProfiles()})
    page.querySelector("#device-profile-type").addEventListener("change",()=>{populateModels();loadProfiles()})
    page.querySelector("#device-profile-model").addEventListener("change",loadProfiles)
    populateModels(true)
    await refresh()
    await loadProfiles()
    document.addEventListener("refreshModels",()=>{populateModels();refresh();loadProfiles()})
})()
