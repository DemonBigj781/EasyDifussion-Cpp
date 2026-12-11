;(() => {
    "use strict"
    const settings = document.getElementById("system-settings")
    const shell = document.getElementById("container")
    const table = document.getElementById("system-settings-table")
    const tab = document.getElementById("tab-content-settings")
    if (!settings || !shell || !table || !tab) return

    // Role checks here only control presentation. Shared write endpoints enforce policy.
    let policy = {canWriteServer: false, canPersistBrowser: false}
    const ready = Promise.all(["/auth/status", "/get/app_config"].map(async url => {
        const response = await fetch(url, {cache: "no-store", credentials: "same-origin"})
        if (!response.ok) throw new Error("Settings permissions unavailable")
        return response.json()
    })).then(([auth, config]) => {
        const visitor = auth.demo === true || config.kiosk_mode === true
        if (signedOut) return
        const localDeveloper = auth.local_developer === true
        policy = {canWriteServer: !visitor && (localDeveloper || auth.authenticated === true && [1, 2].includes(auth.user?.access_level)),
            canPersistBrowser: !visitor && (localDeveloper || auth.authenticated === true || auth.anonymous === true)}
    }).catch(() => {}).then(() => { refresh(); return policy })
    window.EDSettingsPolicy = Object.freeze({ready, current: () => ({...policy})})
    let signedOut = false
    document.addEventListener("ed:account-signout-start", () => {
        signedOut = true
        policy = {canWriteServer: false, canPersistBrowser: false}
        refresh()
    })

    const build = (tag, className, text) => {
        const node = document.createElement(tag)
        if (className) node.className = className
        if (text) node.textContent = text
        return node
    }
    const categories = [
        ["backend", "Backend Configuration", "fa-gears"],
        ["device", "Device Configuration", "fa-microchip"],
        ["plugin", "Plugin Configuration", "fa-puzzle-piece"],
        ["general", "General Settings", "fa-sliders"],
    ]
    const layout = build("section", "experimental-settings")
    layout.hidden = true
    layout.setAttribute("aria-label", "Settings drawers")
    const drawers = new Map()
    for (const [id, label, icon] of categories) {
        const drawer = build("details", "experimental-settings-drawer")
        drawer.id = "experimental-settings-" + id
        const handle = build("summary", "experimental-settings-handle")
        const mark = build("i", "fa " + icon)
        mark.setAttribute("aria-hidden", "true")
        handle.append(mark, document.createTextNode(label))
        const contents = build("div", "experimental-settings-contents")
        const rows = build("div", "parameters-table")
        contents.append(rows)
        drawer.append(handle, contents)
        layout.append(drawer)
        drawers.set(id, {drawer, contents, rows})
        drawer.addEventListener("toggle", refresh)
    }
    settings.querySelector("h1")?.after(layout)

    const backendRows = new Set(["backend_platform", "backend_commandline_args", "reload_backend", "nvidia_tensorrt"])
    const generalRows = new Set(["theme", "save_to_disk", "diskPath", "metadata_output_format", "block_nsfw",
        "sound_toggle", "process_order_toggle", "prompt_autoshorthand", "extract_lora_from_prompt",
        "ui_open_browser_on_start", "auto_save_settings", "confirm_dangerous_actions", "directories", "models_dir",
        "listen_to_network", "listen_port"])
    const reservedRows = new Set(["backend_platform", "backend_commandline_args", "reload_backend", "nvidia_tensorrt",
        "ui_open_browser_on_start", "directories", "models_dir", "listen_to_network", "listen_port",
        "confirm_dangerous_actions", "clear_vram", "online_model_browser"])
    const save = document.getElementById("save-system-settings-btn")
    const preference = document.querySelector(".experimental-sidebar-preference")
    const account = document.getElementById("account-status")?.closest("section")
    const systemInfo = document.getElementById("system-info")?.parentElement
    const hosts = document.getElementById("system-info-server-hosts")?.closest("tr")
    const network = document.getElementById("share-easy-diffusion")
    const extras = document.getElementById("install-extras-container")
    const moves = new Map()
    // Keep the original nodes (listeners, values, selectors, persistence), and return each to its precise home.
    function move(node, destination) {
        if (!node || !destination || moves.has(node)) return
        const home = document.createComment("legacy settings position")
        node.before(home)
        destination.append(node)
        moves.set(node, home)
    }
    function restore() {
        for (const [node, home] of moves) {
            home.replaceWith(node)
        }
        moves.clear()
    }
    const notices = new Map()
    for (const [id, message] of [
        ["backend", "Server-wide backend changes require developer or administrator access outside kiosk mode."],
        ["device", "Device assignments require developer or administrator access outside kiosk mode."],
        ["plugin", "Plugin settings are not available in demo or kiosk mode."],
        ["general", "Preferences are read-only in demo or kiosk mode. You can still change the layout for this page."],
    ]) {
        const note = build("p", "experimental-settings-note", message)
        drawers.get(id).contents.prepend(note)
        notices.set(id, note)
    }

    const resources = build("div", "experimental-device-resources")
    const resourceTitle = build("h3", "", "Native device memory")
    const resourceList = build("ul")
    const resourceStatus = build("p", "", "Memory data has not been loaded.")
    resourceStatus.setAttribute("role", "status")
    const refreshDevices = build("button", "secondaryButton", "Refresh device memory")
    refreshDevices.type = "button"
    refreshDevices.addEventListener("click", async () => {
        if (!policy.canWriteServer || !window.NativeDeviceRouting?.refresh) return
        refreshDevices.disabled = true
        try { await window.NativeDeviceRouting.refresh() }
        finally { refreshDevices.disabled = false }
    })
    resources.append(resourceTitle, resourceStatus, resourceList, refreshDevices)
    drawers.get("device").contents.append(resources)
    const mib = bytes => (bytes / (1024 * 1024)).toLocaleString(undefined, {maximumFractionDigits: 0}) + " MiB"
    document.addEventListener("nativeBackendDevices", event => {
        const devices = event.detail?.devices
        resourceList.replaceChildren()
        if (!Array.isArray(devices) || !devices.length) {
            resourceStatus.textContent = "The current native backend did not report device memory."
            return
        }
        resourceStatus.textContent = "Reported by the native backend. Shared memory is not dedicated VRAM."
        for (const device of devices) {
            const total = device.memory_total, free = device.memory_free
            const valid = Number.isSafeInteger(total) && total > 0 && Number.isSafeInteger(free) && free >= 0 && free <= total
            const memory = valid ? mib(total - free) + " used / " + mib(total) : "Memory usage unavailable"
            resourceList.append(build("li", "", String(device.description || device.selector || "Device") + ": " + memory))
        }
    })

    let bridge, pending = false, previouslyEnabled = false
    function restrict(node, allowed) {
        if (!node) return
        node.classList.toggle("settings-policy-hidden", !allowed)
    }
    function refresh() {
        const enabled = shell.classList.contains("experimental-sidebar-enabled")
        if (previouslyEnabled && !enabled) {
            bridge?.setActive(false)
            restore()
        }
        previouslyEnabled = enabled
        layout.hidden = !enabled
        const active = enabled && tab.classList.contains("active")
        const writable = policy.canWriteServer
        const normalBrowser = policy.canPersistBrowser
        restrict(save, writable && (!enabled || [...drawers].some(([id, item]) =>
            (id === "general" || id === "backend") && item.drawer.open)))
        restrict(hosts, writable)
        restrict(extras, writable)
        restrict(network, writable)
        restrict(document.getElementById("enable-optional-ui-plugins")?.closest("section"), normalBrowser)
        const deviceProfile = document.getElementById("device-profile-category")?.closest(".device-manager-panel")
        const advanced = document.getElementById("advanced-device-configuration")?.closest(".device-manager-advanced-setting")
        restrict(deviceProfile, writable)
        restrict(advanced, writable)
        restrict(document.getElementById("tab-device-manager"), writable)
        const rows = [...settings.querySelectorAll("[data-setting-id]")]
        for (const row of rows) {
            if (reservedRows.has(row.dataset.settingId)) restrict(row, writable)
            else if (generalRows.has(row.dataset.settingId)) restrict(row, normalBrowser)
        }
        if (!enabled) return

        const general = drawers.get("general")
        const backend = drawers.get("backend")
        const device = drawers.get("device")
        const plugin = drawers.get("plugin")
        const pluginEnabled = active && plugin.drawer.open && normalBrowser
        if (!bridge && window.ExperimentalPluginSettings) {
            const mount = build("div", "experimental-plugin-settings-host")
            plugin.contents.append(mount)
            bridge = window.ExperimentalPluginSettings.mount(mount)
            bridge.node = mount
        }
        if (bridge) {
            bridge.node.hidden = !normalBrowser
            bridge.setActive(pluginEnabled)
        }
        restrict(document.getElementById("enable-optional-ui-plugins")?.closest("section"), false)
        move(account, general.contents)
        move(preference, general.contents)
        move(network, general.contents)
        move(extras, backend.contents)
        move(advanced, device.contents)
        move(deviceProfile, device.contents)
        move(systemInfo, device.contents)
        resources.hidden = !writable || !window.NativeDeviceRouting
        for (const row of [...table.children]) {
            const id = row.dataset.settingId
            if (backendRows.has(id)) move(row, backend.rows)
            if (generalRows.has(id)) move(row, general.rows)
        }
        for (const id of ["backend", "device"]) notices.get(id).hidden = writable
        for (const id of ["plugin", "general"]) notices.get(id).hidden = normalBrowser
    }
    const queue = () => {
        if (pending) return
        pending = true
        queueMicrotask(() => { pending = false; refresh() })
    }
    // Legacy plugins mount asynchronously. Watch only the insertion points, not the relocated controls.
    const observer = new MutationObserver(queue)
    observer.observe(table, {childList: true})
    observer.observe(settings, {childList: true})
    observer.observe(document.getElementById("tab-content-wrapper"), {childList: true})
    observer.observe(tab, {attributes: true, attributeFilter: ["class"]})
    observer.observe(shell, {attributes: true, attributeFilter: ["class"]})
    document.addEventListener("nativeBackendDevices", queue)
    document.addEventListener("ed:retract-drawers", () => {
        if (!shell.classList.contains("experimental-sidebar-enabled")) return
        for (const {drawer} of drawers.values()) drawer.open = false
        bridge?.setActive(false)
    })
    window.EDExperimentalSettings = Object.freeze({
        drawers: () => categories.map(([id, label]) => ({label, selected: drawers.get(id).drawer.open, open() {
            const {drawer} = drawers.get(id)
            drawer.open = true
            return drawer
        }})),
    })
    refresh()
})()
