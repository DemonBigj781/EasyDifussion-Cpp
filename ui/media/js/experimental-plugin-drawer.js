;(() => {
    "use strict"
    const mount = document.getElementById("experimental-plugin-drawer")
    const preferences = window.LocalPluginPreferences
    if (!mount || !preferences || typeof renderOptionalUIPluginSettings !== "function") return
    const privileged = new Set(["online-model-browser", "clear-vram"])
    const required = typeof REQUIRED_UI_PLUGINS === "undefined" ? [] : REQUIRED_UI_PLUGINS
    const listed = new Set(required.concat(preferences.catalog.map(plugin => plugin.path).filter(Boolean)))
    const basename = path => {
        const part = path.split("/").at(-1)
        try { return decodeURIComponent(part) } catch (_) { return part }
    }
    const bundled = new Set([...listed].filter(path => path.startsWith("/plugins/core/")).map(basename))
    let canManagePrivileged = false
    let pending = null
    let generation = 0
    let catalogueLoaded = false

    function element(tag, content, attrs = {}) {
        const item = document.createElement(tag)
        if (content) item.textContent = content
        for (const [name, value] of Object.entries(attrs)) item.setAttribute(name, value)
        return item
    }

    const master = element("input", "", {type: "checkbox", role: "switch"})
    const masterLabel = element("label")
    masterLabel.append(master, " Enable optional plugins")
    const explanation = element("p", "This uses the same optional plugin settings as the legacy interface. Disabling a loaded plugin takes effect after reload. Enabled plugins are not automatically converted.")
    const alert = element("p", "", {role: "status", "aria-live": "polite"})
    const filter = element("input", "", {type: "search", "aria-label": "Filter installed plugins", placeholder: "Search installed plugins", autocomplete: "off"})
    const canChangePreferences = () => window.EDSettingsPolicy?.current().canPersistBrowser ?? true
    const roster = renderOptionalUIPluginSettings({
        forTab: true,
        canChange: plugin => canChangePreferences() && preferences.isMasterEnabled() && (!privileged.has(plugin.id) || canManagePrivileged),
    })
    for (const row of roster.querySelectorAll(".optional-ui-plugin-row")) {
        row.append(element("small", "Awaiting experimental conversion", {class: "experimental-plugin-conversion"}))
    }
    const unmanaged = element("section", "", {"aria-label": "Installed scripts without activation controls"})
    unmanaged.hidden = true
    const unmanagedHeading = element("h3", "Other installed plugin scripts")
    const unmanagedList = element("ul")
    unmanaged.append(unmanagedHeading, unmanagedList)
    mount.append(explanation, masterLabel, alert, filter, roster, unmanaged)

    function filterRows() {
        const value = filter.value.trim().toLowerCase()
        for (const row of mount.querySelectorAll("[data-plugin-search]")) {
            row.hidden = !!value && !row.dataset.pluginSearch.includes(value)
        }
    }

    function sync() {
        master.disabled = !canChangePreferences()
        master.checked = canChangePreferences() && preferences.isMasterEnabled()
        preferences.refreshControls()
    }

    function clearSession() {
        generation++
        pending = null
        canManagePrivileged = false
        sync()
    }

    async function refreshSession() {
        if (pending) return pending
        const expectedGeneration = generation
        let attempt
        attempt = (async () => {
            let status = null
            try {
                const response = await fetch("/auth/status", {cache: "no-store", credentials: "same-origin"})
                if (response.ok) status = await response.json()
            } catch (_) { /* Privileged controls fail closed. */ }
            if (expectedGeneration !== generation) return
            canManagePrivileged = !!status?.authenticated && !status.anonymous && !status.demo &&
                [1, 2].includes(status.user?.access_level)
            sync()
        })()
        pending = attempt
        try { await attempt } finally { if (pending === attempt) pending = null }
    }

    function showDiscovered(paths) {
        const discovered = new Set(Array.isArray(paths) ? paths.filter(path => typeof path === "string" &&
            /^\/plugins\/(?:core|user)\/[^?#\\]+\.plugin\.js$/i.test(path)) : [])
        const items = [
            ...required.map(path => [path, "Built-in application component; always enabled"]),
            ...[...discovered].filter(path => !listed.has(path) && !(path.startsWith("/plugins/core/") && path.split("/").length === 4 && bundled.has(basename(path))))
                .sort().map(path => [path, "No activation control in the existing registry · Awaiting experimental conversion"]),
        ]
        const nodes = items.map(([path, note]) => {
            const row = element("li")
            const file = basename(path)
            row.dataset.pluginSearch = path.toLowerCase()
            row.append(element("span", file), element("small", note))
            return row
        })
        unmanagedList.replaceChildren(...nodes)
        unmanaged.hidden = !nodes.length
        filterRows()
    }

    async function refreshDiscovery() {
        if (catalogueLoaded) return
        const expectedGeneration = generation
        try {
            const response = await fetch("/get/ui_plugins?include_nested=true", {cache: "no-store", credentials: "same-origin"})
            if (!response.ok) throw new Error("Plugin discovery unavailable")
            const paths = await response.json()
            if (!Array.isArray(paths)) throw new Error("Plugin discovery returned an invalid listing")
            if (expectedGeneration !== generation) return
            catalogueLoaded = true
            showDiscovered(paths)
        } catch (_) {
            if (expectedGeneration === generation) alert.textContent = "Additional installed scripts could not be listed. The existing optional registry is still available."
        }
    }

    filter.addEventListener("input", filterRows)
    master.addEventListener("change", () => {
        alert.textContent = ""
        try { preferences.setMasterEnabled(master.checked) }
        catch (_) { sync(); alert.textContent = "Could not save the optional plugin preference." }
    })
    window.addEventListener("local-plugin-preferences-changed", sync)
    document.addEventListener("ed:experimental-owner-changed", () => {
        clearSession()
        catalogueLoaded = false
        showDiscovered([])
        if (mount.closest(".tab-content")?.classList.contains("active")) {
            void refreshSession()
            void refreshDiscovery()
        }
    })
    document.addEventListener("ed:account-signout-start", clearSession)
    document.addEventListener("tabClick", event => {
        if (event.detail?.content && event.detail.content.contains(mount)) {
            void refreshSession()
            void refreshDiscovery()
        }
    })
    showDiscovered([])
    sync()
    window.EDSettingsPolicy?.ready.then(sync)
})()
