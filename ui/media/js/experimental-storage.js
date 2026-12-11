;(() => {
    "use strict"
    const kinds = new Set(["text", "controlnet"])
    const path = "/experimental-inventory/"
    const common = {cache: "no-store", credentials: "same-origin", redirect: "error"}
    let current = null
    let known = false
    let epoch = 0
    let pending
    let logoutPending = false

    function scope(next) {
        if (known && current === next) return
        current = next
        known = true
        epoch++
        document.dispatchEvent(new CustomEvent("ed:experimental-owner-changed", {detail: {owner: current}}))
    }

    function invalidate() {
        epoch++
        pending = undefined
        scope(null)
    }

    async function owner() {
        if (logoutPending) return null
        if (pending) return pending
        const start = epoch
        const call = (async () => {
            try {
                const [auth, kiosk] = await Promise.all([
                    fetch("/auth/status", common), fetch("/kiosk", common),
                ])
                const account = auth.ok ? await auth.json() : null
                const policy = kiosk.ok ? await kiosk.json() : null
                if (start === epoch) {
                    scope(account?.authenticated === true && !account.anonymous && !account.demo &&
                        Number.isSafeInteger(account.user?.id) && account.user.id > 0 && policy?.enabled === false
                        ? String(account.user.id) : null)
                }
            } catch (_) { if (start === epoch) scope(null) }
            return current
        })()
        pending = call
        try { return await call }
        finally { if (pending === call) pending = undefined }
    }

    function address(kind, id) {
        if (!kinds.has(kind) || (id !== undefined && !/^[a-zA-Z0-9_-]{1,100}$/.test(id))) {
            throw new TypeError("Invalid input inventory record")
        }
        return path + kind + (id === undefined ? "" : "/" + encodeURIComponent(id))
    }

    async function request(kind, id, method, payload, priorOwner, mode) {
        const who = await owner()
        if (!who || (priorOwner && who !== priorOwner)) throw Error("Sign in to the matching account to access this inventory.")
        const version = epoch
        const uri = address(kind, id)
        const response = await fetch(mode === "blob" ? uri + "/blob?owner=" + who : uri, {
            ...common, method,
            headers: {"X-ED-Inventory-Owner": who, ...(payload ? {"Content-Type": "application/json"} : {})},
            body: payload ? JSON.stringify(payload) : undefined,
        })
        if (epoch !== version || current !== who || logoutPending) throw Error("The signed-in account changed.")
        if (response.status === 401 || response.status === 403) {
            invalidate()
            throw Error("This inventory is unavailable for the current session.")
        }
        if (!response.ok) {
            const detail = await response.json().catch(() => ({}))
            throw Error(typeof detail.detail === "string" ? detail.detail : "The input inventory request failed.")
        }
        const data = await (mode === "blob" ? response.blob() : response.status === 204 ? undefined : response.json())
        if (epoch !== version || current !== who || logoutPending) throw Error("The signed-in account changed.")
        return {data, owner: who}
    }

    function imageInfo(record, who) {
        return {...record, blobUrl: address("controlnet", record.id) + "/blob?owner=" + who}
    }

    function encode(blob) {
        return new Promise((resolve, reject) => {
            if (!(blob instanceof Blob) || blob.size > 16 * 1024 * 1024 || !blob.size) {
                reject(Error("Choose a ControlNet image no larger than 16 MiB."))
                return
            }
            const reader = new FileReader()
            reader.onload = () => resolve(String(reader.result).split(",")[1])
            reader.onerror = () => reject(Error("Could not read the ControlNet image."))
            reader.readAsDataURL(blob)
        })
    }

    async function list(kind) {
        const result = await request(kind, undefined, "GET")
        return kind === "controlnet" ? result.data.map(record => imageInfo(record, result.owner)) : result.data
    }

    async function put(kind, value) {
        const who = await owner()
        if (!who) throw Error("Sign in to save to the input inventory.")
        const {blob, blobUrl, ...record} = value
        const payload = {record, ...(kind === "controlnet" ? {blob: await encode(blob)} : {})}
        const result = await request(kind, record.id, "PUT", payload, who)
        return kind === "controlnet" ? imageInfo(result.data, result.owner) : result.data
    }

    const remove = (kind, id) => request(kind, id, "DELETE").then(() => undefined)
    const getBlob = (kind, id) => request(kind, id, "GET", undefined, undefined, "blob").then(result => result.data)
    window.EDExperimentalStorage = Object.freeze({owner, list, put, remove, getBlob})

    let channel
    try {
        if (typeof BroadcastChannel === "function") channel = new BroadcastChannel("ed-experimental-owner-v1")
    } catch (_) { /* Visibility and request checks still apply. */ }
    if (channel) channel.onmessage = event => { if (event.data === "session-changed") invalidate() }
    const enabled = () => document.getElementById("container")?.classList.contains("experimental-sidebar-enabled")
    function verifyIfEnabled() { if (enabled() && !document.hidden && !logoutPending) void owner() }
    const shell = document.getElementById("container")
    if (shell) new MutationObserver(verifyIfEnabled).observe(shell, {attributes: true, attributeFilter: ["class"]})
    document.addEventListener("visibilitychange", verifyIfEnabled)
    window.addEventListener("focus", verifyIfEnabled)
    window.addEventListener("pageshow", verifyIfEnabled)
    window.addEventListener("pagehide", invalidate)
    document.addEventListener("ed:account-signout-start", () => { logoutPending = true; invalidate() })
    document.addEventListener("ed:account-signout-complete", () => { channel?.postMessage("session-changed") })
    document.addEventListener("ed:account-signout-failed", () => { logoutPending = false; verifyIfEnabled() })
    verifyIfEnabled()
})()
