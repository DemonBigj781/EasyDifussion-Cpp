window.AnonymousGallery = (() => {
    let mode, dbPromise, urls = []
    const inputFields = new Set(["init_image", "init_image_mask", "mask", "ref_images", "control_image",
        "ip_adapter_image", "control_images", "controlnet_image", "inpaint_image", "init_images"])
    function db() {
        if (!dbPromise) dbPromise = new Promise((resolve, reject) => {
            const r = indexedDB.open("easy-diffusion-anonymous-gallery", 2)
            r.onupgradeneeded = () => {
                if (!r.result.objectStoreNames.contains("images"))
                    r.result.createObjectStore("images", {keyPath: "id", autoIncrement: true})
                if (!r.result.objectStoreNames.contains("keys")) r.result.createObjectStore("keys")
            }
            r.onsuccess = () => resolve(r.result)
            r.onerror = () => reject(r.error)
            r.onblocked = () => reject(Error("Close older tabs to update gallery storage."))
        })
        return dbPromise
    }
    async function transaction(access, action) {
        const d = await db()
        return new Promise((resolve, reject) => {
            const t = d.transaction("images", access)
            const r = action(t.objectStore("images"))
            t.oncomplete = () => resolve(r.result)
            t.onabort = t.onerror = () => reject(t.error || r.error)
        })
    }
    async function vaultKey(account, create = true) {
        const d = await db()
        return new Promise((resolve, reject) => {
            const tx = d.transaction("keys", create ? "readwrite" : "readonly")
            const store = tx.objectStore("keys")
            const lookup = store.get(String(account))
            let key
            lookup.onsuccess = () => {
                key = lookup.result
                if (!key && create) {
                    key = window.EncryptedRender.key()
                    store.add(key, String(account))
                }
            }
            tx.oncomplete = () => resolve(key)
            tx.onabort = tx.onerror = () => reject(tx.error || lookup.error)
        })
    }
    function report(e) {
        console.warn("Local gallery:", e)
        if (typeof showToast === "function") showToast("Gallery storage failed. Download your image to keep it.")
    }
    async function capture(src, prompt, seed) {
        if (!mode || mode.account !== null) return
        try {
            const url = new URL(src, location.href)
            if (url.protocol !== "data:" && url.origin !== location.origin) return
            const response = await fetch(url, {credentials: "same-origin"})
            if (!response.ok) throw Error("Image unavailable")
            const blob = await response.blob()
            if (!blob.type.startsWith("image/")) throw Error("Invalid image")
            await transaction("readwrite", store => store.add({blob, prompt, seed, created: Date.now()}))
        } catch (e) { report(e) }
    }
    async function captureEncrypted(generation, key, blob, params, account) {
        const metadata = Object.fromEntries(Object.entries(params).filter(([key]) => !inputFields.has(key)))
        try {
            await transaction("readwrite", store => store.add({generation, key, blob, metadata, account, created: Date.now()}))
            return true
        } catch (e) { report(e); return false }
    }
    function link(blob, filename, label) {
        const url = URL.createObjectURL(blob)
        urls.push(url)
        const a = document.createElement("a")
        a.href = url; a.download = filename; a.textContent = label
        return a
    }
    function card(grid, id, blob, metadata, remove) {
        const box = document.createElement("div")
        box.className = "panel-box"
        const imageLink = link(blob, id + "." + (blob.type.split("/")[1] || "png"), "Download image")
        const img = document.createElement("img")
        img.src = imageLink.href; img.loading = "lazy"; img.style.width = "100%"
        const caption = document.createElement("small")
        caption.textContent = metadata?.prompt || "Generated image"
        box.append(img, caption, document.createElement("br"), imageLink)
        if (metadata) box.append(document.createTextNode(" · "),
            link(new Blob([JSON.stringify(metadata, null, 2)], {type: "application/json"}), id + ".json", "Export metadata"))
        if (remove) {
            const button = document.createElement("button")
            button.textContent = "Delete local copy"; button.className = "secondaryButton"
            button.onclick = remove
            box.append(button)
        }
        grid.append(box)
    }
    async function accountRecords(account, local, grid) {
        const response = await fetch("/image/account-results", {cache: "no-store", credentials: "same-origin"})
        if (!response.ok) return
        const generations = (await response.json()).generations || []
        const master = await vaultKey(account, false)
        if (!master && generations.length) {
            grid.append(document.createTextNode("This browser does not have the key for the saved cloud images."))
            return
        }
        for (const generation of generations.filter(g => !local.has(g))) {
            const root = "/image/account-results/" + generation
            try {
                const [enc, sidecar] = await Promise.all([fetch(root + ".enc"), fetch(root + ".json")])
                if (!enc.ok || !sidecar.ok) continue
                const record = await sidecar.json()
                if (record.generation !== generation || record.version !== 1) continue
                const key = await window.EncryptedRender.unwrap(master, record.wrapped_key)
                const blob = await window.EncryptedRender.decrypt(generation, key, await enc.arrayBuffer())
                const metadata = await window.EncryptedRender.metadata(generation, key, record.metadata)
                card(grid, generation, blob, metadata)
            } catch (_) {
                grid.append(document.createTextNode("A cloud result could not be opened with this browser’s key."))
            }
        }
    }
    async function refresh() {
        const grid = document.getElementById("local-gallery-grid")
        if (!grid || !mode) return
        try {
            const items = await transaction("readonly", store => store.getAll())
            urls.forEach(URL.revokeObjectURL); urls = []; grid.replaceChildren()
            const locallyShown = new Set()
            for (const item of items.reverse()) {
                if ((item.account ?? null) !== mode.account) continue
                let blob
                try {
                    blob = item.sealed
                        ? await window.EncryptedRender.decrypt(item.generation, item.key, item.sealed)
                        : item.blob
                } catch (_) { continue }
                if (!blob) continue
                if (item.generation) locallyShown.add(item.generation)
                card(grid, item.generation || "image-" + item.id, blob,
                    item.metadata || {prompt: item.prompt, seed: item.seed}, async () => {
                        try { await transaction("readwrite", s => s.delete(item.id)); await refresh() }
                        catch(e) { report(e) }
                    })
            }
            if (mode.account) await accountRecords(mode.account, locallyShown, grid)
            if (!grid.childNodes.length) grid.textContent = "No images yet."
        } catch(e) { report(e) }
    }
    function initAdmin() {
        let privateKey
        createTab({id: "encrypted-global-gallery", label: "Global Gallery", icon: "fa-lock", content:
            '<div class="tab-content-inner"><h2>Encrypted Global Gallery</h2>'
            + '<p>Saved signed-in renders only. Unlock a specific result in this browser to view it.</p>'
            + '<label>Admin private key <input type="file" id="admin-render-key" accept=".pem"></label>'
            + '<button id="admin-render-list">Load encrypted results</button>'
            + '<p id="admin-render-status"></p><div id="admin-render-items"></div></div>'})
        const status = document.getElementById("admin-render-status")
        const list = document.getElementById("admin-render-items")
        const input = document.getElementById("admin-render-key")
        input?.addEventListener("change", async () => {
            privateKey = undefined
            try {
                const file = input.files[0]
                if (!file || file.size > 16384) throw Error("Choose the admin private key PEM.")
                privateKey = await window.EncryptedRender.importAdminKey(await file.text())
                status.textContent = "Key loaded in this tab only. Select a result to unlock it."
            } catch (error) {
                status.textContent = error.message
            } finally {
                input.value = ""
                list.replaceChildren()
            }
        })
        document.getElementById("admin-render-list")?.addEventListener("click", async () => {
            list.replaceChildren()
            try {
                const response = await fetch("/image/admin-results", {cache: "no-store", credentials: "same-origin"})
                if (!response.ok) throw Error("Could not open the encrypted global gallery.")
                const results = (await response.json()).results
                if (!results.length) list.textContent = "No saved signed-in results."
                for (const {owner, generation} of results) {
                    const row = document.createElement("div")
                    const button = document.createElement("button")
                    button.textContent = "Unlock " + generation + " (account " + owner + ")"
                    const details = document.createElement("div")
                    row.append(button, details)
                    list.append(row)
                    button.onclick = async () => {
                        details.replaceChildren()
                        if (!privateKey) {
                            details.textContent = "Load the admin private key first."
                            return
                        }
                        button.disabled = true
                        try {
                            const root = "/image/admin-results/" + encodeURIComponent(owner) + "/" + encodeURIComponent(generation)
                            const [image, json] = await Promise.all([fetch(root + ".enc"), fetch(root + ".json")])
                            if (!image.ok || !json.ok) throw Error("Could not read the encrypted result.")
                            const sidecar = await json.json()
                            if (sidecar.generation !== generation || !sidecar.admin_wrapped_key)
                                throw Error("This result was saved without an admin-wrapped key.")
                            const key = await window.EncryptedRender.unwrapForAdmin(privateKey, sidecar.admin_wrapped_key)
                            const blob = await window.EncryptedRender.decrypt(generation, key, await image.arrayBuffer())
                            const metadata = await window.EncryptedRender.metadata(generation, key, sidecar.metadata)
                            card(details, generation, blob, metadata)
                        } catch (error) {
                            details.textContent = error.message || "Unable to unlock with this key."
                        } finally {
                            button.disabled = false
                        }
                    }
                }
            } catch (error) { status.textContent = error.message }
        })
    }
    async function init() {
        try {
            mode = await window.EncryptedRender.enabled()
            if (!mode) return
            const description = mode.account
                ? "Server copies are encrypted. This browser holds the key. Export important images and metadata before clearing browser data."
                : "Anonymous images, metadata, and keys are saved only in this browser. Export important images and metadata before clearing browser data."
            createTab({id: "local-gallery", label: "Gallery", icon: "fa-images", content:
                '<div class="tab-content-inner"><h2>Gallery</h2><p>' + description
                + '</p><button id="local-gallery-refresh">Refresh</button><div id="local-gallery-grid" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px"></div></div>'})
            document.getElementById("local-gallery-refresh")?.addEventListener("click", refresh)
            document.addEventListener("tabClick", e => { if (e.detail?.name === "local-gallery") refresh() })
            await refresh()
            if (mode.admin) initAdmin()
        } catch(e) { report(e) }
    }
    return {init, capture, captureEncrypted, vaultKey}
})()
