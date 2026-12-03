window.AnonymousGallery = (() => {
    let enabled = false, dbPromise, urls = []
    function db() {
        if (!dbPromise) dbPromise = new Promise((resolve, reject) => {
            const r = indexedDB.open("easy-diffusion-anonymous-gallery", 1)
            r.onupgradeneeded = () => r.result.createObjectStore("images", {keyPath:"id", autoIncrement:true})
            r.onsuccess = () => resolve(r.result)
            r.onerror = () => reject(r.error)
        })
        return dbPromise
    }
    async function transaction(mode, action) {
        const d = await db()
        return new Promise((resolve, reject) => {
            const t = d.transaction("images", mode)
            const r = action(t.objectStore("images"))
            t.oncomplete = () => resolve(r.result)
            t.onabort = t.onerror = () => reject(t.error || r.error)
        })
    }
    function report(e) {
        console.warn("Local gallery:", e)
        if (typeof showToast === "function") showToast("Local gallery storage failed. Download your image to keep it.")
    }
    async function capture(src, prompt, seed) {
        if (!enabled) return
        try {
            const url = new URL(src, location.href)
            if (url.protocol !== "data:" && url.origin !== location.origin) return
            const response = await fetch(url, {credentials:"same-origin"})
            if (!response.ok) throw Error("Image unavailable")
            const blob = await response.blob()
            if (!blob.type.startsWith("image/")) throw Error("Invalid image")
            await transaction("readwrite", store => store.add({blob, prompt, seed, created:Date.now()}))
        } catch (e) { report(e) }
    }
    async function refresh() {
        const grid = document.getElementById("local-gallery-grid")
        if (!grid) return
        try {
            const items = await transaction("readonly", store => store.getAll())
            urls.forEach(URL.revokeObjectURL); urls = []; grid.replaceChildren()
            for (const item of items.reverse()) {
                const url = URL.createObjectURL(item.blob); urls.push(url)
                const card = document.createElement("div"); card.className = "panel-box"
                const img = document.createElement("img"); img.src = url; img.loading = "lazy"; img.style.width = "100%"
                const caption = document.createElement("small"); caption.textContent = item.prompt || "Generated image"
                const download = document.createElement("a"); download.href = url; download.download = "image-" + item.id + "." + (item.blob.type.split("/")[1] || "png"); download.textContent = "Download"
                const remove = document.createElement("button"); remove.textContent = "Delete"; remove.className = "secondaryButton"
                remove.onclick = async () => { try { await transaction("readwrite", s => s.delete(item.id)); await refresh() } catch(e) { report(e) } }
                card.append(img, caption, document.createElement("br"), download, remove); grid.append(card)
            }
            if (!items.length) grid.textContent = "No local images yet."
        } catch(e) { report(e) }
    }
    async function init() {
        try {
            const r = await fetch("/auth/status", {cache:"no-store"})
            if (!r.ok) return
            const s = await r.json()
            enabled = s.anonymous && !s.authenticated && !s.demo
            if (!enabled) return
            createTab({id:"local-gallery", label:"Gallery", icon:"fa-images", content:'<div class="tab-content-inner"><h2>Local Gallery</h2><p>Images are stored only in this browser. Download important images before clearing browser data.</p><button id="local-gallery-refresh">Refresh</button><div id="local-gallery-grid" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px"></div></div>'})
            document.getElementById("local-gallery-refresh")?.addEventListener("click", refresh)
            document.addEventListener("tabClick", e => { if(e.detail?.name === "local-gallery") refresh() })
            await refresh()
        } catch(e) { report(e) }
    }
    return {init,capture}
})()
