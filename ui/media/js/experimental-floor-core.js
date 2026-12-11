;(() => {
    "use strict"
    const image = new Set(["image/png", "image/jpeg", "image/webp", "image/avif", "image/bmp", "image/gif", "image/apng"])
    const video = new Set(["video/mp4", "video/webm", "video/ogg"])
    function descriptor(item, origin) {
        if (!item) return null
        const data = typeof item.data === "string" && item.data
        if (data) {
            const match = /^data:([a-z]+\/[a-z0-9.+-]+);base64,/i.exec(data)
            const mime = match?.[1].toLowerCase()
            if (!mime || !image.has(mime) && !video.has(mime)) return null
            const kind = video.has(mime) ? "video" : item.is_animated_gif || ["image/gif", "image/apng"].includes(mime) ? "animation" : item.is_video_frame ? "frame" : "image"
            return {data, mime, kind, memoryOnly: !!item.encrypted_local}
        }
        if (item.encrypted_local || typeof item.path !== "string") return null
        try {
            const url = new URL(item.path, origin)
            if (url.origin !== origin || !/^\/image\/tmp\/\d+\/\d+$/.test(url.pathname)) return null
            return {url: url.href, kind: item.is_animated_gif ? "animation" : item.is_video_frame ? "frame" : item.is_video ? "video" : "image"}
        } catch (_) { return null }
    }
    function normalize(result, origin) {
        const groups = [], frames = []
        if (result?.status !== "succeeded" || !Array.isArray(result.output)) return groups
        for (const [index, item] of result.output.entries()) {
            const asset = descriptor(item, origin)
            if (!asset) continue
            if (asset.kind === "frame") frames.push({asset, index: Number.isFinite(item.frame_index) ? item.frame_index : index})
            else groups.push({kind: asset.kind, assets: [asset], fps: 0})
        }
        if (frames.length) {
            const fps = Number(result.video?.fps || result.output.find(x => x?.fps)?.fps || 8)
            groups.push({kind: "frames", assets: frames.sort((a,b) => a.index-b.index).map(x => x.asset), fps: Number.isFinite(fps) ? Math.max(1, Math.min(60, fps)) : 8})
        }
        return groups
    }
    async function fetchBlob(asset) {
        const response = await fetch(asset.url || asset.data, {credentials: "same-origin", cache: "no-store", redirect: "error"})
        if (!response.ok) throw new Error("Result is unavailable.")
        const blob = await response.blob()
        if (!image.has(blob.type) && !video.has(blob.type)) throw new Error("Result is not a supported image or video.")
        return blob
    }
    // This disk cache belongs to a single loaded workspace. A fresh tab/account never reads old keys.
    function makeCache() {
        let disabled = false, dbPromise, keyPromise
        const memory = new Map()
        const crypto = globalThis.crypto
        const subtle = crypto?.subtle
        const aad = key => new TextEncoder().encode(key)
        function secret() {
            if (!subtle) return Promise.resolve(null)
            if (!keyPromise) keyPromise = subtle.generateKey({name: "AES-GCM", length: 256}, false, ["encrypt", "decrypt"]).catch(() => null)
            return keyPromise
        }
        function open() {
            if (disabled) return Promise.resolve(null)
            if (!dbPromise) dbPromise = new Promise(resolve => {
                if (!globalThis.indexedDB) { disabled = true; resolve(null); return }
                const request = indexedDB.open("ed-experimental-floor-v1", 1)
                request.onupgradeneeded = () => request.result.createObjectStore("blobs")
                request.onsuccess = () => resolve(request.result)
                request.onerror = request.onblocked = () => { disabled = true; resolve(null) }
            })
            return dbPromise
        }
        async function transact(mode, fn) {
            const db = await open()
            if (!db) return undefined
            return new Promise((resolve, reject) => {
                const tx = db.transaction("blobs", mode)
                const request = fn(tx.objectStore("blobs"))
                tx.oncomplete = () => resolve(request.result)
                tx.onabort = tx.onerror = () => reject(tx.error || Error("Floor cache transaction failed"))
            })
        }
        return {
            async put(key, blob) {
                try {
                    const master = await secret()
                    if (master && await open()) {
                        const iv = crypto.getRandomValues(new Uint8Array(12))
                        const bytes = await subtle.encrypt({name: "AES-GCM", iv, additionalData: aad(key)}, master, await blob.arrayBuffer())
                        const result = await transact("readwrite", s => s.put({version: 1, iv, bytes, type: blob.type}, key))
                        if (result !== undefined) return
                    }
                } catch (_) { /* A crypto or cache failure is memory-only; never persist plaintext. */ }
                memory.set(key, blob)
            },
            async get(key) {
                if (memory.has(key)) return memory.get(key)
                try {
                    const master = await secret()
                    if (!master) return undefined
                    const record = await transact("readonly", store => store.get(key))
                    if (record?.version !== 1 || !record.iv || !record.bytes) return undefined
                    const clear = await subtle.decrypt({name: "AES-GCM", iv: record.iv, additionalData: aad(key)}, master, record.bytes)
                    return new Blob([clear], {type: record.type})
                } catch (_) { return undefined }
            },
            async removeScope(prefix) {
                for (const key of memory.keys()) if (key.startsWith(prefix)) memory.delete(key)
                await transact("readwrite", store => store.delete(IDBKeyRange.bound(prefix, prefix + "\uffff"))).catch(() => {})
            },
        }
    }
    function alphaOnly(pixels, luminance) {
        for (let i = 0; i < pixels.length; i += 4) {
            if (luminance) pixels[i+3] = Math.round(pixels[i+3] * (pixels[i] * .2126 + pixels[i+1] * .7152 + pixels[i+2] * .0722) / 255)
            pixels[i] = pixels[i+1] = pixels[i+2] = 255
        }
        return pixels
    }
    const api = {makeCache, descriptor, normalize, fetchBlob, alphaOnly}
    if (typeof module === "object" && module.exports) module.exports = api
    else globalThis.EDFloorCore = Object.freeze(api)
})()
