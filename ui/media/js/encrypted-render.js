/* The browser owns the key; the result URL carries no login or key. */
window.EncryptedRender = (() => {
    const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
    let session
    function enabled() {
        return session ||= fetch("/auth/status", {cache: "no-store", credentials: "same-origin"})
            .then(r => {
                if (r.status === 404) return false // local developer mode bypasses the account routes
                if (!r.ok) throw new Error("Could not check the render session. Reload and try again.")
                return r.json().then(s => s.authenticated && s.user?.id
                    ? {account: s.user.id, admin: s.user.access_level === 2} : s.anonymous && !s.demo ? {account: null} : false)
            }).catch(e => { session = undefined; throw e })
    }
    function encode(bytes) {
        return btoa(String.fromCharCode(...bytes)).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "")
    }
    function decode(value) {
        const encoded = value.replaceAll("-", "+").replaceAll("_", "/")
        return Uint8Array.from(atob(encoded + "=".repeat((4 - encoded.length % 4) % 4)), s => s.charCodeAt(0))
    }
    const text = new TextEncoder()
    async function open(keyText, sealed, aad) {
        const material = decode(keyText)
        if (material.length !== 32 || sealed.byteLength < 28) throw new Error("Invalid encrypted record.")
        const imported = await crypto.subtle.importKey("raw", material, "AES-GCM", false, ["decrypt"])
        return crypto.subtle.decrypt({
            name: "AES-GCM", iv: sealed.slice(0, 12), additionalData: text.encode(aad),
        }, imported, sealed.slice(12))
    }
    async function wrap(master, requestKey) {
        const iv = crypto.getRandomValues(new Uint8Array(12))
        const imported = await crypto.subtle.importKey("raw", decode(master), "AES-GCM", false, ["encrypt"])
        const sealed = new Uint8Array(await crypto.subtle.encrypt({
            name: "AES-GCM", iv, additionalData: text.encode("EasyDiffusion wrapped render key v1"),
        }, imported, decode(requestKey)))
        const out = new Uint8Array(iv.length + sealed.length)
        out.set(iv)
        out.set(sealed, iv.length)
        return encode(out)
    }
    async function unwrap(master, wrapped) {
        return encode(new Uint8Array(await open(master, decode(wrapped), "EasyDiffusion wrapped render key v1")))
    }
    async function importAdminKey(pem) {
        const match = /^-----BEGIN PRIVATE KEY-----\s+([\sA-Za-z0-9+/=]+)\s+-----END PRIVATE KEY-----$/.exec(pem.trim())
        if (!match) throw new Error("Choose a PKCS#8 private key PEM.")
        return crypto.subtle.importKey("pkcs8", decode(match[1].replace(/\s/g, "")),
            {name: "RSA-OAEP", hash: "SHA-256"}, false, ["decrypt"])
    }
    async function unwrapForAdmin(privateKey, wrapped) {
        const bytes = await crypto.subtle.decrypt({
            name: "RSA-OAEP", label: text.encode("EasyDiffusion admin render key v1"),
        }, privateKey, decode(wrapped))
        if (bytes.byteLength !== 32) throw new Error("Not a render key.")
        return encode(new Uint8Array(bytes))
    }
    async function metadata(generation, requestKey, encoded) {
        path(generation)
        const clear = await open(requestKey, decode(encoded), "EasyDiffusion account metadata v1:" + generation)
        return JSON.parse(new TextDecoder().decode(clear))
    }
    function key() {
        if (!globalThis.crypto?.subtle) throw new Error("Anonymous encryption requires HTTPS or direct localhost.")
        return encode(crypto.getRandomValues(new Uint8Array(32)))
    }
    function path(generation) {
        if (!uuid.test(generation)) throw new Error("Invalid render UUID.")
        return "/image/result/" + generation + ".enc"
    }
    function delay(ms, signal) {
        signal?.throwIfAborted()
        return new Promise((resolve, reject) => {
            function abort() { clearTimeout(timer); reject(signal.reason) }
            const timer = setTimeout(() => {
                signal?.removeEventListener("abort", abort)
                resolve()
            }, ms)
            signal?.addEventListener("abort", abort, {once: true})
        })
    }
    async function submit(params, requestKey, signal, wrappedKey) {
        const r = await fetch("/render", {
            method: "POST", credentials: "same-origin", cache: "no-store", signal,
            headers: {"Content-Type": "application/json", "X-Render-Request-Key": requestKey,
                ...(wrappedKey ? {"X-Render-Wrapped-Key": wrappedKey} : {})},
            body: JSON.stringify(params),
        })
        if (r.status !== 202) {
            const error = await r.json().catch(()=>null)
            if (r.status===422 && typeof error?.detail==="string") throw new Error(error.detail)
            throw new Error("Encrypted generation could not be submitted (HTTP " + r.status + ").")
        }
        const result = await r.json()
        if (result.result !== path(result.generation)) throw new Error("Unexpected encrypted result URL.")
        return result.generation
    }
    async function poll(generation, signal, pending = () => {}) {
        const url = path(generation)
        const deadline = Date.now() + 30 * 60 * 1000
        do {
            const r = await fetch(url, {cache: "no-store", credentials: "omit", signal})
            if (r.status === 425) {
                await pending()
                const seconds = Math.min(10, Math.max(1, Number(r.headers.get("Retry-After")) || 2))
                await delay(seconds * 1000, signal)
                continue
            }
            if (r.status === 404) throw new Error("The encrypted image expired or is no longer available.")
            if (r.status === 409) throw new Error("Generation stopped before producing an image. Check the selected model and its components, or check the server log.")
            if (r.status !== 200 || r.headers.get("Content-Type") !== "application/octet-stream")
                throw new Error("Encrypted image retrieval failed (HTTP " + r.status + ").")
            return r.arrayBuffer()
        } while (Date.now() < deadline)
        throw new Error("Timed out waiting for the encrypted image.")
    }
    async function decrypt(generation, requestKey, sealed) {
        path(generation)
        const png = await open(requestKey, sealed, "EasyDiffusion anonymous PNG v1:" + generation)
        return new Blob([png], {type: "image/png"})
    }
    function asDataURL(blob) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader()
            reader.onload = () => resolve(reader.result)
            reader.onerror = () => reject(reader.error)
            reader.readAsDataURL(blob)
        })
    }
    async function cancel(generation) {
        const r = await fetch(path(generation) + "/cancel", {method: "POST", credentials: "same-origin", cache: "no-store"})
        if (!r.ok && r.status !== 404 && r.status !== 409) throw new Error("Could not cancel the encrypted render.")
    }
    async function received(generation) {
        const r = await fetch(path(generation) + "/received", {method: "POST", credentials: "same-origin", cache: "no-store"})
        if (!r.ok && r.status !== 404) throw new Error("Could not clear the temporary render copy.")
    }
    return {enabled, key, submit, poll, decrypt, asDataURL, cancel, received, wrap, unwrap, metadata, importAdminKey, unwrapForAdmin}
})()
