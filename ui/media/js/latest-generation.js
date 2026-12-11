;(() => {
    "use strict"
    const get = id => document.getElementById(id)
    const core = window.EDFloorCore
    const shell = get("container"), stage = get("latest-generation-stage"), empty = get("latest-generation-empty")
    const dialog = get("latest-generation-focus"), media = get("latest-focus-media")
    const canvas = get("latest-focus-layer"), toolbar = get("latest-focus-toolbar")
    const restore = get("latest-generation-restore"), tools = get("latest-focus-edit-tools")
    const previous = get("latest-generation-preview")
    if (!core || !shell || !stage || !empty || !dialog || !media || !canvas || !toolbar || !restore || !tools || !previous) return

    const enabled = () => shell.classList.contains("experimental-sidebar-enabled")
    const make = (name, attrs = {}) => {
        const node = document.createElement(name)
        for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value)
        return node
    }
    const button = (label, attrs = {}) => {
        const el = make("button", {type: "button", ...attrs})
        el.textContent = label
        return el
    }
    let cache = core.makeCache()
    const tasks = new WeakMap()
    const namespace = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("")
    let scope = namespace + ":0:", epoch = 0, owner, seq = 0
    let history = [], selectedIndex = 0, queued = Promise.resolve()
    const items = new Map(), layerWrites = new Map(), cards = new Map(), anonymousBlobs = new Map()

    const floor = make("div", {id: "latest-generation-history", tabindex: "0", role: "region", "aria-label": "Generation floor"})
    floor.hidden = true
    const guide = make("p")
    guide.textContent = "Generated images, animations, and videos will appear here. Scroll or swipe up to see earlier results."
    empty.prepend(guide)
    const oldCopy = empty.querySelector("p:nth-of-type(2)")
    if (oldCopy) oldCopy.hidden = true
    previous.replaceWith(floor)
    const before = make("div", {"aria-hidden": "true"}), after = make("div", {"aria-hidden": "true"})
    floor.append(before, after)
    const pageHeight = () => Math.max(1, floor.clientHeight)

    function fileKey(asset, layer) { return asset.scope + asset.id + ":" + layer }
    async function write(asset, name, blob) {
        const bin = asset.scope
        if (bin !== scope) return
        if (!asset.disk) {
            anonymousBlobs.set(fileKey(asset, name), blob)
            return
        }
        const workspaceCache = cache
        await workspaceCache.put(fileKey(asset, name), blob)
        if (bin !== scope) await workspaceCache.removeScope(bin)
    }
    async function read(asset, name) {
        if (asset.scope !== scope) return null
        const blob = asset.disk ? await cache.get(fileKey(asset, name)) : anonymousBlobs.get(fileKey(asset, name))
        return asset.scope === scope ? blob || null : null
    }
    async function source(asset, index = 0) {
        const part = asset.parts[index]
        if (!part || asset.scope !== scope) return null
        const name = "original:" + index
        const saved = await read(asset, name)
        if (saved) return saved
        if (!part.url) return null
        const expected = owner
        if (await getOwner() !== expected || asset.scope !== scope) return null
        const blob = await core.fetchBlob(part)
        if (asset.scope !== scope) return null
        await write(asset, name, blob)
        return asset.scope === scope ? blob : null
    }
    function createAsset(id, kind, parts, fps = 0) {
        return {id, kind, parts, fps, scope, layers: new Set(), disk: typeof owner === "string" && !!owner}
    }
    async function capture(groups, captureOwner, token) {
        for (const group of groups) {
            if (token !== epoch || captureOwner !== owner) return
            const asset = createAsset("floor-" + namespace + "-" + (++seq), group.kind,
                group.assets.map(item => item.url ? {url: item.url} : {}), group.fps)
            if (group.assets.some(item => item.memoryOnly)) asset.disk = false
            try {
                for (const [index, part] of group.assets.entries()) {
                    if (token !== epoch) return
                    if (!part.url) await write(asset, "original:" + index, await core.fetchBlob(part))
                }
            } catch (_) { continue }
            if (token !== epoch || captureOwner !== owner) return
            const currentId = history[selectedIndex]?.id
            items.set(asset.id, asset)
            history.unshift(asset)
            selectedIndex = selectedIndex > 0 ? Math.max(0, history.findIndex(x => x.id === currentId)) : 0
            syncFloor(true)
            document.dispatchEvent(new Event("ed:session-images-changed"))
        }
    }
    async function getOwner() {
        try { return await window.EDExperimentalStorage?.owner() ?? null } catch (_) { return null }
    }
    function observeStart(event) {
        const task = event.detail?.task
        if (!task || typeof task !== "object" || !enabled()) return
        const token = epoch
        tasks.set(task, {token, owner: getOwner()})
    }
    function observeSuccess(event) {
        if (!enabled()) return
        const record = tasks.get(event.detail?.task)
        if (event.detail?.task && !record) return // Do not attach results started under a different scope.
        const groups = core.normalize(event.detail?.stepUpdate, location.origin)
        if (!groups.length) return
        const token = record?.token ?? epoch
        queued = queued.catch(() => {}).then(async () => {
            const previousOwner = await (record?.owner ?? getOwner())
            if (token !== epoch) return
            if (owner === undefined) owner = await getOwner()
            if (token === epoch && previousOwner === owner) await capture(groups, previousOwner, token)
        })
    }
    document.addEventListener("before_task_start", observeStart)
    document.addEventListener("on_render_task_success", observeSuccess)
    document.addEventListener("ed:experimental-task-start", observeStart)
    document.addEventListener("ed:experimental-task-success", observeSuccess)

    function setCardActive(card, asset, active) {
        if (card.active === active) return
        card.active = active
        const stamp = ++card.stamp
        card.unbind?.()
        card.unbind = null
        const priorVideo = card.player.querySelector("video")
        if (priorVideo) { priorVideo.pause(); priorVideo.removeAttribute("src"); priorVideo.load() }
        clearTimeout(card.timer)
        if (card.url) URL.revokeObjectURL(card.url)
        card.url = null
        card.player.replaceChildren()
        if (!active) return
        const label = make("p", {class: "experimental-floor-loading", role: "status"})
        label.textContent = "Loading result…"
        card.player.append(label)
        const node = asset.kind === "video" ? make("video", {controls: "", playsinline: "", preload: "metadata", "aria-label": "Generated video"}) :
            make("img", {alt: asset.kind === "image" ? "Generated image" : "Generated animation or video", draggable: "false"})
        if (asset.kind === "image") {
            card.player.setAttribute("aria-label", "Open generated image for editing")
            card.player.tabIndex = 0
            card.player.setAttribute("role", "button")
            card.unbind = bindDouble(card.player, () => { if (card.active && node.complete && node.naturalWidth) openEditor(asset.id).catch(() => {}) })
        }
        let playing = true, frame = 0
        async function show(index) {
            if (stamp !== card.stamp || !playing || asset.scope !== scope) return
            try {
                const blob = await source(asset, index)
                if (stamp !== card.stamp || !playing) return
                if (!blob) throw new Error("Result expired.")
                const url = URL.createObjectURL(blob)
                if (card.url) URL.revokeObjectURL(card.url)
                card.url = url
                node.src = url
                if (node.parentNode !== card.player) { label.remove(); card.player.prepend(node) }
                if (asset.kind === "frames") {
                    card.timer = setTimeout(() => {
                        frame = (index + 1) % asset.parts.length
                        show(frame)
                    }, 1000 / asset.fps)
                }
            } catch (_) {
                if (stamp !== card.stamp) return
                label.textContent = "This result is unavailable."
                if (!label.parentNode) card.player.append(label)
            }
        }
        if (asset.kind === "frames") {
            const play = button("Pause video", {class: "experimental-floor-play"})
            play.onclick = () => {
                playing = !playing
                play.textContent = playing ? "Pause video" : "Play video"
                if (playing) show(frame)
                else clearTimeout(card.timer)
            }
            card.player.append(play)
        }
        show(0)
    }
    function addCard(asset) {
        const element = make("article", {class: "experimental-floor-card"})
        const player = make("div", {class: "experimental-floor-player"})
        element.append(player)
        const card = {element, player, active: null, stamp: 0, timer: null, url: null}
        cards.set(asset.id, card)
        return card
    }
    function syncFloor(adjust = false) {
        empty.hidden = !!history.length
        floor.hidden = !history.length
        if (!history.length) return
        const height = pageHeight()
        const min = Math.max(0, selectedIndex - 2), max = Math.min(history.length - 1, selectedIndex + 2)
        const keep = new Set(history.slice(min, max + 1).map(asset => asset.id))
        for (const [id, card] of cards) {
            if (keep.has(id)) continue
            setCardActive(card, items.get(id), false)
            card.element.remove()
            cards.delete(id)
        }
        before.style.height = min * height + "px"
        after.style.height = (history.length - max - 1) * height + "px"
        let predecessor = before
        for (let i = min; i <= max; i++) {
            const asset = history[i], card = cards.get(asset.id) || addCard(asset)
            if (predecessor.nextElementSibling !== card.element) predecessor.after(card.element)
            card.element.style.height = height + "px"
            card.element.setAttribute("aria-label", "Generation " + (i + 1) + " of " + history.length)
            setCardActive(card, asset, i === selectedIndex && !dialog.open && enabled() && !get("tab-content-latest-generation")?.inert)
            predecessor = card.element
        }
        if (adjust) floor.scrollTop = selectedIndex * height
    }
    let scrollFrame = 0
    floor.addEventListener("scroll", () => {
        if (scrollFrame) return
        scrollFrame = requestAnimationFrame(() => {
            scrollFrame = 0
            if (!history.length || floor.hidden) return
            const index = Math.max(0, Math.min(history.length - 1, Math.round(floor.scrollTop / pageHeight())))
            if (index !== selectedIndex) { selectedIndex = index; syncFloor() }
        })
    }, {passive: true})
    floor.addEventListener("keydown", event => {
        if (event.target !== floor) return
        const delta = {ArrowDown: 1, PageDown: 1, ArrowUp: -1, PageUp: -1}[event.key]
        if (delta == null && !["Home", "End"].includes(event.key)) return
        event.preventDefault()
        selectedIndex = event.key === "Home" ? 0 : event.key === "End" ? history.length - 1 :
            Math.max(0, Math.min(history.length - 1, selectedIndex + delta))
        syncFloor(true)
    })
    if (typeof ResizeObserver === "function") new ResizeObserver(() => syncFloor(true)).observe(floor)
    const visibility = new MutationObserver(() => syncFloor())
    visibility.observe(shell, {attributes: true, attributeFilter: ["class"]})
    const panel = get("tab-content-latest-generation")
    if (panel) visibility.observe(panel, {attributes: true, attributeFilter: ["inert"]})
    get("latest-generation-open-images")?.addEventListener("click", () => get("tab-image-preparation")?.click())

    function bindDouble(control, action) {
        let down, first, suppress = -Infinity
        const abort = new AbortController(), opts = {signal:abort.signal}
        control.addEventListener("pointerdown", event => {
            if (event.pointerType === "touch" && event.isPrimary) down = {id: event.pointerId, x: event.clientX, y: event.clientY, time: performance.now()}
        }, opts)
        control.addEventListener("pointercancel", () => { down = first = null }, opts)
        control.addEventListener("pointerup", event => {
            if (event.pointerType !== "touch" || !event.isPrimary || down?.id !== event.pointerId) return
            const now = performance.now(), {clientX: x, clientY: y} = event
            const valid = now-down.time < 330 && Math.hypot(x-down.x, y-down.y) < 18
            down = null
            if (!valid) { first = null; return }
            if (first && now-first.time < 330 && Math.hypot(x-first.x, y-first.y)<34) {
                first = null
                suppress = now
                event.preventDefault()
                action()
            } else first = {x,y,time:now}
        }, opts)
        control.addEventListener("dblclick", event => {
            if (performance.now() - suppress < 500) return
            event.preventDefault(); action()
        }, opts)
        control.addEventListener("keydown", event => {
            if (event.target === control && ["Enter", " "].includes(event.key)) {
                event.preventDefault(); action()
            }
        }, opts)
        return () => abort.abort()
    }

    const modeNames = ["View", "Draw", "Inpaint", "Advanced Inpaint"]
    const layerName = {Draw: "draw", Inpaint: "mask", "Advanced Inpaint": "advanced"}
    const base = make("canvas", {id: "experimental-floor-reference", "aria-hidden": "true"})
    media.prepend(base)
    get("latest-generation-focused-image")?.remove()
    const controls = toolbar.querySelector(".latest-focus-tools")
    controls.replaceChildren(...modeNames.map(value => button(value, {"data-p2-edit-mode":value, "aria-pressed":"false"})))
    get("latest-focus-hint")?.remove()
    restore.setAttribute("aria-label", "Back or retract editing")
    restore.title = "Double-tap to go back"
    media.tabIndex = 0
    media.setAttribute("aria-label", "Image editing surface")
    const color = get("latest-focus-color"), size = get("latest-focus-size")
    let editor, mode = "Edit", token = 0, tool = "brush", stroke
    const ctx = canvas.getContext("2d")
    const bitmap = blob => createImageBitmap(blob)
    function blank(width, height) {
        const layer = make("canvas")
        layer.width = width; layer.height = height
        return layer
    }
    function png(layer) {
        return new Promise((resolve, reject) => layer.toBlob(data => data ? resolve(data) : reject(Error("Unable to encode layer.")), "image/png"))
    }
    function writeLayer(asset, name, blobPromise) {
        const key = fileKey(asset, name)
        const promise = (layerWrites.get(key) || Promise.resolve()).catch(() => {}).then(() => blobPromise).then(async blob => {
            await write(asset, name, blob)
            if (asset.scope !== scope) return
            asset.layers.add(name)
            document.dispatchEvent(new CustomEvent("ed:experimental-edit-layers-changed", {detail:{id:asset.id, layer:name}}))
        })
        layerWrites.set(key, promise)
        promise.finally(() => { if (layerWrites.get(key) === promise) layerWrites.delete(key) }).catch(() => {})
        return promise
    }
    async function layerBitmap(asset, name) {
        await layerWrites.get(fileKey(asset, name))
        const data = await read(asset, name)
        return data ? bitmap(data) : null
    }
    function finishStroke() {
        if (!stroke || !editor) return
        const active = stroke
        stroke = null
        if (active.tool !== "pan" && active.point) {
            const layer = layerName[mode]
            if (layer) writeLayer(editor.asset, layer, png(canvas)).catch(() => {})
        }
    }
    function paintBase() {
        if (!editor) return
        const baseCtx = base.getContext("2d")
        baseCtx.clearRect(0, 0, base.width, base.height)
        baseCtx.drawImage(editor.original, 0, 0)
        if (mode === "Inpaint" || mode === "Advanced Inpaint" || mode === "View" || mode === "Edit") {
            const draw = editor.layers.get("draw")
            if (draw) baseCtx.drawImage(draw, 0, 0)
        }
    }
    function commitActive() {
        finishStroke()
        const layer = layerName[mode]
        if (!layer || !editor) return
        const copy = blank(canvas.width, canvas.height)
        copy.getContext("2d").drawImage(canvas, 0, 0)
        const prior = editor.layers.get(layer)
        prior?.close?.()
        editor.layers.set(layer, copy)
    }
    function setMode(next) {
        if (!editor) return
        commitActive()
        mode = next
        const layer = layerName[mode]
        ctx.clearRect(0,0,canvas.width,canvas.height)
        if (layer && editor.layers.has(layer)) ctx.drawImage(editor.layers.get(layer), 0, 0)
        dialog.dataset.part2View = String(mode === "View")
        dialog.dataset.part2Layer = String(!!layer)
        restore.hidden = toolbar.hidden = mode === "View"
        tools.hidden = canvas.hidden = !layer
        get("latest-focus-color-label").hidden = mode === "Inpaint"
        for (const item of controls.children) item.setAttribute("aria-pressed", String(item.dataset.p2EditMode === mode))
        tool = "brush"
        pickTool(tool)
        paintBase()
        if (mode === "View") media.focus({preventScroll:true})
        else if (mode === "Edit") restore.focus({preventScroll:true})
    }
    function pickTool(next) {
        tool = next
        media.dataset.tool = layerName[mode] ? next : ""
        for (const el of tools.querySelectorAll("[data-focus-tool]")) el.setAttribute("aria-pressed", String(el.dataset.focusTool === next))
    }
    toolbar.addEventListener("click", event => {
        const opt = event.target.closest("[data-p2-edit-mode]")
        const editingTool = event.target.closest("[data-focus-tool]")
        if (opt) setMode(opt.dataset.p2EditMode)
        else if (editingTool) { finishStroke(); pickTool(editingTool.dataset.focusTool) }
    })
    get("latest-focus-download")?.addEventListener("click", async () => {
        if (!layerName[mode] || !editor) return
        const url = URL.createObjectURL(await png(canvas))
        const download = make("a", {href:url, download:layerName[mode] + ".png"})
        download.click()
        setTimeout(() => URL.revokeObjectURL(url), 1000)
    })
    function point(event) {
        const rect = canvas.getBoundingClientRect()
        if (!rect.width || !rect.height) return null
        return {x: (event.clientX-rect.left)*canvas.width/rect.width, y: (event.clientY-rect.top)*canvas.height/rect.height}
    }
    function brush(from, to) {
        const originalTool = typeof IMAGE_EDITOR_TOOLS === "undefined" ? null : IMAGE_EDITOR_TOOLS.find(item => item.id === (tool === "erase" ? "erase" : "draw"))
        const diameter = Math.max(1, +size.value * canvas.width / Math.max(1, canvas.clientWidth))
        ctx.save()
        ctx.strokeStyle = ctx.fillStyle = mode === "Inpaint" ? "#ffffff" : color.value
        ctx.globalCompositeOperation = tool === "erase" ? "destination-out" : "source-over"
        ctx.lineWidth = diameter
        ctx.lineCap = ctx.lineJoin = "round"
        if (from.x === to.x && from.y === to.y) {
            ctx.beginPath(); ctx.arc(to.x,to.y,diameter/2,0,2*Math.PI); ctx.fill()
        } else if (originalTool) {
            originalTool.begin(null,ctx,from.x,from.y)
            originalTool.move(null,ctx,to.x,to.y)
            originalTool.end(null,ctx,to.x,to.y)
        } else {
            ctx.beginPath(); ctx.moveTo(from.x,from.y); ctx.lineTo(to.x,to.y); ctx.stroke()
        }
        ctx.restore()
    }
    canvas.addEventListener("pointerdown", event => {
        if (!editor || !layerName[mode] || !event.isPrimary || event.button !== 0) return
        event.preventDefault()
        const p = point(event)
        if (!p) return
        stroke = {id:event.pointerId, point:p, tool, panX:media.offsetLeft,panY:media.offsetTop,x:event.clientX,y:event.clientY}
        try { canvas.setPointerCapture(event.pointerId) } catch (_) { /* Synthetic events. */ }
        if (tool !== "pan") brush(p,p)
    })
    canvas.addEventListener("pointermove", event => {
        if (!stroke || stroke.id !== event.pointerId) return
        const p = point(event)
        if (!p) return
        if (tool === "pan") {
            const clamp = (delta, dimension) => Math.max(-dimension * .45, Math.min(dimension * .45, delta))
            media.style.setProperty("--floor-pan-x", clamp(event.clientX-stroke.x,innerWidth) + "px")
            media.style.setProperty("--floor-pan-y", clamp(event.clientY-stroke.y,innerHeight) + "px")
        } else brush(stroke.point,p)
        stroke.point = p
    })
    for (const name of ["pointerup","pointercancel","lostpointercapture"]) canvas.addEventListener(name, event => {
        if (stroke?.id === event.pointerId) finishStroke()
    })
    bindDouble(media, () => { if (mode === "View") setMode("Edit") })
    function back() {
        if (mode !== "Edit") {
            media.style.removeProperty("--floor-pan-x")
            media.style.removeProperty("--floor-pan-y")
            setMode("Edit")
        } else dialog.close()
    }
    bindDouble(restore, back)
    dialog.addEventListener("cancel", event => { event.preventDefault(); back() })
    dialog.addEventListener("close", () => {
        ++token
        finishStroke()
        editor?.original.close?.()
        editor?.layers.forEach(layer => layer.close?.())
        editor = undefined
        mode = "Edit"
        canvas.width = canvas.height = base.width = base.height = 1
        media.style.removeProperty("--floor-pan-x")
        media.style.removeProperty("--floor-pan-y")
        if (enabled() && !floor.hidden) floor.focus({preventScroll:true})
        syncFloor()
    })
    async function openEditor(id) {
        const asset = items.get(id)
        if (!enabled() || !asset || asset.kind !== "image" || dialog.open) return false
        const opening = ++token
        const original = await source(asset)
        if (!original) return false
        const loaded = await Promise.all([bitmap(original), ...["draw","mask","advanced"].map(name => layerBitmap(asset,name))])
        if (opening !== token || asset.scope !== scope || !enabled()) {
            loaded.forEach(layer => layer?.close?.()); return false
        }
        editor = {asset, original: loaded[0], layers: new Map()}
        for (const [i, name] of ["draw","mask","advanced"].entries()) if (loaded[i+1]) editor.layers.set(name, loaded[i+1])
        canvas.width = base.width = editor.original.width
        canvas.height = base.height = editor.original.height
        media.style.setProperty("--floor-aspect", String(base.width/base.height))
        dialog.showModal()
        setMode("Edit")
        syncFloor()
        return true
    }
    async function setMask(id, mask, original) {
        if (typeof id !== "string" || !id || !(mask instanceof Blob)) throw new Error("A source image ID and a segmentation mask are required.")
        const currentScope = scope
        let asset = items.get(id)
        if (!asset) {
            if (!(original instanceof Blob)) throw new Error("Load the source image before sending a mask.")
            asset = createAsset(id,"image",[{}])
            await write(asset,"original:0",original)
            if (currentScope !== scope) throw new Error("Account changed.")
            items.set(id,asset)
        }
        if (asset.kind !== "image") throw new Error("Masks can only be applied to an image.")
        const sourceBlob = await source(asset)
        if (!sourceBlob) throw new Error("The source image is unavailable.")
        const [input,target] = await Promise.all([bitmap(mask),bitmap(sourceBlob)])
        const layer = blank(target.width,target.height)
        target.close()
        const c = layer.getContext("2d", {willReadFrequently:true})
        c.drawImage(input,0,0,layer.width,layer.height)
        input.close()
        const pixels = c.getImageData(0,0,layer.width,layer.height)
        core.alphaOnly(pixels.data,true)
        c.putImageData(pixels,0,0)
        if (editor?.asset === asset && mode === "Inpaint") finishStroke()
        await writeLayer(asset,"mask",png(layer))
        if (asset.scope !== scope) throw new Error("Account changed.")
        if (editor?.asset === asset) {
            if (mode === "Inpaint") ctx.clearRect(0,0,canvas.width,canvas.height), ctx.drawImage(layer,0,0)
            editor.layers.get("mask")?.close?.()
            editor.layers.set("mask",layer)
        }
        return true
    }
    async function composition(id) {
        const asset = items.get(id)
        if (!asset || asset.kind !== "image") return null
        if (editor?.asset === asset) commitActive()
        const original = await source(asset)
        if (!original) return null
        const [draw, maskOverlay, advanced] = await Promise.all(["draw","mask","advanced"].map(async name => {
            await layerWrites.get(fileKey(asset,name))
            return read(asset,name)
        }))
        if (asset.scope !== scope) return null
        let image = original, mask = null
        if (draw) {
            const [background,marks] = await Promise.all([bitmap(original),bitmap(draw)])
            const rendered = blank(background.width,background.height)
            const c = rendered.getContext("2d")
            c.drawImage(background,0,0); c.drawImage(marks,0,0)
            background.close(); marks.close()
            image = await png(rendered)
        }
        if (maskOverlay) {
            const marks = await bitmap(maskOverlay)
            const layer = blank(marks.width,marks.height), c=layer.getContext("2d")
            c.fillStyle="#000"; c.fillRect(0,0,layer.width,layer.height)
            c.drawImage(marks,0,0)
            marks.close()
            mask = await png(layer)
        }
        return asset.scope === scope ? {image, mask, maskOverlay, advanced, original, draw} : null
    }

    function reset(nextOwner) {
        const old = scope, previousCache = cache
        cache = core.makeCache()
        scope = namespace + ":" + (++epoch) + ":"
        owner = nextOwner
        ++token
        if (dialog.open) dialog.close()
        for (const [id, card] of cards) { setCardActive(card,items.get(id),false); card.element.remove() }
        history=[]; selectedIndex=0; cards.clear(); items.clear(); layerWrites.clear(); anonymousBlobs.clear()
        floor.scrollTop = 0
        syncFloor()
        previousCache.removeScope(old)
        document.dispatchEvent(new Event("ed:experimental-edit-layers-changed"))
        document.dispatchEvent(new Event("ed:session-images-changed"))
    }
    getOwner().then(value => { if (owner === undefined) owner=value })
    document.addEventListener("ed:experimental-owner-changed", event => {
        const next = event.detail?.owner ?? null
        if (owner === undefined) owner = next
        else if (owner !== next || !next) reset(next)
    })
    addEventListener("pagehide", event => { if (!event.persisted) reset(null) })
    document.addEventListener("tabClick", event => { if (dialog.open && event.detail?.name !== "latest-generation") dialog.close() })
    window.EDSessionImages = Object.freeze({
        list: () => history.filter(item => item.kind === "image").map(({id,kind}) => ({id,kind})),
        getSource: id => { const asset = items.get(id); return asset?.kind === "image" ? source(asset) : Promise.resolve(null) },
        current: () => history[selectedIndex] ? {id:history[selectedIndex].id, kind:history[selectedIndex].kind} : null,
    })
    window.EDExperimentalEditor = Object.freeze({
        open: openEditor, setMask, composition,
        hasLayer(id, kind) {
            const asset = items.get(id)
            return asset?.scope === scope && asset.layers.has(kind)
        },
        listSources: () => [...items.values()].filter(asset => asset.kind === "image" && asset.scope === scope)
            .map(({id,kind}) => ({id,kind})),
    })
})()
