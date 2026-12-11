;(() => {
    "use strict"
    const get = id => document.getElementById(id)
    const preview = get("latest-generation-preview")
    const image = get("latest-generation-image")
    const empty = get("latest-generation-empty")
    const dialog = get("latest-generation-focus")
    const focused = get("latest-generation-focused-image")
    const restore = get("latest-generation-restore")
    const openImages = get("latest-generation-open-images")
    const media = get("latest-focus-media")
    const canvas = get("latest-focus-layer")
    const toolbar = get("latest-focus-toolbar")
    const editTools = get("latest-focus-edit-tools")
    const modeLabel = get("latest-focus-mode")
    const hint = get("latest-focus-hint")
    if (!preview || !image || !empty || !dialog || !focused || !restore || !openImages || !media || !canvas || !toolbar) return

    const modes = ["View", "Draw", "Inpaint", "Advanced Inpaint"]
    const history = []
    let galleryImages = []
    const maxHistory = 24
    let revision = 0
    let selected
    let mode = 0
    let editing = false
    let tool = "pan"
    let panX = 0
    let panY = 0
    let gesture
    let priorTap
    let tapTimer = null
    let wheel = 0
    let lastWheel = 0
    const drawing = canvas.getContext("2d")

    function sourceFor(result) {
        if (!result || result.is_video || result.is_video_frame || result.is_animated_gif) return ""
        const data = typeof result.data === "string" ? result.data : ""
        if (/^data:image\/(?:png|jpe?g|webp|avif|bmp);base64,/i.test(data)) return data
        if (typeof result.path !== "string") return ""
        try {
            const url = new URL(result.path, location.href)
            if (url.origin === location.origin && /^\/image\/tmp\/\d+\/\d+$/.test(url.pathname)) return url.href
        } catch (_) { /* Ignore malformed output references. */ }
        return ""
    }

    function renderBackground() {
        if (dialog.open) return
        const latest = history[0]?.source
        empty.hidden = !!latest
        preview.hidden = !latest
        if (latest && image.getAttribute("src") !== latest) image.src = latest
    }

    document.addEventListener("on_render_task_success", event => {
        const result = event.detail?.stepUpdate
        if (result?.status !== "succeeded" || result.video || !Array.isArray(result.output)) return
        const candidates = result.output.map(sourceFor).filter(Boolean)
        if (!candidates.length) return
        const sequence = ++revision
        galleryImages = [
            ...candidates.map((source, index) => ({id: sequence + ":" + index, source})),
            ...galleryImages,
        ].slice(0, 120)
        document.dispatchEvent(new Event("ed:session-images-changed"))
        function tryImage(index) {
            if (index >= candidates.length) return
            const probe = new Image()
            probe.onload = () => {
                history.push({source: candidates[index], sequence, width: probe.naturalWidth, height: probe.naturalHeight, layers: new Map()})
                history.sort((a, b) => b.sequence - a.sequence)
                if (history.length > maxHistory) history.splice(history[maxHistory] === selected ? maxHistory + 1 : maxHistory, 1)
                renderBackground()
                if (dialog.open) renderControls()
            }
            probe.onerror = () => tryImage(index + 1)
            probe.src = candidates[index]
        }
        tryImage(0)
    })

    function cancelTap() {
        if (tapTimer !== null) clearTimeout(tapTimer)
        tapTimer = null
        priorTap = undefined
    }

    function renderControls() {
        const index = history.indexOf(selected)
        dialog.dataset.focusMode = modes[mode]
        dialog.dataset.focusEditing = String(editing)
        modeLabel.textContent = modes[mode]
        get("latest-focus-previous").disabled = mode === 0
        get("latest-focus-next").disabled = mode === modes.length - 1
        get("latest-focus-older").disabled = mode !== 0 || index < 0 || index >= history.length - 1
        get("latest-focus-newer").disabled = mode !== 0 || index <= 0
        get("latest-focus-edit").textContent = editing ? "Done" : "Edit"
        editTools.hidden = !editing
        canvas.hidden = !editing
        get("latest-focus-color-label").hidden = mode === 2
        focused.classList.toggle("latest-focus-dimmed", editing && tool !== "pan")
        media.dataset.tool = editing ? tool : ""
        toolbar.querySelectorAll("[data-focus-tool]").forEach(button => {
            button.setAttribute("aria-pressed", String(button.dataset.focusTool === tool))
        })
        hint.textContent = editing
            ? "Double-tap the center to leave editing. Swipe the toolbar to change modes."
            : mode === 0
                ? "Scroll down for older results, up for newer. Swipe left for Draw."
                : "Double-tap the center to edit. Swipe left or right for another mode."
    }

    function resetPan() {
        panX = panY = 0
        media.style.transform = ""
    }

    function setPan(x, y) {
        const limitX = innerWidth * .45
        const limitY = innerHeight * .45
        panX = Math.max(-limitX, Math.min(limitX, x))
        panY = Math.max(-limitY, Math.min(limitY, y))
        media.style.transform = "translate(" + panX + "px, " + panY + "px)"
    }

    function saveLayer() {
        if (!editing || !selected || !canvas.dataset.modified) return
        let layer = selected.layers.get(mode)
        if (!layer) {
            layer = document.createElement("canvas")
            layer.width = canvas.width
            layer.height = canvas.height
            selected.layers.set(mode, layer)
        }
        const pixels = layer.getContext("2d")
        pixels.clearRect(0, 0, layer.width, layer.height)
        pixels.drawImage(canvas, 0, 0)
        delete canvas.dataset.modified
    }

    function switchMode(delta) {
        const next = Math.max(0, Math.min(modes.length - 1, mode + delta))
        if (next === mode) return
        cancelTap()
        saveLayer()
        editing = false
        mode = next
        resetPan()
        renderControls()
    }

    function moveHistory(delta) {
        if (mode !== 0 || editing || !selected) return
        const index = history.indexOf(selected)
        const next = history[index + delta]
        if (!next || index < 0) return
        cancelTap()
        selected = next
        focused.src = next.source
        renderControls()
    }

    function toggleEditor() {
        if (!selected) return
        cancelTap()
        if (editing) {
            saveLayer()
            editing = false
        } else {
            if (mode === 0) mode = 1
            editing = true
            tool = "pan"
            canvas.width = selected.width
            canvas.height = selected.height
            delete canvas.dataset.modified
            const layer = selected.layers.get(mode)
            if (layer) drawing.drawImage(layer, 0, 0)
        }
        resetPan()
        renderControls()
    }

    // Convert an input point through the displayed, aspect-fit image into layer pixels.
    function point(event) {
        const bounds = canvas.getBoundingClientRect()
        const ratio = Math.min(bounds.width / canvas.width, bounds.height / canvas.height)
        if (!ratio) return null
        const px = (event.clientX - bounds.left - (bounds.width - canvas.width * ratio) / 2) / ratio
        const py = (event.clientY - bounds.top - (bounds.height - canvas.height * ratio) / 2) / ratio
        return {x: px, y: py, ratio, inside: px >= 0 && py >= 0 && px <= canvas.width && py <= canvas.height}
    }

    function mark(from, to) {
        if (!from || !to) return
        drawing.save()
        drawing.globalCompositeOperation = tool === "erase" ? "destination-out" : "source-over"
        drawing.strokeStyle = mode === 2 ? "#ffffff" : get("latest-focus-color").value
        drawing.fillStyle = drawing.strokeStyle
        drawing.lineWidth = Number(get("latest-focus-size").value) / to.ratio
        drawing.lineJoin = drawing.lineCap = "round"
        drawing.beginPath()
        if (from.x === to.x && from.y === to.y) {
            drawing.arc(to.x, to.y, drawing.lineWidth / 2, 0, Math.PI * 2)
            drawing.fill()
        } else {
            drawing.moveTo(from.x, from.y)
            drawing.lineTo(to.x, to.y)
            drawing.stroke()
        }
        drawing.restore()
        canvas.dataset.modified = "true"
    }

    function central(event) {
        const rect = media.getBoundingClientRect()
        const midpointX = rect.left + rect.width / 2
        const midpointY = rect.top + rect.height / 2
        return Math.abs(event.clientX - midpointX) <= rect.width * .3 &&
            Math.abs(event.clientY - midpointY) <= rect.height * .3
    }

    function tapAtCenter(event, dot) {
        const now = performance.now()
        if (priorTap && now - priorTap.time <= 330 &&
                Math.hypot(event.clientX - priorTap.x, event.clientY - priorTap.y) <= 36) {
            cancelTap()
            toggleEditor()
        } else {
            if (priorTap?.dot) mark(priorTap.dot, priorTap.dot)
            cancelTap()
            priorTap = {x: event.clientX, y: event.clientY, time: now, dot}
            tapTimer = setTimeout(() => {
                if (priorTap?.dot && editing && tool !== "pan") mark(priorTap.dot, priorTap.dot)
                cancelTap()
            }, 335)
        }
    }

    function bindSurface(surface, controlsOnly) {
        surface.addEventListener("pointerdown", event => {
            if (!event.isPrimary || event.button !== 0) return
            if (controlsOnly && event.target.closest("input, label")) return
            gesture = {surface, id: event.pointerId, x: event.clientX, y: event.clientY, panX, panY, moved: false,
                start: editing && !controlsOnly ? point(event) : null}
            if (!controlsOnly) {
                try { surface.setPointerCapture(event.pointerId) } catch (_) { /* Synthetic browser tests. */ }
            }
        })
        surface.addEventListener("pointermove", event => {
            if (gesture?.surface !== surface || event.pointerId !== gesture.id) return
            const x = event.clientX - gesture.x
            const y = event.clientY - gesture.y
            if (!gesture.moved && Math.hypot(x, y) > 6) { gesture.moved = true; cancelTap() }
            if (!gesture.moved || !editing || controlsOnly) return
            if (tool === "pan") setPan(gesture.panX + x, gesture.panY + y)
            else if (gesture.start?.inside) {
                const next = point(event)
                mark(gesture.last || gesture.start, next)
                gesture.last = next
            }
        })
        surface.addEventListener("pointerup", event => {
            if (gesture?.surface !== surface || event.pointerId !== gesture.id) return
            const state = gesture
            gesture = undefined
            const x = event.clientX - state.x
            const y = event.clientY - state.y
            if (!editing || controlsOnly) {
                if (Math.abs(x) >= 48 && Math.abs(x) > Math.abs(y) * 1.35) {
                    cancelTap()
                    if (controlsOnly) suppressToolClickUntil = performance.now() + 300
                    switchMode(x < 0 ? 1 : -1)
                    return
                }
                if (!controlsOnly && Math.abs(y) >= 48 && Math.abs(y) > Math.abs(x) * 1.35) {
                    moveHistory(y < 0 ? 1 : -1) // Swiping upward scrolls the history downward.
                    return
                }
            }
            if (controlsOnly || state.moved || Math.hypot(x, y) > 8) return
            const dot = editing && tool !== "pan" && state.start?.inside ? state.start : null
            if (central(event)) tapAtCenter(event, dot)
            else if (dot) mark(dot, dot)
        })
        surface.addEventListener("pointercancel", () => { gesture = undefined; cancelTap() })
    }

    let suppressToolClickUntil = 0
    bindSurface(media, false)
    bindSurface(toolbar, true)
    toolbar.addEventListener("click", event => {
        if (performance.now() < suppressToolClickUntil) { event.preventDefault(); event.stopImmediatePropagation() }
    }, true)

    dialog.addEventListener("wheel", event => {
        if (mode !== 0 || editing || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return
        event.preventDefault()
        const now = performance.now()
        if (now - lastWheel < 150) return
        wheel += event.deltaY * (event.deltaMode === 1 ? 16 : 1)
        if (Math.abs(wheel) < 24) return
        moveHistory(wheel > 0 ? 1 : -1)
        wheel = 0
        lastWheel = now
    }, {passive: false})

    get("latest-focus-previous").addEventListener("click", () => switchMode(-1))
    get("latest-focus-next").addEventListener("click", () => switchMode(1))
    get("latest-focus-older").addEventListener("click", () => moveHistory(1))
    get("latest-focus-newer").addEventListener("click", () => moveHistory(-1))
    get("latest-focus-edit").addEventListener("click", toggleEditor)
    toolbar.querySelectorAll("[data-focus-tool]").forEach(button => {
        button.addEventListener("click", () => { cancelTap(); tool = button.dataset.focusTool; renderControls() })
    })
    get("latest-focus-download").addEventListener("click", () => {
        if (!editing) return
        const link = document.createElement("a")
        link.href = canvas.toDataURL()
        link.download = mode === 1 ? "drawing-layer.png" : mode === 2 ? "inpaint-mask.png" : "advanced-inpaint-layer.png"
        link.click()
    })

    function bindDoubleActivate(control, action) {
        let previous
        let down
        let lastTouch = -Infinity
        control.addEventListener("pointerdown", event => {
            if (event.pointerType !== "touch" || !event.isPrimary) return
            down = {id: event.pointerId, x: event.clientX, y: event.clientY, time: performance.now()}
        })
        control.addEventListener("pointercancel", () => { down = previous = undefined })
        control.addEventListener("pointerup", event => {
            if (event.pointerType !== "touch" || !event.isPrimary || down?.id !== event.pointerId) return
            const tap = {x: event.clientX, y: event.clientY, time: performance.now()}
            if (tap.time - down.time > 330 || Math.hypot(tap.x - down.x, tap.y - down.y) > 18) {
                down = previous = undefined
                return
            }
            down = undefined
            lastTouch = tap.time
            if (previous && tap.time - previous.time <= 330 && Math.hypot(tap.x - previous.x, tap.y - previous.y) <= 32) {
                previous = undefined
                event.preventDefault()
                action()
            } else previous = tap
        })
        control.addEventListener("dblclick", event => {
            event.preventDefault()
            if (performance.now() - lastTouch > 500) action()
        })
        control.addEventListener("click", event => {
            if (event.detail === 0 && performance.now() - lastTouch > 500) action()
        })
    }

    bindDoubleActivate(preview, () => {
        if (!history.length || dialog.open) return
        selected = history[0]
        mode = 0
        editing = false
        cancelTap()
        resetPan()
        focused.src = selected.source
        dialog.showModal()
        renderControls()
        restore.focus({preventScroll: true})
    })
    bindDoubleActivate(restore, () => { if (dialog.open) dialog.close() })
    dialog.addEventListener("keydown", event => {
        if (event.target.closest("input, textarea, select")) return
        if (event.key === "ArrowDown" && mode === 0) { event.preventDefault(); moveHistory(1) }
        if (event.key === "ArrowUp" && mode === 0) { event.preventDefault(); moveHistory(-1) }
        if (event.key === "ArrowRight") { event.preventDefault(); switchMode(1) }
        if (event.key === "ArrowLeft") { event.preventDefault(); switchMode(-1) }
        if (event.key === "Escape" && editing) { event.preventDefault(); toggleEditor() }
    })
    dialog.addEventListener("close", () => {
        cancelTap()
        saveLayer()
        selected = undefined
        editing = false
        gesture = undefined
        focused.removeAttribute("src")
        renderBackground()
        if (!preview.hidden && preview.getClientRects().length) preview.focus({preventScroll: true})
    })
    window.EDSessionImages = Object.freeze({
        list: () => galleryImages.map(item => ({...item})),
    })

    openImages.addEventListener("click", () => get("tab-main")?.click())
    document.addEventListener("tabClick", event => {
        if (dialog.open && event.detail?.name !== "latest-generation") dialog.close()
    })
})()
