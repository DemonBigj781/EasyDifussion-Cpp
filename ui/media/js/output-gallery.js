;(() => {
    "use strict"
    const get = id => document.getElementById(id)
    const shell = get("container")
    const tab = get("tab-output-gallery")
    const heading = get("output-gallery-heading")
    const grid = get("output-gallery-grid")
    const imageView = get("output-gallery-image-view")
    const missing = get("output-gallery-unavailable")
    const empty = get("output-gallery-empty")
    const count = get("output-gallery-count")
    const zoom = get("output-gallery-zoom")
    const popup = get("output-gallery-lightbox")
    const image = get("output-gallery-lightbox-image")
    const position = get("output-gallery-position")
    const prev = get("output-gallery-prev")
    const next = get("output-gallery-next")
    const closer = get("output-gallery-close")
    if (!shell || !tab || !heading || !grid || !popup) return

    const chapters = [
        {id: "image", label: "Image"}, {id: "video", label: "Video"},
        {id: "audio", label: "Audio"}, {id: "animation", label: "Animation (GIF)"},
        {id: "text", label: "Text"},
    ]
    let selected = "image"
    let allowed = false
    let snapshot = []
    let index = 0
    let restoredFocus
    const nodes = new Map()

    function updateVisibility() {
        const visible = allowed && shell.classList.contains("experimental-sidebar-enabled")
        if (!visible && tab.classList.contains("active")) get("tab-main")?.click()
        if (!visible && popup.open) popup.close()
        tab.hidden = !visible
    }

    function renderImageGrid() {
        if (!allowed || selected !== "image" || !tab.classList.contains("active")) return
        const items = window.EDSessionImages?.list() || []
        const ids = new Set(items.map(item => item.id))
        for (const [id, card] of nodes) {
            if (ids.has(id)) continue
            card.remove()
            nodes.delete(id)
        }
        let previous
        items.forEach((item, i) => {
            let card = nodes.get(item.id)
            if (!card) {
                card = document.createElement("button")
                card.type = "button"
                const thumb = document.createElement("img")
                thumb.alt = ""
                thumb.loading = "lazy"
                thumb.src = item.source
                card.append(thumb)
                nodes.set(item.id, card)
            }
            const expected = previous?.nextElementSibling || (previous ? null : grid.firstElementChild)
            if (expected !== card) grid.insertBefore(card, expected)
            previous = card
            card.setAttribute("aria-label", "Preview image " + (i + 1))
            card.onclick = () => {
                snapshot = items
                index = i
                restoredFocus = card
                renderPreview()
                popup.showModal()
                closer.focus()
            }
        })
        count.textContent = items.length + (items.length === 1 ? " image" : " images") + " this session"
        empty.hidden = items.length > 0
    }

    function renderPreview() {
        const current = snapshot[index]
        if (!current) return
        image.src = current.source
        position.textContent = (index + 1) + " / " + snapshot.length
        prev.disabled = index === 0
        next.disabled = index >= snapshot.length - 1
    }

    function move(delta) {
        index = Math.max(0, Math.min(snapshot.length - 1, index + delta))
        renderPreview()
    }

    function open(id) {
        const chapter = chapters.find(item => item.id === id)
        if (!allowed || tab.hidden || !chapter) return
        selected = id
        heading.textContent = chapter.label
        imageView.hidden = id !== "image"
        missing.hidden = id === "image"
        renderImageGrid()
    }

    tab.addEventListener("click", () => open(selected))
    zoom.addEventListener("input", () => grid.style.setProperty("--output-thumb-width", Math.round(1.8 * Number(zoom.value)) + "px"))
    document.addEventListener("ed:session-images-changed", renderImageGrid)
    prev.addEventListener("click", () => move(-1))
    next.addEventListener("click", () => move(1))
    closer.addEventListener("click", () => popup.close())
    popup.addEventListener("keydown", event => {
        if (event.key === "ArrowLeft") { event.preventDefault(); move(-1) }
        if (event.key === "ArrowRight") { event.preventDefault(); move(1) }
    })
    popup.addEventListener("close", () => {
        image.removeAttribute("src")
        snapshot = []
        if (restoredFocus?.isConnected) restoredFocus.focus({preventScroll: true})
    })

    // No legacy directory scan, history routes, or persisted image data.
    async function checkAccess() {
        try {
            const [auth, kiosk] = await Promise.all([
                fetch("/auth/status", {cache: "no-store"}),
                fetch("/kiosk", {cache: "no-store"}),
            ])
            if (!auth.ok || !kiosk.ok) return
            const [account, policy] = await Promise.all([auth.json(), kiosk.json()])
            allowed = account.authenticated === true && !account.anonymous && !account.demo && policy.enabled === false
            updateVisibility()
        } catch (_) { /* Fail closed. */ }
    }

    window.EDOutputGallery = Object.freeze({
        chapters: () => allowed && !tab.hidden ? chapters.map(item => ({...item, selected: item.id === selected})) : [],
        open,
    })
    new MutationObserver(updateVisibility).observe(shell, {attributes: true, attributeFilter: ["class"]})
    window.edGalleryReady = checkAccess()
})()
