;(() => {
    "use strict"
    const picker = document.getElementById("experimental-workflow-mode")
    const menu = document.getElementById("experimental-workflow-menu")
    const indicator = document.getElementById("text-processing-workflow")
    const sidebar = document.getElementById("experimental-left-sidebar")
    const pane = document.getElementById("experimental-nav-side-pane")
    const key = "easyDiffusionWorkflowMode:v1"
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)")
    let closeTimer = null
    if (!picker || !menu || !indicator || !sidebar || !pane) return

    const outputs = [
        {id: "image", label: "Image", workflows: []},
        {id: "video", label: "Video", workflows: []},
        {id: "animation", label: "Animation", workflows: []},
        {id: "text", label: "Text", workflows: []},
    ]
    const byId = new Map(outputs.map(item => [item.id, item]))
    const advancedModes = {
        image: {id: "image-editing", label: "Image Editing"},
        video: {id: "video-to-video", label: "Video to Video", placeholder: true},
        animation: {id: "animation-to-animation", label: "Animation to Animation", placeholder: true},
        text: {id: "text-inferencing", label: "Text Inferencing"},
    }
    // Placeholder selection is presentation only. Neither it nor unlocks reach
    // the workflow context, which is consumed by Generate and the legacy UI.
    let showAdvanced = false
    let editingMode = null
    let placeholderMode = null
    const unlocked = new Set()
    let observedOwner
    let mode = "image"
    let choices = {}
    try {
        const saved = sessionStorage.getItem(key)
        if (byId.has(saved)) mode = saved
        else {
            const legacy = outputs.find(item => item.workflows.some(flow => flow.id === saved))
            if (legacy) { mode = legacy.id; choices[mode] = saved }
        }
        const savedChoices = JSON.parse(sessionStorage.getItem(key + ":inputs") || "{}")
        for (const item of outputs) {
            if (item.workflows.some(flow => flow.id === savedChoices?.[item.id])) choices[item.id] = savedChoices[item.id]
        }
    } catch (_) { /* The current page still works without browser storage. */ }

    function imageInputCount() {
        const source = document.getElementById("init_image_preview")?.getAttribute("src") || ""
        const initial = /^data:image\/[a-z]+;base64,/i.test(source) ? 1 : 0
        const references = document.querySelectorAll("#ref_images_list > .image-input-wrapper img").length
        return initial + references
    }

    function currentWorkflow(group = byId.get(mode)) {
        if (group.detectInputs) {
            const count = imageInputCount()
            if (count === 0) return {id: "text-to-image", label: "Text to Image", inputs: ["text"]}
            if (count === 1) return {id: "image-to-image", label: "Text + Image to Image", inputs: ["text", "image"]}
            return {id: null, label: count + " images selected · compatibility depends on the model", inputs: ["text", "images"]}
        }
        return group.workflows.find(flow => flow.id === choices[group.id]) || group.workflows[0] || null
    }
    const ns = "http://www.w3.org/2000/svg"
    function svg(tag, attrs) {
        const element = document.createElementNS(ns, tag)
        for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, value)
        return element
    }

    function tile(icon, x, y, type) {
        const glyph = {
            text: "M3 4h6M3 7h6M3 10h4",
            image: "M2.5 10l2.5-3 2 2 2.5-3M8.5 3.5h.1",
            images: "M2 5h5.5v6H2zM4.5 3H10v6H7.5",
            video: "M4 3.5l4.5 3.5L4 10z",
            audio: "M2.5 7h2l2.5-3v6L4.5 7M9 5l1 2-1 2",
            animation: "M2.5 4.5h4v5h-4zM5.5 3h4v5",
        }
        const group = svg("g", {transform: "translate(" + x + " " + y + ")", "data-media": type})
        group.append(svg("rect", {x: 0, y: 0, width: 12, height: 14, rx: 2}), svg("path", {d: glyph[type]}))
        icon.append(group)
    }

    function flow({inputs, output}) {
        const icon = svg("svg", {
            viewBox: "0 0 56 36", class: "experimental-workflow-flow", "aria-hidden": "true",
            fill: "none", stroke: "currentColor", "stroke-width": 1.5, "stroke-linecap": "round", "stroke-linejoin": "round",
        })
        if (!inputs.length) {
            tile(icon, 22, 11, output)
            return icon
        }
        const rows = inputs.length === 1 ? [11] : [2, 20]
        inputs.forEach((type, index) => tile(icon, 2, rows[index], type))
        tile(icon, 42, 11, output)
        icon.append(svg("path", {d: (inputs.length === 1 ? "M16 18h20" : "M16 9 C23 9 23 18 29 18 M16 27 C23 27 23 18 29 18 h7") + " M33 14l4 4-4 4"}))
        return icon
    }

    function button(labelText) {
        const row = document.createElement("button")
        row.type = "button"
        row.tabIndex = -1
        row.setAttribute("role", "menuitemradio")
        const label = document.createElement("span")
        label.textContent = labelText
        const check = document.createElement("span")
        check.className = "experimental-workflow-check"
        check.textContent = "✓"
        check.setAttribute("aria-hidden", "true")
        row.append(label, check)
        return row
    }

    function publish() {
        try {
            sessionStorage.setItem(key, mode)
            sessionStorage.setItem(key + ":inputs", JSON.stringify(choices))
        } catch (_) { /* Keep selection in memory. */ }
        updateIndicator()
        document.dispatchEvent(new CustomEvent("ed:workflowchange", {detail: context()}))
    }

    function publishAdvanced() {
        updateIndicator()
        document.dispatchEvent(new CustomEvent("ed:experimental-advanced-mode", {
            detail: {mode: editingMode},
        }))
    }
    const advancedToggle = document.createElement("button")
    advancedToggle.type = "button"
    advancedToggle.tabIndex = -1
    advancedToggle.className = "experimental-workflow-advanced-toggle"
    advancedToggle.setAttribute("role", "menuitemcheckbox")
    advancedToggle.textContent = "Advanced"
    advancedToggle.addEventListener("click", () => {
        showAdvanced = !showAdvanced
        if (!showAdvanced) {
            editingMode = null
            placeholderMode = null
        }
        publishAdvanced()
    })
    menu.append(advancedToggle)

    function selectStandard(id, workflow) {
        const hadEditor = editingMode !== null
        editingMode = null
        placeholderMode = null
        mode = id
        if (workflow) choices[mode] = workflow
        publish()
        if (hadEditor) publishAdvanced()
    }

    const groups = outputs.map(group => {
        const row = button(group.label)
        row.dataset.mode = group.id
        let detected
        if (group.detectInputs) {
            detected = document.createElement("small")
            detected.className = "experimental-workflow-detected"
            row.firstElementChild.append(detected)
        }
        const variants = document.createElement("div")
        variants.className = "experimental-workflow-variants"
        variants.setAttribute("role", "group")
        variants.setAttribute("aria-label", group.label + " workflows")
        const items = group.workflows.map(workflow => {
            const option = button(workflow.label)
            option.dataset.workflow = workflow.id
            option.prepend(flow({...workflow, output: group.id}))
            option.addEventListener("click", () => {
                selectStandard(group.id, workflow.id)
                closeMenu(true)
            })
            variants.append(option)
            return option
        })
        row.prepend(flow({inputs: [], output: group.id}))
        row.addEventListener("click", () => {
            selectStandard(group.id)
            if (!items.length) closeMenu(true)
        })
        const advanced = advancedModes[group.id]
        const advancedRow = document.createElement("div")
        advancedRow.className = "experimental-workflow-advanced-row"
        advancedRow.setAttribute("role", "presentation")
        const advancedOption = button(advanced.label + (advanced.placeholder ? " (not implemented)" : ""))
        advancedOption.dataset.advancedMode = advanced.id
        advancedRow.append(advancedOption)
        advancedOption.addEventListener("click", () => {
            if (!showAdvanced) return
            if (advanced.placeholder) {
                if (!unlocked.has(advanced.id)) return
                placeholderMode = advanced.id
                updateIndicator()
            } else {
                placeholderMode = null
                editingMode = advanced.id
                if (mode !== group.id) {
                    mode = group.id
                    publish()
                }
                publishAdvanced()
            }
            closeMenu(true)
        })
        let lock = null
        if (advanced.placeholder) {
            lock = document.createElement("button")
            lock.type = "button"
            lock.tabIndex = -1
            lock.className = "experimental-workflow-lock"
            lock.setAttribute("role", "menuitem")
            lock.dataset.lockMode = advanced.id
            const icon = document.createElement("i")
            icon.setAttribute("aria-hidden", "true")
            lock.append(icon)
            lock.addEventListener("click", () => {
                if (!showAdvanced) return
                if (unlocked.has(advanced.id)) {
                    unlocked.delete(advanced.id)
                    if (placeholderMode === advanced.id) placeholderMode = null
                } else unlocked.add(advanced.id)
                updateIndicator()
            })
            advancedRow.append(lock)
        }
        menu.append(row, variants, advancedRow)
        return {group, row, variants, items, detected, advanced, advancedRow, advancedOption, lock}
    })

    function modelField() {
        return document.getElementById("stable_diffusion_model")
    }

    function context() {
        const field = mode === "image" || mode === "video" ? modelField() : null
        return {
            mode, workflow: currentWorkflow()?.id || null,
            model: field?.dataset.path?.trim() || null,
            imageCount: mode === "image" ? imageInputCount() : null,
        }
    }

    function updateIndicator() {
        const selected = placeholderMode || editingMode
        const advanced = Object.values(advancedModes).find(option => option.id === selected)
        const label = advanced ? advanced.label + (advanced.placeholder ? " (not implemented)" : "") : byId.get(mode).label
        advancedToggle.setAttribute("aria-checked", String(showAdvanced))
        picker.title = "Desired output: " + label
        picker.setAttribute("aria-label", "Desired output: " + label)
        const workflow = currentWorkflow()
        indicator.textContent = "Desired output: " + label
        for (const {group, row, variants, items, detected, advanced, advancedRow, advancedOption, lock} of groups) {
            const isMode = group.id === mode
            const route = currentWorkflow(group)
            if (detected) detected.textContent = route.label
            row.setAttribute("aria-checked", String(isMode && !selected))
            advancedRow.hidden = !showAdvanced
            advancedOption.setAttribute("aria-checked", String(selected === advanced.id))
            if (lock) {
                const locked = !unlocked.has(advanced.id)
                advancedOption.disabled = locked
                lock.firstElementChild.className = locked ? "fa fa-lock" : "fa fa-unlock"
                lock.title = (locked ? "Unlock " : "Relock ") + advanced.label + " for this session"
                lock.setAttribute("aria-label", lock.title)
            }
            variants.hidden = !isMode || !items.length
            for (const item of items) item.setAttribute("aria-checked", String(isMode && item.dataset.workflow === workflow?.id))
        }
    }

    function requestMenu() {
        const request = new CustomEvent("ed:workflow-menu-request", {cancelable: true, detail: {open: openMenu}})
        if (document.dispatchEvent(request)) openMenu()
    }

    function openMenu() {
        if (closeTimer !== null) clearTimeout(closeTimer)
        closeTimer = null
        menu.hidden = false
        menu.classList.remove("experimental-slide-out", "experimental-slide-in")
        void menu.offsetWidth
        menu.classList.add("experimental-slide-in")
        picker.setAttribute("aria-expanded", "true")
        pane.scrollTop = 0
        const active = groups.find(({advanced}) => advanced.id === (placeholderMode || editingMode))?.advancedOption
        const standard = groups.find(({group}) => group.id === mode)?.row
        ;(active || standard)?.focus({preventScroll: true})
    }

    function closeMenu(focus = false, immediate = false) {
        if (menu.hidden || (closeTimer !== null && !immediate)) return
        if (closeTimer !== null) clearTimeout(closeTimer)
        closeTimer = null
        picker.setAttribute("aria-expanded", "false")
        menu.classList.remove("experimental-slide-in")
        const finish = () => {
            closeTimer = null
            menu.hidden = true
            menu.classList.remove("experimental-slide-out")
        }
        if (immediate || reducedMotion.matches) finish()
        else {
            menu.classList.add("experimental-slide-out")
            closeTimer = setTimeout(finish, 175)
        }
        if (focus) picker.focus({preventScroll: true})
    }

    picker.addEventListener("click", () => menu.hidden || closeTimer !== null ? requestMenu() : closeMenu(true))
    picker.addEventListener("keydown", event => {
        if (event.key === "Escape" && !menu.hidden) {
            event.preventDefault()
            event.stopPropagation()
            closeMenu(true)
            return
        }
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault()
            if (menu.hidden || closeTimer !== null) requestMenu()
        }
    })
    menu.addEventListener("keydown", event => {
        const rows = [advancedToggle, ...groups.flatMap(({row, variants, items, advancedRow, advancedOption, lock}) => [
            row, ...(variants.hidden ? [] : items),
            ...(advancedRow.hidden ? [] : [
                ...(!advancedOption.disabled ? [advancedOption] : []), ...(lock ? [lock] : []),
            ]),
        ])]
        const index = rows.indexOf(document.activeElement)
        let next
        if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); closeMenu(true); return }
        if (event.key === "Tab") { closeMenu(true); return }
        if (event.key === "ArrowDown") next = (index + 1) % rows.length
        if (event.key === "ArrowUp") next = (index + rows.length - 1) % rows.length
        if (event.key === "Home") next = 0
        if (event.key === "End") next = rows.length - 1
        if (next === undefined) return
        event.preventDefault()
        rows[next].focus()
    })
    document.addEventListener("pointerdown", event => {
        if (!picker.contains(event.target) && !menu.contains(event.target)) closeMenu()
    })
    for (const eventType of ["input", "change"]) {
        document.addEventListener(eventType, event => {
            if (event.target === modelField()) updateIndicator()
        })
    }
    document.addEventListener("tabClick", () => { closeMenu(false, true); updateIndicator() })
    document.addEventListener("refreshModels", updateIndicator)
    const inputs = new MutationObserver(updateIndicator)
    const sourceImage = document.getElementById("init_image_preview")
    const referenceImages = document.getElementById("ref_images_list")
    if (sourceImage) inputs.observe(sourceImage, {attributes: true, attributeFilter: ["src"]})
    if (referenceImages) inputs.observe(referenceImages, {childList: true, subtree: true})
    document.addEventListener("ed:guide-return", () => closeMenu())
    new MutationObserver(() => { if (sidebar.hidden) closeMenu(false, true) }).observe(sidebar, {attributes: true, attributeFilter: ["hidden"]})
    document.addEventListener("ed:experimental-owner-changed", ({detail}) => {
        const next = detail?.owner ?? null
        if (observedOwner !== undefined && observedOwner !== next) {
            unlocked.clear()
            showAdvanced = false
            placeholderMode = null
            editingMode = null
            publishAdvanced()
            closeMenu(true, true)
        }
        observedOwner = next
    })
    window.EDExperimentalAdvancedModes = Object.freeze({
        getMode: () => editingMode,
        getSelection: () => placeholderMode || editingMode || mode,
    })
    window.EasyDiffusionWorkflow = Object.freeze({getContext: context})
    updateIndicator()
    document.dispatchEvent(new CustomEvent("ed:workflowchange", {detail: context()}))
})()
