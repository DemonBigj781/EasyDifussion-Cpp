;(() => {
    "use strict"
    const key = "easyDiffusionNavigationSidebar:v1"
    const shell = document.getElementById("container")
    const header = document.getElementById("top-nav")
    const preference = document.getElementById("experimental-sidebar-setting")
    const button = document.getElementById("experimental-nav-toggle")
    const sidebar = document.getElementById("experimental-left-sidebar")
    const wordmark = document.getElementById("project-wordmark")
    const brand = document.getElementById("experimental-nav-brand")
    const wordmarkHome = document.createComment("project wordmark")
    const statusHome = document.createComment("renderer status")
    const status = document.getElementById("server-status")
    const statusDot = document.getElementById("server-status-color")
    const statusMessage = document.getElementById("server-status-msg")
    wordmark?.before(wordmarkHome)
    status?.before(statusHome)
    const strip = document.getElementById("experimental-nav-icon-strip")
    const pane = document.getElementById("experimental-nav-side-pane")
    const subpages = document.getElementById("experimental-nav-subpage-list")
    const tabs = document.getElementById("tab-container")
    const content = document.getElementById("tab-content-wrapper")
    const textTab = document.getElementById("tab-text-processing")
    const imageTab = document.getElementById("tab-image-preparation")
    const generateTab = document.getElementById("tab-experimental-generate")
    const pluginsTab = document.getElementById("tab-experimental-plugins")
    const experimentalTabs = [textTab, imageTab, generateTab, pluginsTab].filter(Boolean)
    const latestTab = document.getElementById("tab-latest-generation")
    const modePicker = document.getElementById("experimental-workflow-menu")
    if (!shell || !header || !preference || !button || !sidebar || !strip || !pane || !subpages || !tabs || !content) return

    // Move the one live tab list rather than copying tabs or binding new actions.
    if (typeof linkTabContents === "function") {
        for (const tab of [latestTab, ...experimentalTabs, document.getElementById("tab-output-gallery"), document.getElementById("tab-main")]) {
            if (tab) linkTabContents(tab)
        }
    }
    const home = document.createComment("top-level tabs")
    tabs.before(home)
    const narrow = window.matchMedia("(max-width: 960px)")
    let enabled = false
    let expanded = false
    let choiceCloseTimer = null
    let animatedDresser = null
    let activeShelf = null
    let nextDresser = null
    let scheduledSwitch = false
    let dresserId = "tab-main"
    let finishing = null
    const latest = document.getElementById("tab-content-latest-generation")
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)")
    const keyboardTabs = new Map()
    // Output changes Generate's contents, not the stable primary wall.
    // Hide unconverted legacy bookmarks without mutating their own hidden state.
    const legacyOrder = new Map()
    const primaryOrder = ["tab-text-processing", "tab-image-preparation",
        "tab-experimental-generate", "tab-experimental-plugins", "tab-output-gallery", "tab-settings"]
    function arrangeTabs() {
        const nodes = [...tabs.children]
        for (const node of nodes) if (!legacyOrder.has(node)) legacyOrder.set(node, legacyOrder.size)
        const priorities = enabled ? primaryOrder : []
        for (const node of nodes) {
            node.classList.toggle("experimental-legacy-bookmark", enabled && !primaryOrder.includes(node.id))
        }
        const rank = node => {
            const index = priorities.indexOf(node.id)
            return index < 0 ? priorities.length + legacyOrder.get(node) : index
        }
        const ordered = nodes.slice().sort((a, b) => rank(a) - rank(b))
        ordered.forEach((node, index) => {
            if (tabs.children[index] !== node) tabs.insertBefore(node, tabs.children[index] || null)
        })
    }
    document.addEventListener("ed:workflowchange", arrangeTabs)


    function updateKeyboardTabs() {
        // The required Main plugin may replace the tab's contents at startup.
        const imageTabLabel = document.getElementById("tab-main-label")
        const sectionName = "Generate"
        if (imageTabLabel && imageTabLabel.textContent !== sectionName) imageTabLabel.textContent = sectionName
        for (const [tab, added] of keyboardTabs) {
            if (enabled && tab.parentNode === tabs && !tab.classList.contains("experimental-legacy-bookmark")) continue
            for (const attr of added) tab.removeAttribute(attr)
            keyboardTabs.delete(tab)
        }
        if (!enabled) return
        tabs.querySelectorAll(":scope > .tab:not(.experimental-legacy-bookmark)").forEach(tab => {
            if (keyboardTabs.has(tab)) {
                if (tab.id === "tab-main") {
                    for (const attr of ["title", "aria-label"]) {
                        if (keyboardTabs.get(tab).has(attr) && tab.getAttribute(attr) !== sectionName) tab.setAttribute(attr, sectionName)
                    }
                }
                return
            }
            const added = new Set()
            function add(name, value) {
                if (!value || tab.hasAttribute(name)) return
                tab.setAttribute(name, value)
                added.add(name)
            }
            const name = tab.textContent.trim().replace(/\s+/g, " ")
            add("title", name)
            add("aria-label", name)
            if (!/^(A|BUTTON|INPUT)$/.test(tab.tagName) && !tab.hasAttribute("tabindex")) {
                add("role", "button")
                add("tabindex", "0")
            }
            keyboardTabs.set(tab, added)
        })
    }

    const groups = new Map()
    const sectionLinks = {
        "tab-main": [
            ["Prompt", "#editor-inputs-prompt"], ["Render settings", "#render-settings-entries"],
            ["Output settings", "#output-settings-entries"], ["Results", "#preview"],
        ],
        "tab-training": [
            ["SpriteGPT", "#training-spritegpt-status", "fieldset"], ["Dataset", "#training-dataset", "fieldset"],
            ["Training settings", "#training-kind", "fieldset"], ["Jobs and results", "#training-job", "fieldset"],
        ],
    }

    function usable(element, panel) {
        for (let node = element; node && node !== panel; node = node.parentElement) {
            if (node.hidden || node.classList.contains("displayNone") || node.classList.contains("hidden")) return false
        }
        return true
    }

    function choices(tab) {
        const panel = document.getElementById(tab.id.replace(/^tab-/, "tab-content-"))
        if (!panel || panel.parentElement !== content) return []
        if (tab.id === "tab-civitai") {
            const provider = panel.querySelector("#civitai-downloader-provider")
            const boards = panel.querySelector("[data-sidebar-imageboards-panel]")
            const switcher = panel.querySelector("[data-sidebar-imageboards-switch]")
            if (!provider || !boards || !switcher) return []
            return [
                ...[...provider.options].filter(option => !option.disabled).map(option => ({
                    label: option.textContent.trim(), selected: !boards.hidden ? false : provider.value === option.value,
                    open() {
                        if (!boards.hidden) switcher.click()
                        if (provider.value !== option.value) {
                            provider.value = option.value
                            provider.dispatchEvent(new Event("change", {bubbles: true}))
                        }
                        return provider
                    },
                })),
                {label: "Imageboards", selected: !boards.hidden, open() {
                    if (boards.hidden) switcher.click()
                    return boards
                }},
            ]
        }
        if (tab.id === "tab-text-processing") {
            return (window.EDTextProcessing?.drawers() || []).map(item => ({
                label: item.label, description: item.description, marker: item.marker, tone: item.id, selected: item.selected, open() {
                    return window.EDTextProcessing.open(item.id)
                },
            }))
        }
        if (tab.id === "tab-settings") return window.EDExperimentalSettings?.drawers() || []
        if (tab.id === "tab-output-gallery") {
            return (window.EDOutputGallery?.chapters() || []).map(item => ({
                label: item.label, selected: item.selected, open() {
                    window.EDOutputGallery.open(item.id)
                    return panel.querySelector("#output-gallery-chapter")
                },
            }))
        }
        if (tab.id === "tab-merge") {
            return [...panel.querySelectorAll("#model-tool-tab-bar > .tab")].filter(item => usable(item, panel)).map(item => ({
                label: item.textContent.trim(), selected: item.classList.contains("active"), open() {
                    item.click()
                    return document.getElementById(item.id.replace(/^tab-/, "tab-content-"))
                },
            }))
        }
        const localSections = (sectionLinks[tab.id] || []).flatMap(([label, selector, ancestor]) => {
            const target = panel.querySelector(selector)
            if (!target || !usable(target, panel)) return []
            return [{label, open() {
                const heading = target.previousElementSibling
                if (target.classList.contains("collapsible-content") && heading?.classList.contains("collapsible") &&
                        !heading.classList.contains("active")) heading.click()
                return (ancestor && target.closest(ancestor)) || target
            }}]
        })
        return localSections
    }

    function closeAfterNavigation() {
        // The opened drawer covers the chooser; do not shift the drawer during its slide.
        close(true, false)
    }

    function updateSubpages() {
        const visibleTabs = enabled ? [...tabs.querySelectorAll(":scope > .tab")].filter(tab =>
            tab.id && !tab.hidden && !tab.classList.contains("displayNone") && !tab.classList.contains("hidden") && !tab.classList.contains("experimental-legacy-bookmark")
        ) : []
        const current = visibleTabs.find(tab => tab.id === dresserId) || visibleTabs[0]
        const sectionTabs = current ? [current] : []
        tabs.querySelectorAll(":scope > .tab").forEach(tab => {
            const open = enabled && expanded && tab === current
            if (tab.classList.contains("experimental-dresser-open") !== open) tab.classList.toggle("experimental-dresser-open", open)
        })
        for (const [tab, group] of groups) {
            if (sectionTabs.includes(tab)) continue
            group.remove()
            groups.delete(tab)
        }
        if (!expanded) return
        let previous = null
        for (const tab of sectionTabs) {
            const name = tab.getAttribute("aria-label") || tab.textContent.trim()
            const options = choices(tab)
            const items = options.length ? options : [{label: "Open " + name, open() {}}]
            let group = groups.get(tab)
            if (!group) {
                group = document.createElement("div")
                group.className = "experimental-nav-subpages"
                group.setAttribute("role", "group")
                group.dataset.section = tab.id
                const heading = document.createElement("div")
                heading.className = "experimental-nav-subpage-heading"
                heading.setAttribute("aria-hidden", "true")
                group.append(heading)
                groups.set(tab, group)
            }
            const next = previous ? previous.nextElementSibling : subpages.firstElementChild
            if (next !== group) subpages.insertBefore(group, next)
            previous = group
            while (group.children.length > items.length + 1) group.lastElementChild.remove()
            if (group.firstElementChild.textContent !== name) group.firstElementChild.textContent = name
            group.setAttribute("aria-label", name + " subpages")
            items.forEach(({label, description, marker, tone, selected, open}, index) => {
                let link = group.children[index + 1]
                if (!link) {
                    link = document.createElement("button")
                    link.type = "button"
                    group.append(link)
                }
                if (description) {
                    if (link.dataset.cardLabel !== label || link.dataset.cardDescription !== description) {
                        const title = document.createElement("strong")
                        const detail = document.createElement("span")
                        title.className = "experimental-drawer-card-title"
                        if (marker) {
                            const mark = document.createElement("span")
                            mark.className = "text-role-marker"
                            mark.dataset.role = tone
                            mark.setAttribute("aria-hidden", "true")
                            mark.textContent = marker
                            title.append(mark)
                        }
                        title.append(document.createTextNode(label))
                        detail.textContent = description
                        link.replaceChildren(title, detail)
                        link.dataset.cardLabel = label
                        link.dataset.cardDescription = description
                        link.classList.add("experimental-drawer-card")
                    }
                } else if (link.textContent !== label || link.hasAttribute("data-card-label")) {
                    const mark = document.createElement("i")
                    mark.className = "fa fa-chevron-right experimental-drawer-icon"
                    mark.setAttribute("aria-hidden", "true")
                    link.replaceChildren(mark, document.createTextNode(label))
                    link.classList.remove("experimental-drawer-card")
                    delete link.dataset.cardLabel
                    delete link.dataset.cardDescription
                }
                if (selected && tab.classList.contains("active")) link.setAttribute("aria-current", "page")
                else link.removeAttribute("aria-current")
                const openDrawer = () => {
                    if (!tab.classList.contains("active")) tab.click()
                    if (!tab.classList.contains("active")) return
                    const target = open()
                    closeAfterNavigation()
                    if (target) {
                        target.classList.add("experimental-nav-destination")
                        if (activeShelf?.contains(target)) {
                            activeShelf.scrollTop += target.getBoundingClientRect().top - activeShelf.getBoundingClientRect().top - 8
                        } else target.scrollIntoView({block: "start", inline: "nearest"})
                    }
                    queueSubpages()
                }
                link.onclick = () => {
                    if (tab.id === "tab-text-processing" && expanded) queueDresserSwitch(openDrawer)
                    else openDrawer()
                }
            })
        }
    }

    let queued = false
    function queueSubpages() {
        if (!enabled || queued) return
        queued = true
        requestAnimationFrame(() => {
            queued = false
            arrangeTabs()
            updateKeyboardTabs()
            updateSubpages()
        })
    }

    function sizeDrawer() {
        shell.style.setProperty("--experimental-nav-offset", `${Math.ceil(header.getBoundingClientRect().height)}px`)
    }

    function syncBackgroundAccess() {
        if (latest) latest.inert = enabled && !!(activeShelf || expanded || choiceCloseTimer !== null || (modePicker && !modePicker.hidden))
    }

    function syncExpanded() {
        sizeDrawer()
        sidebar.hidden = !enabled
        sidebar.classList.toggle("experimental-nav-icons-only", enabled && !expanded && choiceCloseTimer === null)
        if (expanded) {
            if (choiceCloseTimer !== null) clearTimeout(choiceCloseTimer)
            choiceCloseTimer = null
            subpages.classList.remove("experimental-slide-out")
            if (animatedDresser !== dresserId) {
                subpages.classList.remove("experimental-slide-in")
                void subpages.offsetWidth
                subpages.classList.add("experimental-slide-in")
                animatedDresser = dresserId
            }
        } else if (choiceCloseTimer === null) {
            subpages.classList.remove("experimental-slide-in", "experimental-slide-out")
            animatedDresser = null
        }
        button.setAttribute("aria-expanded", String(enabled && (expanded || activeShelf)))
        button.setAttribute("aria-controls", activeShelf?.id || (modePicker && !modePicker.hidden ? modePicker.id : subpages.id))
        const label = "Retract all drawers"
        button.setAttribute("aria-label", label)
        button.title = label
        syncBackgroundAccess()
        updateSubpages()
        finishDresserSwitch()
    }

    function clearAnimation() {
        if (!finishing) return
        clearTimeout(finishing.timer)
        finishing.panel.classList.remove("experimental-shelf-closing")
        finishing = null
    }

    function markShelf(panel) {
        clearAnimation()
        if (activeShelf && activeShelf !== panel) activeShelf.classList.remove("experimental-page-shelf")
        activeShelf = panel
        if (activeShelf) activeShelf.classList.add("experimental-page-shelf")
        syncExpanded()
    }

    function retractShelf() {
        if (!activeShelf || finishing) return
        expanded = false
        syncExpanded()
        const panel = activeShelf
        const finish = () => {
            if (activeShelf !== panel) return
            clearAnimation()
            latestTab?.click()
            button.focus({preventScroll: true})
        }
        if (reducedMotion.matches) {
            finish()
        } else {
            panel.classList.add("experimental-shelf-closing")
            finishing = {panel, timer: setTimeout(finish, 190)}
        }
    }

    function syncBrandStatus() {
        if (!wordmark) return
        if (!enabled) {
            wordmark.style.removeProperty("--ed-rail-status")
            wordmark.title = "EasyDiffusion-CPP"
            wordmark.removeAttribute("aria-describedby")
            return
        }
        const color = statusDot?.style.color
        const known = ["var(--status-green)", "var(--status-orange)", "var(--status-red)"]
        wordmark.style.setProperty("--ed-rail-status", known.includes(color) ? color : "var(--status-orange)")
        wordmark.title = "EasyDiffusion-CPP · " + (statusMessage?.textContent.trim() || "Renderer status unknown")
        if (statusMessage) wordmark.setAttribute("aria-describedby", statusMessage.id)
    }

    function apply(value, open = false) {
        nextDresser = null
        if (choiceCloseTimer !== null) clearTimeout(choiceCloseTimer)
        choiceCloseTimer = null
        if (!value) {
            clearAnimation()
            activeShelf?.classList.remove("experimental-page-shelf")
            activeShelf = null
            if (latest) latest.inert = false
            document.dispatchEvent(new Event("ed:retract-drawers"))
        }
        if (!value && [latestTab, ...experimentalTabs].some(tab => tab?.classList.contains("active"))) {
            document.getElementById("tab-main")?.click()
        }
        for (const tab of experimentalTabs) tab.hidden = !value
        enabled = value
        expanded = value && open
        shell.classList.toggle("experimental-sidebar-enabled", enabled)
        preference.checked = enabled
        arrangeTabs()
        if (enabled) {
            strip.appendChild(tabs)
            if (wordmark && brand) brand.appendChild(wordmark)
            if (status && brand) brand.appendChild(status)
        } else {
            home.after(tabs)
            if (wordmark) wordmarkHome.after(wordmark)
            if (status) statusHome.after(status)
        }
        updateKeyboardTabs()
        syncBrandStatus()
        syncExpanded()
        if (enabled) latestTab?.click()
    }

    function close(returnFocus, animate = true) {
        if (!enabled || (!expanded && choiceCloseTimer === null)) return
        if (choiceCloseTimer !== null) clearTimeout(choiceCloseTimer)
        choiceCloseTimer = null
        if (expanded && animate && !reducedMotion.matches) {
            subpages.classList.remove("experimental-slide-in")
            subpages.classList.add("experimental-slide-out")
            choiceCloseTimer = setTimeout(() => {
                choiceCloseTimer = null
                syncExpanded()
            }, 175)
        }
        expanded = false
        syncExpanded()
        if (returnFocus) button.focus({preventScroll: true})
    }

    let saved = false
    try { saved = localStorage.getItem(key) === "on" } catch (_) { /* Default off. */ }
    apply(saved)
    if (modePicker) new MutationObserver(() => {
        syncBackgroundAccess()
        finishDresserSwitch()
    }).observe(modePicker, {attributes: true, attributeFilter: ["hidden"]})
    if (statusDot && statusMessage) {
        const statusObserver = new MutationObserver(syncBrandStatus)
        statusObserver.observe(statusDot, {attributes: true, attributeFilter: ["style"]})
        statusObserver.observe(statusMessage, {childList: true, characterData: true, subtree: true})
    }
    if (typeof ResizeObserver === "function") new ResizeObserver(sizeDrawer).observe(header)

    let preferenceChange = 0
    preference.addEventListener("change", async () => {
        const change = ++preferenceChange
        apply(preference.checked)
        const policy = window.EDSettingsPolicy
        if (policy) await policy.ready
        if (change !== preferenceChange || (policy && !policy.current().canPersistBrowser)) return
        try { localStorage.setItem(key, enabled ? "on" : "off") } catch (_) { /* Use for this page. */ }
    })
    button.addEventListener("click", () => {
        if (!enabled) return
        nextDresser = null
        const modeOpen = modePicker && !modePicker.hidden
        document.dispatchEvent(new Event("ed:retract-drawers"))
        document.dispatchEvent(new Event("ed:guide-return"))
        if (activeShelf && !finishing) retractShelf()
        else if (expanded || choiceCloseTimer !== null) close(false)
        else if (modeOpen) syncBackgroundAccess()
        button.focus({preventScroll: true})
    })
    function occupied() {
        return !!(activeShelf || expanded || choiceCloseTimer !== null || (modePicker && !modePicker.hidden))
    }

    function finishDresserSwitch() {
        if (!enabled || !nextDresser || occupied() || scheduledSwitch) return
        scheduledSwitch = true
        // Let the persistent image be painted after retraction, not an empty pane.
        requestAnimationFrame(() => requestAnimationFrame(() => {
            scheduledSwitch = false
            if (!enabled || !nextDresser || occupied()) return
            const open = nextDresser
            nextDresser = null
            open()
        }))
    }

    function queueDresserSwitch(open) {
        nextDresser = open
        if (activeShelf) retractShelf()
        else if (expanded) close(false)
        if (modePicker && !modePicker.hidden) document.dispatchEvent(new Event("ed:guide-return"))
        finishDresserSwitch()
    }

    function openDresser(tab) {
        if (!enabled || !tab || tab.hidden) return
        if (dresserId === tab.id && (activeShelf || expanded)) {
            nextDresser = null
            if (activeShelf) retractShelf()
            else close(false)
            return
        }
        const show = () => {
            if (tab.hidden || !tab.isConnected) return
            if ([imageTab, generateTab, pluginsTab].includes(tab)) {
                tab.click()
                return
            }
            dresserId = tab.id
            expanded = true
            pane.scrollTop = 0
            syncExpanded()
        }
        if (occupied() || nextDresser) queueDresserSwitch(show)
        else show()
    }

    // Keep scripted tab changes (for example Send to Images) using the original handlers.
    tabs.addEventListener("click", event => {
        if (!enabled || !event.isTrusted) return
        const tab = event.target.closest("#tab-container > .tab")
        if (!tab) return
        event.preventDefault()
        event.stopImmediatePropagation()
        openDresser(tab)
    }, true)
    new MutationObserver(queueSubpages).observe(tabs, {childList: true, subtree: true, attributes: true, attributeFilter: ["hidden", "class"]})
    new MutationObserver(records => {
        if (expanded && records.some(({target}) => target.closest?.("#tab-content-wrapper > .tab-content"))) queueSubpages()
    }).observe(content, {childList: true, subtree: true, attributes: true, attributeFilter: ["hidden", "class"]})
    new MutationObserver(queueSubpages).observe(content, {childList: true})
    content.addEventListener("change", queueSubpages)
    document.addEventListener("tabClick", event => {
        const tab = event.detail?.tab
        const panel = event.detail?.content
        if (enabled && tab?.parentElement === tabs && panel?.parentElement === content) {
            if (panel !== latest) dresserId = tab.id
            markShelf(panel === latest ? null : panel)
            if (event.detail.name === "output-gallery" && !tab.hidden) {
                dresserId = tab.id
                expanded = true
                syncExpanded()
                const group = groups.get(tab)
                if (group) pane.scrollTop += group.getBoundingClientRect().top - pane.getBoundingClientRect().top
            }
        }
        queueSubpages()
    })
    document.addEventListener("ed:workflow-menu-request", event => {
        if (!enabled || typeof event.detail?.open !== "function" || (!occupied() && !nextDresser)) return
        event.preventDefault()
        queueDresserSwitch(event.detail.open)
    })
    tabs.addEventListener("keydown", event => {
        if (!enabled || !keyboardTabs.get(event.target)?.has("tabindex") || !["Enter", " "].includes(event.key)) return
        event.preventDefault()
        openDresser(event.target)
    })
    document.addEventListener("keydown", event => {
        if (event.key === "Escape" && enabled) nextDresser = null
        if (event.key === "Escape" && enabled && activeShelf && !event.defaultPrevented &&
                !document.querySelector("dialog[open], .popup.active")) {
            event.preventDefault()
            retractShelf()
            return
        }
        if (event.key === "Escape" && enabled && expanded && (narrow.matches || sidebar.contains(event.target))) {
            close(sidebar.contains(document.activeElement))
        }
    })
    document.addEventListener("pointerdown", event => {
        if (narrow.matches && enabled && expanded && !sidebar.contains(event.target)) close(false)
    })
    narrow.addEventListener("change", event => { if (event.matches) close(false) })
})()
