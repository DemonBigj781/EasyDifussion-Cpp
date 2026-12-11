;(() => {
    "use strict"
    const mount = document.getElementById("text-processing-drawers")
    if (!mount || !window.EDExperimentalTextEntries) return
    const store = window.EDExperimentalTextEntries.createTextEntries()
    const roles = [
        {id: "positive", label: "Positive Prompt", marker: "+", description: "What you want in the output."},
        {id: "negative", label: "Negative Prompt", marker: "−", description: "What the output should avoid."},
        {id: "neutral", label: "Neutral", marker: "0", description: "Text without a positive or negative role."},
        {id: "edit", label: "Edit", marker: "✎", description: "Describe changes to an existing result."},
    ]
    const panels = new Map()
    let current = null
    let dragged = null
    const element = (tag, text, attrs = {}) => {
        const node = document.createElement(tag)
        if (text) node.textContent = text
        for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value)
        return node
    }
    const button = (text, label) => element("button", text, {type: "button", "aria-label": label, title: label, class: "secondaryButton"})
    const notify = () => document.dispatchEvent(new Event("ed:experimental-text-inputs-changed"))
    const close = () => {
        current = null
        for (const panel of panels.values()) panel.hidden = true
    }
    function open(id) {
        const panel = panels.get(id)
        if (!panel) return null
        current = id
        for (const [role, section] of panels) section.hidden = role !== id
        return panel
    }
    function build(role) {
        const panel = element("section", "", {class: "experimental-text-drawer panel-box", hidden: "", "aria-labelledby": "text-input-" + role.id + "-heading"})
        panel.dataset.role = role.id
        const mark = element("span", role.marker, {class: "text-role-marker", "aria-hidden": "true", "data-role": role.id})
        const heading = element("h2", "", {id: "text-input-" + role.id + "-heading", class: "experimental-text-handle"})
        heading.append(mark, element("span", role.label))
        const add = button("+", "Add " + role.label + " entry")
        const list = element("ol", "", {class: "experimental-text-entries"})
        const message = element("p", "", {role: "status", class: "experimental-text-status"})
        const rows = new Map()
        function syncOrder() {
            const ordered = store.list(role.id)
            ordered.forEach(({id}, index) => {
                const {row, title, up, down} = rows.get(id)
                if (list.children[index] !== row) list.insertBefore(row, list.children[index] || null)
                title.textContent = role.label + " " + (index + 1)
                up.disabled = index === 0
                down.disabled = index === ordered.length - 1
            })
        }
        function reorder(id, target, side) {
            if (!store.move(role.id, id, target, side)) return
            syncOrder()
            message.textContent = "Entry reordered."
            notify()
        }
        function createRow(id) {
            const row = element("li", "", {class: "experimental-text-entry", "data-entry-id": id})
            const title = element("label", "", {for: "ed-text-" + id})
            const input = element("textarea", "", {id: "ed-text-" + id, rows: "3", spellcheck: "true"})
            const grip = button("↕", "Drag to reorder")
            grip.draggable = true
            const up = button("↑", "Move entry up")
            const down = button("↓", "Move entry down")
            const remove = button("×", "Delete entry")
            const toolbar = element("div", "", {class: "experimental-text-actions"})
            toolbar.append(grip, up, down, remove)
            row.append(title, input, toolbar)
            rows.set(id, {row, title, input, up, down})
            input.addEventListener("input", () => { store.update(role.id, id, input.value); notify() })
            remove.addEventListener("click", () => {
                const ids = store.list(role.id).map(({id}) => id)
                const neighbor = ids[ids.indexOf(id)+1] || ids[ids.indexOf(id)-1]
                if (!store.remove(role.id, id)) return
                rows.delete(id)
                row.remove()
                syncOrder()
                ;(rows.get(neighbor)?.input || add).focus()
                message.textContent = "Entry deleted."
                notify()
            })
            const nudge = delta => {
                const ids = store.list(role.id).map(({id}) => id)
                const neighbor = ids[ids.indexOf(id) + delta]
                if (neighbor) {
                    reorder(id, neighbor, delta < 0 ? "before" : "after")
                    ;(delta < 0 && !up.disabled ? up : delta > 0 && !down.disabled ? down : grip).focus()
                }
            }
            up.addEventListener("click", () => nudge(-1))
            down.addEventListener("click", () => nudge(1))
            grip.addEventListener("dragstart", event => {
                if (!event.dataTransfer) { event.preventDefault(); return }
                dragged = {role: role.id, id}
                event.dataTransfer.effectAllowed = "move"
                event.dataTransfer.setData("application/x-ed-text-entry", id)
            })
            grip.addEventListener("dragend", () => { dragged = null })
            let touchPointer = null
            grip.addEventListener("pointerdown", event => {
                if (event.pointerType !== "touch" && event.pointerType !== "pen") return
                touchPointer = event.pointerId
                grip.setPointerCapture(event.pointerId)
            })
            grip.addEventListener("pointerup", event => {
                if (touchPointer !== event.pointerId) return
                touchPointer = null
                const target = document.elementFromPoint(event.clientX, event.clientY)?.closest("[data-entry-id]")
                if (!target || target === row || target.parentElement !== list) return
                const bounds = target.getBoundingClientRect()
                reorder(id, target.dataset.entryId, event.clientY >= bounds.top + bounds.height / 2 ? "after" : "before")
            })
            grip.addEventListener("pointercancel", () => { touchPointer = null })
            row.addEventListener("dragover", event => {
                if (dragged?.role !== role.id || dragged.id === id) return
                event.preventDefault()
                if (event.dataTransfer) event.dataTransfer.dropEffect = "move"
            })
            row.addEventListener("drop", event => {
                if (dragged?.role !== role.id || dragged.id === id ||
                    event.dataTransfer?.getData("application/x-ed-text-entry") !== dragged.id) return
                event.preventDefault()
                const box = row.getBoundingClientRect()
                reorder(dragged.id, id, event.clientY >= box.top + box.height / 2 ? "after" : "before")
                dragged = null
            })
            return input
        }
        add.addEventListener("click", () => {
            const input = createRow(store.add(role.id))
            syncOrder()
            input.focus()
            message.textContent = "Entry added."
            notify()
        })
        panel.append(heading, element("hr"), add, list, message)
        panels.set(role.id, panel)
        mount.append(panel)
    }
    roles.forEach(build)
    document.addEventListener("ed:retract-drawers", close)
    window.EDTextProcessing = Object.freeze({
        drawers: () => roles.map(role => ({...role, selected: current === role.id})),
        open,
        getInput: store.get,
        listInputs: store.list,
    })
})()
