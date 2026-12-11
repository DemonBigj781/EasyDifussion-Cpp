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
        closeModal()
        textOptimizations.close()
        textEditors.forEach(editor => { editor.cancel(); editor.refresh() })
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
    const drawerActions = new Map()
    const operations = ["prepend", "append", "overwrite"]
    const genericDialog = element("dialog", "", {id:"experimental-text-inventory", "aria-labelledby":"exp-text-inventory-heading"})
    document.body.append(genericDialog)
    let dialogEpoch = 0
    let modalOpen = false
    let latestOwner
    let settleInsertion = null
    const experimentalEnabled = () => document.getElementById("container")?.classList.contains("experimental-sidebar-enabled")
    const closeModal = () => { if (genericDialog.open) genericDialog.close() }
    genericDialog.addEventListener("close", () => {
        ++dialogEpoch
        modalOpen = false
        const finish = settleInsertion
        settleInsertion = null
        finish?.(false)
        genericDialog.replaceChildren()
    })
    function showModal(title) {
        if (modalOpen || !experimentalEnabled() || typeof genericDialog.showModal !== "function") return null
        const epoch = ++dialogEpoch
        const heading = element("h2", title, {id:"exp-text-inventory-heading"})
        const content = element("div", "")
        const controls = element("div", "", {class:"exp-text-inventory-actions"})
        const feedback = element("p", "", {role:"status"})
        const cancel = button("Cancel", "Close dialog without applying changes")
        cancel.addEventListener("click", closeModal)
        controls.append(cancel)
        genericDialog.replaceChildren(heading, content, controls, feedback)
        genericDialog.showModal()
        modalOpen = true
        return {content, controls, feedback, live: () => genericDialog.open && dialogEpoch === epoch && experimentalEnabled()}
    }

    function runInsert(role, values, op) {
        store.insert(role, values, op)
        drawerActions.get(role)?.refresh()
        notify()
    }

    function recordId() {
        // Browser crypto is available on LAN HTTP even when randomUUID requires a secure context.
        if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID()
        const bits = globalThis.crypto?.getRandomValues(new Uint32Array(4))
        if (!bits) throw Error("Secure random IDs are unavailable.")
        return Array.from(bits, n => n.toString(16).padStart(8,"0")).join("")
    }

    function saveSelection(role, ids, set) {
        const values = store.snapshot(role.id, ids)
        if (values.length < (set ? 2 : 1)) return
        const ui = showModal(set ? "Save text set" : "Save text entry")
        if (!ui) return
        const label = element("label", "Name ", {for:"exp-text-save-name"})
        const name = element("input", "", {id:"exp-text-save-name", type:"text", maxlength:"120"})
        name.value = set ? role.label + " set (" + values.length + ")" :
            (values[0].trim().replace(/\s+/g, " ").slice(0, 70) || role.label + " entry")
        label.append(name)
        ui.content.append(label)
        const submit = button("Save", "Save to text inventory")
        ui.controls.prepend(submit)
        submit.addEventListener("click", async () => {
            if (!ui.live()) return
            const title = name.value.trim()
            if (!title) { ui.feedback.textContent = "Enter a name."; name.focus(); return }
            submit.disabled = true
            try {
                const storage = window.EDExperimentalStorage
                if (!storage) throw Error("Inventory storage is unavailable.")
                const owner = await storage.owner()
                if (!owner || !ui.live()) throw Error("Account unavailable.")
                await storage.put("text", {id:recordId(), role:role.id, kind:set ? "set" : "entry",
                    name:title, entries:values, savedAt:Date.now()})
                if (!ui.live() || await storage.owner() !== owner || !ui.live()) return
                drawerActions.get(role.id)?.announce(set ? "Text set saved." : "Text entry saved.")
                closeModal()
            } catch (_) {
                if (!ui.live()) return
                ui.feedback.textContent = "Could not save. Persistent inventory requires an authenticated account."
                submit.disabled = false
            }
        })
        name.focus()
    }

    async function openInventory(role) {
        const ui = showModal(role.label + " inventory")
        if (!ui) return
        ui.feedback.textContent = "Loading saved text…"
        let selected = null
        let owner = null
        let applying = false
        const actions = operations.map(op => {
            const b = button(op[0].toUpperCase()+op.slice(1), op[0].toUpperCase()+op.slice(1)+" saved text")
            b.disabled = true
            b.addEventListener("click", async () => {
                if (!selected || applying || !ui.live()) return
                const chosen = selected
                applying = true
                actions.forEach(action => action.disabled = true)
                try {
                    if (await window.EDExperimentalStorage.owner() !== owner || !ui.live()) return
                    runInsert(role.id, chosen.entries, op)
                    drawerActions.get(role.id)?.announce("Saved text applied.")
                    closeModal()
                } catch (_) {
                    if (!ui.live()) return
                    ui.feedback.textContent = "Could not apply saved text."
                    actions.forEach(action => action.disabled = false)
                } finally {
                    applying = false
                }
            })
            return b
        })
        // Preserve the requested visual operation order before Cancel.
        ui.controls.prepend(...actions)
        const list = element("div", "", {class:"exp-text-inventory-list", role:"group", "aria-label":"Saved entries and sets"})
        const filter = element("select", "", {"aria-label":"Filter by originating drawer"})
        filter.append(element("option", "All drawers", {value:"all"}),
            ...roles.map(source => element("option", source.label, {value:source.id})))
        filter.value = role.id
        filter.disabled = true
        const filterLabel = element("label", "Show saved text from ")
        filterLabel.append(filter)
        ui.content.append(element("p", "Overwrite replaces this drawer’s current entries. References to replaced entries will no longer resolve."),
            filterLabel, list)
        try {
            if (!window.EDExperimentalStorage) throw Error("Inventory storage is unavailable.")
            const storage = window.EDExperimentalStorage
            owner = await storage.owner()
            if (!owner || !ui.live()) throw Error("Account unavailable.")
            const records = await storage.list("text")
            if (!ui.live() || await storage.owner() !== owner || !ui.live()) return
            const compatible = records.filter(r => r && typeof r.id === "string" && drawerActions.has(r.role) &&
                ["set","entry"].includes(r.kind) && typeof r.name === "string" &&
                Array.isArray(r.entries) && r.entries.length && r.entries.every(value => typeof value === "string"))
            function showRecords() {
                selected = null
                actions.forEach(action => action.disabled = true)
                list.replaceChildren()
                const matching = compatible.filter(r => filter.value === "all" || r.role === filter.value)
                ui.feedback.textContent = matching.length ? "" : "No saved text matches this filter."
                for (const item of matching) {
                    const box = element("label", "", {class:"exp-text-inventory-item"})
                    const input = element("input", "", {type:"radio", name:"exp-text-inventory-selection", value:item.id})
                    const source = roles.find(candidate => candidate.id === item.role)
                    const title = element("strong", item.name + (item.kind === "set" ? " · Set (" + item.entries.length + ")" : " · Entry") +
                        (source.id === role.id ? "" : " · " + source.label))
                    const preview = element("ol", "")
                    for (const part of item.entries) preview.append(element("li", part || "(empty entry)"))
                    box.append(input, title, preview)
                    list.append(box)
                    input.addEventListener("change", () => {
                        if (!input.checked) return
                        selected = item
                        if (!applying) actions.forEach(b => b.disabled = false)
                    })
                }
            }
            filter.disabled = false
            filter.addEventListener("change", showRecords)
            showRecords()
            filter.focus()
        } catch (_) {
            if (!ui.live()) return
            ui.feedback.textContent = "Saved text is unavailable. Persistent inventory requires an authenticated account."
        }
    }

    function requestInsertion(text, operation) {
        if (typeof text !== "string" || !text.trim() || (operation && !operations.includes(operation))) return Promise.resolve(false)
        const ui = showModal("Choose a Text drawer")
        if (!ui) return Promise.resolve(false)
        const select = element("select", "", {"aria-label":"Destination Text drawer"})
        const placeholder = element("option", "Select a destination", {value:"", disabled:"", selected:""})
        select.append(placeholder)
        for (const role of roles) select.append(element("option", role.label, {value:role.id}))
        ui.content.append(element("p", "Choose which drawer will receive this as a separate text entry."),
            select, element("div", text, {class:"exp-text-inventory-preview"}))
        if (!operation || operation === "overwrite") {
            ui.content.append(element("p", "Overwrite replaces entries in the selected drawer and invalidates their references."))
        }
        return new Promise(resolve => {
            settleInsertion = resolve
            const buttons = (operation ? [operation] : operations).map(op => {
                const label = op[0].toUpperCase() + op.slice(1)
                const b = button(label, label + " generated text")
                b.disabled = true
                b.addEventListener("click", () => {
                    if (!ui.live() || !drawerActions.has(select.value)) return
                    runInsert(select.value, [text], op)
                    settleInsertion = null
                    closeModal()
                    resolve(true)
                })
                return b
            })
            ui.controls.prepend(...buttons)
            select.addEventListener("change", () => buttons.forEach(b => b.disabled = !drawerActions.has(select.value)))
            select.focus()
        })
    }
    let currentAdvancedMode = window.EDExperimentalAdvancedModes?.getMode() ?? null
    const textEditors = new Map()
    const isTextInferencing = () => currentAdvancedMode === "text-inferencing" && experimentalEnabled()
    const notifyAdvancedControls = () => textEditors.forEach(editor => editor.refresh())

    function textEntryEditor({id, role, input, row}) {
        let revisions = [store.get(id)?.text ?? ""]
        let cursor = 0
        let request = null
        const ui = element("section", "", {class:"exp-text-inventory-actions experimental-text-inference-entry"})
        const tools = element("div", "", {class:"experimental-text-actions"})
        const instruction = element("textarea", "", {id:"ed-text-instruction-"+id, rows:"3"})
        const label = element("label", "Edit instruction", {for:instruction.id})
        const instructionPanel = element("div", "", {id:"ed-text-instruction-panel-"+id, hidden:""})
        const edit = button("Instruction", "Show or hide edit instruction")
        const undo = button("Undo", "Undo text edit")
        const redo = button("Redo", "Redo text edit")
        for (const [control, icon] of [[edit, "pencil"], [undo, "undo"], [redo, "repeat"]]) {
            control.prepend(element("i", "", {class:"fa fa-" + icon, "aria-hidden":"true"}), document.createTextNode(" "))
        }
        const submit = button("Submit", "Submit edit instruction")
        const status = element("p", "", {role:"status"})
        const stateHint = element("p", "", {id:"ed-text-capability-"+id})
        instructionPanel.append(label, instruction, submit, stateHint, status)
        submit.setAttribute("aria-describedby",stateHint.id)
        tools.append(edit,undo,redo)
        ui.append(tools,instructionPanel)
        edit.setAttribute("aria-expanded","false")
        edit.setAttribute("aria-controls",instructionPanel.id)

        const commit = text => {
            if (!store.update(role.id,id,text)) return false
            if (revisions[cursor] !== text) {
                revisions = [...revisions.slice(0,cursor+1),text].slice(-64)
                cursor = revisions.length-1
                notify()
            }
            refresh()
            return true
        }

        const cancel = () => {
            if (!request) return
            request.abort()
            request = null
            status.textContent = "Edit cancelled."
        }
        const traverse = delta => {
            const next = cursor + delta
            if (next < 0 || next >= revisions.length) return
            cancel()
            if (!store.update(role.id,id,revisions[next])) return
            cursor = next
            input.value = revisions[cursor]
            refresh()
            notify()
        }

        function refresh() {
            const active = isTextInferencing()
            if (active && !ui.parentElement) row.append(ui)
            else if (!active && ui.parentElement) {
                cancel()
                ui.remove()
            }
            undo.disabled = cursor === 0
            redo.disabled = cursor >= revisions.length-1
            submit.hidden = !instruction.value.trim()
            const blocked = !textOptimizations.canSubmit()
            submit.disabled = !active || !instruction.value.trim() || !input.value.trim() || blocked || !!request
            const hint = blocked ? textOptimizations.textReason() : ""
            if (stateHint.textContent !== hint) stateHint.textContent = hint
        }

        edit.addEventListener("click", () => {
            instructionPanel.hidden = !instructionPanel.hidden
            edit.setAttribute("aria-expanded",String(!instructionPanel.hidden))
            if (!instructionPanel.hidden) instruction.focus()
        })
        instruction.addEventListener("input", () => { cancel(); refresh() })
        undo.addEventListener("click", () => traverse(-1))
        redo.addEventListener("click", () => traverse(1))
        input.addEventListener("input", () => { cancel(); commit(input.value) })
        input.addEventListener("beforeinput", event => {
            if (!isTextInferencing() || !["historyUndo","historyRedo"].includes(event.inputType) || !event.cancelable) return
            event.preventDefault()
            traverse(event.inputType === "historyUndo" ? -1 : 1)
        })
        input.addEventListener("keydown", event => {
            if (!isTextInferencing() || !(event.ctrlKey || event.metaKey) || event.altKey) return
            const key = event.key.toLowerCase()
            if (key !== "z" && key !== "y") return
            event.preventDefault()
            traverse(key === "y" || event.shiftKey ? 1 : -1)
        })
        submit.addEventListener("click", async () => {
            const settings = textOptimizations.textSettings()
            const text = store.get(id)?.text
            const editInstruction = instruction.value.trim()
            const backend = window.EDExperimentalAdvancedBackend
            if (submit.disabled || !isTextInferencing() || !settings || !text?.trim() || !editInstruction || typeof backend?.text !== "function") return
            const controller = new AbortController()
            request = controller
            status.textContent = "Editing text…"
            refresh()
            try {
                const result = await backend.text({text,instruction:editInstruction,...settings,signal:controller.signal})
                if (request !== controller || controller.signal.aborted || !isTextInferencing() || store.get(id)?.text !== text) return
                if (typeof result?.text !== "string") throw Error("The model did not return an edited text result.")
                if (commit(result.text)) {
                    input.value = result.text
                    status.textContent = result.text === text ? "The editor returned the text unchanged." : "Text edited. Undo is available."
                }
            } catch (error) {
                if (request === controller && !controller.signal.aborted) {
                    status.textContent = typeof error?.message === "string"
                        ? error.message.slice(0,256) : "The text edit failed; the original entry is unchanged."
                }
            } finally {
                if (request === controller) request = null
                refresh()
            }
        })
        textEditors.set(id,{refresh,cancel,remove:() => { cancel(); textEditors.delete(id) }})
        refresh()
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
        const selected = new Set()
        const inventory = button("Inventory", "Open " + role.label + " inventory")
        const saveSet = button("Save selected set", "Save selected text as a set")
        const actions = element("div", "", {class:"exp-text-inventory-actions"})
        saveSet.disabled = true
        actions.append(inventory, saveSet)
        inventory.addEventListener("click", () => openInventory(role))
        saveSet.addEventListener("click", () => saveSelection(role, selected, true))
        function synchronizeSelection() { saveSet.disabled = selected.size < 2 }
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
            const save = button("Save entry", "Save individual entry")
            const selectLabel = element("label", " Include in set")
            const select = element("input", "", {type:"checkbox", "aria-label":"Include entry in saved set"})
            selectLabel.prepend(select)
            select.addEventListener("change", () => {
                if (select.checked) selected.add(id)
                else selected.delete(id)
                synchronizeSelection()
            })
            save.addEventListener("click", () => saveSelection(role, [id], false))
            const toolbar = element("div", "", {class: "experimental-text-actions"})
            toolbar.append(grip, up, down, remove, save, selectLabel)
            row.append(title, input, toolbar)
            rows.set(id, {row, title, input, up, down})
            textEntryEditor({role,id,input,row})
            remove.addEventListener("click", () => {
                const ids = store.list(role.id).map(({id}) => id)
                const neighbor = ids[ids.indexOf(id)+1] || ids[ids.indexOf(id)-1]
                if (!store.remove(role.id, id)) return
                textEditors.get(id)?.remove()
                rows.delete(id)
                selected.delete(id)
                synchronizeSelection()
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
        drawerActions.set(role.id, {
            refresh() {
                const entries = store.list(role.id)
                const valid = new Set(entries.map(({id}) => id))
                for (const [id, {row}] of rows) {
                    if (valid.has(id)) continue
                    textEditors.get(id)?.remove()
                    row.remove()
                    rows.delete(id)
                    selected.delete(id)
                }
                for (const {id, text} of entries) if (!rows.has(id)) createRow(id).value = text
                synchronizeSelection()
                syncOrder()
            },
            announce(text) { message.textContent = text },
        })
        panel.append(heading, element("hr"), add, actions, list, message)
        panels.set(role.id, panel)
        mount.append(panel)
    }
    function addTextLLM(section) {
        const block = element("section", "", {class:"experimental-text-llm-config", hidden:"", "aria-labelledby":"experimental-text-llm-title"})
        const title = element("h3", "Text editing model", {id:"experimental-text-llm-title"})
        const selector = element("select", "", {id:"experimental-text-llm-model", disabled:""})
        const label = element("label", "LLM", {for:selector.id})
        const params = element("div", "")
        const state = element("p", "", {role:"status"})
        block.append(title,label,selector,params,state)
        section.append(block)
        const saved = new Map()
        let models = []
        let preferredModel = ""
        let message = ""
        let epoch = 0
        const fields = new Map()

        function changed() {
            notifyAdvancedControls()
        }
        function renderParams() {
            params.replaceChildren()
            fields.clear()
            const model = models.find(candidate => candidate.id === selector.value)
            if (!model) { changed(); return }
            const values = saved.get(model.id) || new Map()
            saved.set(model.id,values)
            const seen = new Set()
            for (const parameter of (Array.isArray(model.parameters) ? model.parameters : [])) {
                if (typeof parameter?.id !== "string" || !parameter.id || seen.has(parameter.id)) continue
                const type = parameter.type
                if (!["number","integer","float","int","boolean","bool","string","select","enum"].includes(type)) continue
                const id = "ed-text-llm-param-" + seen.size
                seen.add(parameter.id)
                const row = element("div", "", {class:"experimental-text-optimization-row"})
                const name = element("label", typeof parameter.label === "string" ? parameter.label : parameter.id, {for:id})
                const raw = values.has(parameter.id) ? values.get(parameter.id) : parameter.default
                let input, read
                if (["select","enum"].includes(type) && Array.isArray(parameter.options)) {
                    const options = parameter.options.filter(option =>
                        ["string","number","boolean"].includes(typeof option?.value))
                    input = element("select", "", {id})
                    options.forEach((option,index) => input.append(element("option",
                        typeof option.label === "string" ? option.label : String(option.value), {value:String(index)})))
                    const position = options.findIndex(option => option.value === raw)
                    input.value = position < 0 ? "" : String(position)
                    input.required = true
                    read = () => options[input.selectedIndex]?.value
                } else if (["boolean","bool"].includes(type)) {
                    input = element("input","",{id,type:"checkbox"})
                    input.checked = raw === true
                    read = () => input.checked
                } else if (type === "string") {
                    input = element("input","",{id,type:"text"})
                    if (typeof raw === "string") input.value = raw
                    read = () => input.value
                } else if (["number","integer","float","int"].includes(type)) {
                    input = element("input","",{id,type:"number",required:"",step:
                        ["integer","int"].includes(type) ? "1" : Number.isFinite(parameter.step) && parameter.step > 0 ? String(parameter.step) : "any"})
                    for (const limit of ["min","max"]) if (Number.isFinite(parameter[limit])) input[limit] = String(parameter[limit])
                    if (Number.isFinite(raw)) input.value = String(raw)
                    read = () => Number.isFinite(input.valueAsNumber) ? input.valueAsNumber : undefined
                } else continue
                input.addEventListener("input", () => { values.set(parameter.id,read()); changed() })
                fields.set(parameter.id,{input,read})
                row.append(name,input)
                params.append(row)
            }
            changed()
        }
        selector.addEventListener("change", () => { preferredModel = selector.value; renderParams() })

        function reason() {
            if (message) return message
            if (!selector.value) return "Choose an editing model in the Text gear."
            if (![...fields.values()].every(({input,read}) => input.validity.valid && read() !== undefined)) {
                return "Correct invalid model parameters in the Text gear."
            }
            return ""
        }
        function settings() {
            if (!isTextInferencing() || reason()) return null
            return {model:selector.value, parameters:Object.fromEntries([...fields].map(([id,{read}]) => [id,read()]))}
        }
        function updateMessage(text) {
            message = text
            state.textContent = message
        }
        async function showMode() {
            const run = ++epoch
            block.hidden = !isTextInferencing()
            models = []
            selector.replaceChildren(element("option","Choose an editing model",{value:""}))
            selector.disabled = true
            updateMessage(block.hidden ? "" : "Checking text-editing capabilities…")
            renderParams()
            if (block.hidden) return
            const api = window.EDExperimentalAdvancedBackend
            if (typeof api?.capabilities !== "function" || typeof api.text !== "function") {
                updateMessage("Text inferencing is not available on this backend.")
                changed()
                return
            }
            try {
                const capability = await api.capabilities("text")
                if (epoch !== run || !isTextInferencing()) return
                if (!capability?.available) {
                    updateMessage(capability?.reason || "Text inferencing is not available on this backend.")
                    changed()
                    return
                }
                models = (Array.isArray(capability.models) ? capability.models : []).filter((model,index,all) =>
                    typeof model?.id === "string" && model.id && all.findIndex(other => other?.id === model.id) === index)
                selector.append(...models.map(model => element("option",
                    typeof model.label === "string" ? model.label : model.id,{value:model.id})))
                selector.disabled = !models.length
                if (models.some(model => model.id === preferredModel)) selector.value = preferredModel
                updateMessage(models.length ? "" : "No enabled text editing models were reported.")
                renderParams()
            } catch (_) {
                if (epoch !== run || !isTextInferencing()) return
                updateMessage("Could not check which text editing models are available.")
                changed()
            }
        }
        return {showMode,reason,settings,clear() { saved.clear(); preferredModel = ""; showMode() }}
    }
    function addOptimizations() {
        const heading = mount.parentElement?.querySelector("h1")
        if (!heading) return {get: () => ({tome_ratio:0, negative_guidance_min_sigma:0}), set() {}, close() {}, reset() {}, showMode() {},
            canSubmit:() => false, textReason:() => "Text settings are unavailable.", textSettings:() => null}
        const fields = [
            ["tome_ratio", "ToMe (Token Merging)", "The fraction of tokens to merge during compatible inference. Use 0 to disable."],
            ["negative_guidance_min_sigma", "NGMS (Negative Guidance Minimum Sigma)", "Skip negative guidance below this sigma when supported. Use 0 to disable."],
        ]
        const section = element("section", "", {id:"experimental-text-optimizations", class:"panel-box", hidden:"",
            "aria-labelledby":"experimental-text-optimizations-title"})
        const toolbar = element("div", "", {class:"experimental-text-toolbar"})
        const gear = button("", "Text optimization settings")
        gear.id = "experimental-text-optimization-toggle"
        gear.setAttribute("aria-controls", section.id)
        gear.setAttribute("aria-expanded", "false")
        gear.append(element("i", "", {class:"fa fa-gear", "aria-hidden":"true"}))
        heading.before(toolbar)
        toolbar.append(heading, gear)
        mount.before(section)
        section.append(element("h2", "Text optimizations", {id:"experimental-text-optimizations-title"}))
        section.append(element("p", "These settings apply only to compatible Generate requests. They do not edit or combine your Text entries."))
        const controls = new Map()
        let lastPublished = ""
        const emit = () => {
            const detail = get()
            const current = JSON.stringify(detail)
            if (current === lastPublished) return
            lastPublished = current
            document.dispatchEvent(new CustomEvent("ed:experimental-text-optimizations-changed",{detail}))
        }

        function expand(open) {
            section.hidden = !open
            gear.setAttribute("aria-expanded", String(open))
        }
        function escape(event) {
            if (event.key !== "Escape" || section.hidden) return
            event.preventDefault()
            event.stopPropagation()
            expand(false)
            gear.focus()
        }
        gear.addEventListener("click", () => expand(section.hidden))
        gear.addEventListener("keydown", escape)
        section.addEventListener("keydown", escape)

        for (const [key, title, help] of fields) {
            const row = element("div", "", {class:"experimental-text-optimization-row"})
            const id = "experimental-text-" + key
            const label = element("label", title, {for:id})
            const hint = element("small", help, {id:id+"-hint"})
            const reason = element("span", "", {id:id+"-status", role:"status", class:"experimental-text-optimization-status"})
            const input = element("input", "", {id, type:"number", value:"0", min:"0", step:"any", disabled:"",
                "aria-describedby":hint.id + " " + reason.id})
            row.append(label, input, hint, reason)
            section.append(row)
            controls.set(key,{input,reason,limits:null,reasonText:"Select a compatible model to check availability."})
            input.addEventListener("input", () => { sync(key); emit() })
        }

        const llm = addTextLLM(section)
        function effective(control) {
            const {input, limits} = control
            if (!limits) return 0
            const value = input.valueAsNumber
            if (!Number.isFinite(value) || value < limits.min || (limits.max !== null && value > limits.max)) return 0
            return value
        }
        function get() {
            return Object.fromEntries([...controls].map(([name,control]) =>
                [name, experimentalEnabled() ? effective(control) : 0]))
        }

        function sync(key) {
            const control = controls.get(key)
            const {input, limits, reason, reasonText} = control
            input.disabled = !limits
            if (limits) {
                input.min = String(limits.min)
                if (limits.max === null) input.removeAttribute("max")
                else input.max = String(limits.max)
                input.step = limits.step
            }
            const invalid = !!limits && effective(control) === 0 && input.valueAsNumber !== 0
            if (invalid) input.setAttribute("aria-invalid","true")
            else input.removeAttribute("aria-invalid")
            const message = !limits ? reasonText : invalid
                ? "Not applied: enter a finite number " + (limits.max === null
                    ? "of " + limits.min + " or higher." : "from " + limits.min + " to " + limits.max + ".") : ""
            if (reason.textContent !== message) reason.textContent = message
        }

        function set(capabilities) {
            for (const [key,control] of controls) {
                const cap = capabilities?.[key]
                const min = cap?.min
                const max = cap?.max == null ? null : cap.max
                const numericPolicy = Number.isFinite(min) && min === 0 && (max === null || Number.isFinite(max) && max >= min)
                control.limits = cap?.available === true && numericPolicy ? {
                    min, max, step:Number.isFinite(cap.step) && cap.step > 0 ? String(cap.step) : "any",
                } : null
                control.reasonText = typeof cap?.reason === "string" && cap.reason.trim()
                    ? cap.reason : "Unavailable for the current model or settings."
                sync(key)
            }
            emit()
        }
        function reset() {
            llm.clear()
            for (const [key,{input}] of controls) { input.value = "0"; sync(key) }
            expand(false)
            emit()
        }
        for (const [key] of fields) sync(key)
        lastPublished = JSON.stringify(get())
        return {get,set,close:() => expand(false),reset,showMode:llm.showMode,
            canSubmit:() => llm.settings() !== null,textReason:llm.reason,textSettings:llm.settings}
    }
    const textOptimizations = addOptimizations()
    roles.forEach(build)
    document.addEventListener("ed:experimental-advanced-mode", event => {
        const mode = event.detail?.mode ?? null
        if (currentAdvancedMode === mode) return
        currentAdvancedMode = mode
        textOptimizations.showMode()
    })
    textOptimizations.showMode()
    document.addEventListener("ed:retract-drawers", close)
    document.addEventListener("ed:experimental-owner-changed", event => {
        const nextOwner = event.detail?.owner ?? null
        const previouslyKnown = latestOwner !== undefined
        const separated = previouslyKnown && latestOwner !== nextOwner
        latestOwner = nextOwner
        if (!separated) return
        closeModal()
        textOptimizations.reset()
        for (const role of roles) {
            for (const {id} of store.list(role.id)) store.remove(role.id, id)
            drawerActions.get(role.id)?.refresh()
        }
        notify()
    })
    let previousEnabled = experimentalEnabled()
    new MutationObserver(() => {
        const enabled = experimentalEnabled()
        if (!enabled) close()
        if (enabled !== previousEnabled) {
            previousEnabled = enabled
            textOptimizations.showMode()
        }
    }).observe(document.getElementById("container"), {attributes:true, attributeFilter:["class"]})
    window.EDTextProcessing = Object.freeze({
        drawers: () => roles.map(role => ({...role, selected: current === role.id})),
        open,
        getInput: store.get,
        listInputs: store.list,
        requestInsertion,
        getOptimizations: textOptimizations.get,
        setOptimizationCapabilities: textOptimizations.set,
    })
})()
