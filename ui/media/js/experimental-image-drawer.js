;(() => {
    "use strict"
    const labels = Object.freeze({sam: "SAM", wd: "WD Tagger", upscale: "Upscale", face: "Face Correction", controlnet: "Pre-process"})
    const editKind = "image-editing"
    const maxBytes = 32 * 1024 * 1024
    const types = new Set(["image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp", "image/avif"])
    function imageBlob(blob) {
        if (!(blob instanceof Blob) || !types.has(blob.type) || !blob.size || blob.size > maxBytes) {
            throw Error("Choose a supported image up to 32 MiB.")
        }
        return blob
    }
    const makeID = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), n => n.toString(16).padStart(2, "0")).join("")
    function groupInventory(records) {
        const groups = new Map()
        for (const record of records) {
            if (!record || typeof record.id !== "string" || typeof record.preprocessor !== "string" || !record.preprocessor) continue
            if (!groups.has(record.preprocessor)) groups.set(record.preprocessor, [])
            groups.get(record.preprocessor).push(record)
        }
        return [...groups].sort(([left], [right]) => left.localeCompare(right))
    }
    function createState(nextID = makeID) {
        let source = null, loaded = null, activeControl = null, preprocessor = null, operation = null, result = null
        function load({blob, id, name}) {
            loaded = source = Object.freeze({blob: imageBlob(blob), id: id || nextID(), name: name || "Loaded image"})
            operation = result = null
            return loaded
        }
        function loadControl(record, blob) {
            if (typeof record?.id !== "string" || typeof record.preprocessor !== "string" || !record.preprocessor) throw Error("Invalid ControlNet reference.")
            activeControl = Object.freeze({id: record.id, name: record.name || record.preprocessor, blob: imageBlob(blob),
                preprocessor: record.preprocessor, args: Object.freeze({...record.args})})
            preprocessor = activeControl.preprocessor
            loaded = Object.freeze({id: "controlnet-" + record.id, blob, name: activeControl.name})
            operation = result = null
            return loaded
        }
        function begin(kind) {
            if (!loaded || (!Object.hasOwn(labels, kind) && kind !== editKind)) throw Error("Load an image first.")
            operation = kind
            result = null
        }
        function complete(value) {
            if (!operation) throw Error("No active processing operation.")
            result = value
        }
        const finish = () => { operation = result = null }
        function adopt() {
            if (!["upscale", "face", editKind].includes(operation) || !result?.blob) throw Error("There is no comparison result to adopt.")
            if (!source) source = loaded
            loaded = Object.freeze({id: nextID(), blob: imageBlob(result.blob), name: loaded.name + " · " + (operation === editKind ? "Image Editing" : labels[operation])})
            finish()
        }
        function record() {
            if (operation !== "controlnet" || !result?.blob) throw Error("There is no ControlNet result to save.")
            return {id: nextID(), name: loaded.name + " · " + result.preprocessor, preprocessor: result.preprocessor,
                args: {...result.args}, blob: imageBlob(result.blob)}
        }
        function clear() {
            source = loaded = activeControl = preprocessor = null
            finish()
        }
        return Object.freeze({load, loadControl, begin, complete, finish, adopt, record, clear,
            snapshot: () => ({source, loaded, activeControl, preprocessor, operation, result})})
    }
    function makeFilterRequest(image, filter, model, args) {
        const modelKey = filter.startsWith("controlnet_") ? filter.slice("controlnet_".length) : filter
        return {image, filter, filter_params: {[filter]: {...args}}, model_paths: {[modelKey]: model},
            output_format: "png", temporary_output: true, save_to_disk_path: null}
    }
    if (typeof module === "object" && module.exports) {
        module.exports = {createState, groupInventory, makeFilterRequest}
        return
    }
    const mount = document.getElementById("experimental-image-drawer")
    if (!mount) return
    const state = createState()
    let generation = 0, message = "", pending = false
    const urls = new Set()
    let advancedMode = window.EDExperimentalAdvancedModes?.getMode()
    let editCapabilities = null, editCapabilityTicket = 0, editAbort = null
    let editDraft = {instruction: "", model: "", parameters: {}, gear: false}
    let editArchive = []
    const clearEditRequest = () => { editAbort?.abort(); editAbort = null }
    function el(tag, name, props = {}) {
        const node = document.createElement(tag)
        if (name) node.textContent = name
        Object.assign(node, props)
        return node
    }
    function button(title, action, disabled = false) {
        const node = el("button", title, {type: "button", className: "secondaryButton", disabled})
        node.addEventListener("click", action)
        return node
    }
    function labeled(label, node) {
        const line = el("label", label, {className: "experimental-image-setting"})
        line.append(node)
        return line
    }
    function select(items, value) {
        const node = el("select")
        for (const [id, name] of items) node.append(el("option", name, {value: id}))
        if (items.some(([id]) => id === value)) node.value = value
        return node
    }
    const input = (value, type = "text", props = {}) => el("input", "", {value, type, ...props})
    function image(label, blob) {
        const figure = el("figure")
        const url = URL.createObjectURL(blob)
        urls.add(url)
        figure.append(el("figcaption", label), el("img", "", {src: url, alt: label, decoding: "async"}))
        return figure
    }
    function release() {
        for (const url of urls) URL.revokeObjectURL(url)
        urls.clear()
    }
    function encode(blob) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader()
            reader.onload = () => resolve(reader.result)
            reader.onerror = () => reject(Error("Could not read the image."))
            reader.readAsDataURL(blob)
        })
    }
    function decode(value, allowRaw = false) {
        const match = /^data:(image\/(?:png|jpeg|webp|gif|bmp|avif));base64,([A-Za-z0-9+/]+={0,2})$/.exec(value || "")
        const encoded = match?.[2] || (allowRaw && /^[A-Za-z0-9+/]+={0,2}$/.test(value || "") ? value : "")
        if (!encoded || encoded.length > Math.ceil(maxBytes / 3) * 4) throw Error("Backend returned no supported image.")
        return imageBlob(new Blob([Uint8Array.from(atob(encoded), c => c.charCodeAt(0))], {type: match?.[1] || "image/png"}))
    }
    const sizes = new WeakMap()
    async function checkImage(blob) {
        imageBlob(blob)
        const img = new Image()
        const url = URL.createObjectURL(blob)
        try {
            await new Promise((resolve, reject) => {
                img.onload = resolve
                img.onerror = () => reject(Error("The image could not be decoded."))
                img.src = url
            })
            if (!img.naturalWidth || !img.naturalHeight) throw Error("The image has no drawable pixels.")
            sizes.set(blob, {width: img.naturalWidth, height: img.naturalHeight})
            return blob
        } finally { URL.revokeObjectURL(url) }
    }
    function emit() {
        document.dispatchEvent(new Event("ed:experimental-image-changed"))
    }
    async function load(record) {
        const token = ++generation
        clearEditRequest()
        pending = false
        const blob = await checkImage(record.blob)
        if (token !== generation) return false
        state.load({...record, blob})
        message = ""
        render()
        emit()
        return true
    }
    function finish(status = "") {
        clearEditRequest()
        generation++
        pending = false
        state.finish()
        message = status
        render()
    }
    async function busy(action, onSuccess) {
        if (pending) return
        const token = ++generation
        pending = true
        message = "Processing…"
        render()
        try {
            const value = await action(() => token === generation)
            if (token === generation) {
                pending = false
                message = ""
                onSuccess(value)
            }
        } catch (error) {
            if (token === generation) {
                pending = false
                message = error.message || "Processing failed."
            }
        }
        if (token === generation) render()
    }
    async function jsonPost(url, data) {
        const response = await fetch(url, {method: "POST", credentials: "same-origin", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)})
        const result = await response.json()
        if (!response.ok) throw Error(typeof result.detail === "string" ? result.detail : "Backend rejected the operation (HTTP " + response.status + ").")
        return result
    }
    function catalog(tag) {
        const models = typeof modelsCache === "undefined" ? [] : modelsCache?.models || []
        return models.filter(model => model.tags?.[0] === tag && typeof model.model === "string")
            .map(({model, name}) => [model, name || model]).sort((a,b) => a[1].localeCompare(b[1]))
    }
    async function transform(loaded, filter, model, args, valid) {
        if (typeof SD === "undefined" || typeof SD.filter !== "function") throw Error("The image filter backend is not connected.")
        const data = await encode(loaded.blob)
        if (!valid()) throw Error("Processing canceled.")
        const result = await SD.filter(makeFilterRequest(data, filter, model, args))
        if (result?.status !== "succeeded") throw Error(result?.detail || "The filter did not report success.")
        return checkImage(decode(result.output?.[0], true))
    }
    function populateOperations(target, snapshot) {
        const {loaded, operation, result} = snapshot
        if (operation === editKind) return populateImageEditing(target, snapshot)
        target.append(el("h2", labels[operation]))
        if (pending) {
            target.append(button("Discard", () => finish("Temporary result discarded.")))
            return
        }
        if (result) {
            if (operation === "wd") {
                const text = el("textarea", "", {value: result.text, rows: 5})
                target.append(labeled("Generated tags", text))
                for (const mode of ["Prepend", "Append", "Overwrite"]) {
                    target.append(button(mode, async () => {
                        const transfer = window.EDTextProcessing?.requestInsertion
                        if (!transfer) { message = "The Text destination chooser is unavailable."; render(); return }
                        const token = generation
                        try {
                            if (await transfer(text.value, mode.toLowerCase()) && token === generation) finish("Tags transferred to Text.")
                        } catch (error) {
                            if (token === generation) { message = error.message; render() }
                        }
                    }))
                }
            } else if (operation === "controlnet") {
                target.append(image("Temporary " + result.preprocessor + " output", result.blob))
                target.append(button("Save to ControlNet", () => {
                    const record = state.record()
                    busy(async () => {
                        if (!window.EDExperimentalStorage) throw Error("ControlNet storage is unavailable.")
                        await window.EDExperimentalStorage.put("controlnet", record)
                    }, () => finish("Saved to ControlNet. The loaded image is unchanged."))
                }))
            } else if (operation === "upscale" || operation === "face") {
                comparison(target, result.blob)
            }
            target.append(button("Scrap", () => finish("Temporary result discarded.")))
            return
        }
        if (operation === "sam" || operation === "face") {
            const detail = operation === "sam"
                ? "Text-guided SAM is unavailable. The native SAM endpoint only accepts a point or box, not text. No mask was generated."
                : "Face correction is unavailable in the recovered native renderer. Its image-filter endpoint does not apply GFPGAN or CodeFormer. No result was generated."
            target.append(el("p", detail))
        } else {
            const form = el("form", "", {className: "experimental-image-settings"})
            if (operation === "wd") {
                const models = catalog("wd14-tagger")
                const model = select(models)
                const threshold = input("0.35", "number", {min: "0", max: "1", step: "0.01", required: true})
                const character = input("0.85", "number", {min: "0", max: "1", step: "0.01", required: true})
                const exclude = input("")
                const underscores = input("", "checkbox"), comma = input("", "checkbox")
                form.append(labeled("Tagger model", model), labeled("General threshold", threshold),
                    labeled("Character threshold", character), labeled("Exclude tags", exclude),
                    labeled("Replace underscores", underscores), labeled("Trailing comma", comma),
                    el("button", "Generate", {type: "submit", disabled: !models.length}))
                if (!models.length) form.append(el("p", "No WD Tagger model was reported by the backend catalog."))
                form.addEventListener("submit", event => {
                    event.preventDefault()
                    if (!model.value) return
                    const args = {model: model.value, threshold: threshold.valueAsNumber, character_threshold: character.valueAsNumber,
                        exclude_tags: exclude.value, replace_underscore: underscores.checked, trailing_comma: comma.checked}
                    busy(async valid => {
                        const encoded = await encode(loaded.blob)
                        if (!valid()) throw Error("Processing canceled.")
                        const response = await jsonPost("/tag", {...args, image: encoded})
                        if (typeof response.tags !== "string") throw Error("Tagger returned no valid response.")
                        return {text: response.tags}
                    }, state.complete)
                })
            } else if (operation === "upscale") {
                const models = catalog("realesrgan")
                const model = select(models)
                const scale = input("2", "number", {min: "2", max: "4", step: "1", required: true})
                form.append(labeled("Upscale model", model), labeled("Scale", scale),
                    el("button", "Submit", {type: "submit", disabled: !models.length}))
                if (!models.length) form.append(el("p", "No native ESRGAN model was reported by the backend catalog."))
                form.addEventListener("submit", event => {
                    event.preventDefault()
                    if (!model.value) return
                    const choice = model.value, args = {scale: scale.valueAsNumber, upscaler: model.value}
                    busy(async valid => {
                        const blob = await transform(loaded, "realesrgan", choice, args, valid)
                        const original = sizes.get(loaded.blob), output = sizes.get(blob)
                        if (!original || output.width !== original.width * args.scale ||
                            output.height !== original.height * args.scale) {
                            throw Error("The native renderer did not return the requested upscale dimensions.")
                        }
                        return {blob}
                    }, state.complete)
                })
            } else {
                const configured = snapshot.preprocessor
                const available = [["canny", "Canny"]]
                if (configured && configured !== "canny") available.unshift([configured, configured + " (not supported here)"])
                const preprocessor = select(available, configured)
                const submit = el("button", "Submit", {type: "submit", disabled: preprocessor.value !== "canny"})
                preprocessor.addEventListener("change", () => { submit.disabled = preprocessor.value !== "canny" })
                const high = input(String(snapshot.activeControl?.args.high ?? 0.08), "number",
                    {min: "0", max: "1", step: "0.01", required: true})
                const low = input(String(snapshot.activeControl?.args.low ?? 0.08), "number",
                    {min: "0", max: "1", step: "0.01", required: true})
                const invert = input("", "checkbox", {checked: snapshot.activeControl?.args.invert === true})
                form.append(labeled("Preprocessor", preprocessor), labeled("High threshold", high),
                    labeled("Low threshold", low), labeled("Invert output", invert), submit)
                for (const control of [high, low]) control.addEventListener("input", () => low.setCustomValidity(""))
                form.addEventListener("submit", event => {
                    event.preventDefault()
                    const choice = preprocessor.value
                    if (choice !== "canny") return
                    const args = {high: high.valueAsNumber, low: low.valueAsNumber, invert: invert.checked}
                    if (args.low > args.high) { low.setCustomValidity("Low threshold cannot exceed high."); low.reportValidity(); return }
                    busy(async valid => ({
                        blob: await transform(loaded, "controlnet_" + choice, choice, {...args, ed_controlnet_strict: true}, valid),
                        preprocessor: choice, args,
                    }), state.complete)
                })
            }
            target.append(form)
        }
        target.append(button("Scrap", () => finish()))
    }
    function comparison(target, blob) {
        target.append(image("Proposed result", blob), button("Adopt", () => {
            state.adopt()
            finish("Result adopted; the original source is preserved.")
            emit()
        }))
    }
    function editModel() {
        return editCapabilities?.models?.find(model => model.id === editDraft.model)
    }
    async function openImageEditing() {
        state.begin(editKind)
        message = ""
        const ticket = ++editCapabilityTicket
        editCapabilities = null
        render()
        try {
            const adapter = window.EDExperimentalAdvancedBackend
            const capabilities = adapter && typeof adapter.image === "function" ? await adapter.capabilities("image") : null
            if (ticket !== editCapabilityTicket || advancedMode !== editKind) return
            editCapabilities = capabilities?.available && Array.isArray(capabilities.models) && capabilities.models.length
                ? capabilities : {available: false, reason: capabilities?.reason || "No compatible image editing backend is available."}
            if (editCapabilities.available && !editModel()) {
                editDraft.model = editCapabilities.models[0].id
                editDraft.parameters = {}
            }
        } catch (error) {
            if (ticket !== editCapabilityTicket || advancedMode !== editKind) return
            editCapabilities = {available: false, reason: error.message || "Image editing capabilities could not be loaded."}
        }
        if (state.snapshot().operation === editKind) render()
    }
    function populateImageEditing(target, {loaded, result}) {
        target.append(el("h2", "Image Editing"))
        if (pending) {
            target.append(button("Discard", () => finish("Temporary result discarded.")))
            return
        }
        if (result) {
            comparison(target, result.blob)
            target.append(button("Scrap", () => finish("Temporary result discarded.")),
                button("Archive for Later", () => {
                    const archivedBytes = editArchive.reduce((total, item) => total + item.blob.size, 0)
                    if (archivedBytes + result.blob.size > 128 * 1024 * 1024) {
                        message = "The session archive is full. Adopt or scrap this result."
                        render()
                        return
                    }
                    editArchive.push(Object.freeze({id: makeID(), sourceID: loaded.id, blob: result.blob}))
                    finish("Archived for this session only. The loaded image is unchanged.")
                }))
            target.append(el("p", "Archive for Later keeps the result for this session only. Permanent storage and retrieval are not implemented."))
            return
        }
        const form = el("form", "", {className: "experimental-image-settings"})
        const instruction = el("textarea", "", {value: editDraft.instruction, rows: 4, required: true})
        instruction.addEventListener("input", () => { editDraft.instruction = instruction.value })
        const gear = button("⚙", () => {
            editDraft.gear = !editDraft.gear
            render()
        })
        gear.setAttribute("aria-label", "Image editing model settings")
        gear.setAttribute("aria-expanded", String(editDraft.gear))
        const entry = el("div", "", {className: "experimental-image-actions"})
        entry.append(labeled("Editing instruction", instruction), gear)
        form.append(entry)
        if (!editCapabilities?.available) form.append(el("p", editCapabilities?.reason || "Checking image editing capabilities…"))
        const model = editModel()
        const readers = []
        if (model) {
            const panel = el("div", "", {className: "experimental-image-settings"})
            if (!editDraft.gear) panel.style.display = "none"
            const modelSelect = select(editCapabilities.models.map(choice => [choice.id, choice.label || choice.id]), model.id)
            modelSelect.addEventListener("change", () => {
                editDraft.model = modelSelect.value
                editDraft.parameters = {}
                render()
            })
            panel.append(labeled("Editing model", modelSelect))
            for (const field of model.parameters || []) {
                const value = Object.hasOwn(editDraft.parameters, field.id) ? editDraft.parameters[field.id] : field.default
                let control, read
                if (["boolean", "checkbox"].includes(field.type)) {
                    control = input("", "checkbox", {checked: value === true})
                    read = () => control.checked
                } else if (Array.isArray(field.options) && field.options.length) {
                    control = select(field.options.map(({value, label}, index) => [String(index), label ?? String(value)]),
                        String(field.options.findIndex(option => option.value === value)))
                    read = () => field.options[Number(control.value)]?.value
                } else if (["integer", "number"].includes(field.type)) {
                    control = input(value ?? "", "number", {step: field.step ?? (field.type === "integer" ? "1" : "any")})
                    if (field.min != null) control.min = field.min
                    if (field.max != null) control.max = field.max
                    read = () => control.value === "" ? undefined : control.valueAsNumber
                } else if (["text", "string"].includes(field.type)) {
                    control = input(value ?? "")
                    read = () => control.value
                } else continue
                control.addEventListener("input", () => {
                    editDraft.parameters = {...editDraft.parameters, [field.id]: read()}
                })
                panel.append(labeled(field.label || field.id, control))
                readers.push([field.id, read])
            }
            form.append(panel)
        }
        form.append(el("button", "Submit image edit", {type: "submit", disabled: !model}))
        form.addEventListener("submit", event => {
            event.preventDefault()
            const text = instruction.value.trim()
            if (!model || !text) { instruction.focus(); return }
            const parameters = Object.fromEntries(readers.map(([id, read]) => [id, read()]).filter(([, value]) => value !== undefined))
            editDraft.instruction = instruction.value
            const controller = new AbortController()
            editAbort = controller
            busy(async valid => {
                const answer = await window.EDExperimentalAdvancedBackend.image({
                    image: loaded.blob, instruction: text, model: model.id, parameters, signal: controller.signal
                })
                if (!valid()) throw Error("Image editing canceled.")
                const blob = await checkImage(answer?.blob)
                return {blob}
            }, state.complete)
        })
        target.append(form, button("Collapse Image Editing", () => finish()))
    }
    function render() {
        release()
        const snapshot = state.snapshot()
        const target = el("section", "", {className: "experimental-image-workspace"})
        target.append(el("p", message, {className: "experimental-image-status", role: "status"}))
        if (!snapshot.operation) {
            const file = input("", "file", {accept: "image/png,image/jpeg,image/webp,image/gif,image/bmp,image/avif"})
            file.setAttribute("aria-label", "Load Image")
            file.className = "experimental-image-file"
            file.addEventListener("change", () => {
                const chosen = file.files?.[0]
                if (!chosen) return
                const expected = generation + 1
                load({blob: chosen, name: chosen.name}).catch(error => { if (generation === expected) { message = error.message; render() } })
            })
            target.append(button("Load Image", () => file.click()), file, button("Load ControlNet", openInventory))
            if (!snapshot.loaded) target.append(el("p", "Load an image or a saved ControlNet reference to reveal preparation tools."))
            if (snapshot.activeControl) target.append(el("p", "Active ControlNet: " + snapshot.activeControl.preprocessor))
        }
        if (snapshot.loaded) {
            target.append(image(snapshot.loaded.name, snapshot.loaded.blob))
            if (snapshot.operation) populateOperations(target, snapshot)
            else {
                const actions = el("div", "", {className: "experimental-image-actions"})
                for (const [key, title] of Object.entries(labels)) actions.append(button(title, () => { state.begin(key); message = ""; render() }))
                if (advancedMode === editKind) actions.append(button("Image Editing", openImageEditing))
                target.append(actions)
            }
        }
        mount.replaceChildren(target)
    }
    let inventory = null
    async function openInventory() {
        if (inventory) return
        const dialog = el("dialog", "", {className: "experimental-image-inventory"})
        const list = el("div", "", {className: "experimental-controlnet-folders"})
        const feedback = el("p", "Loading saved ControlNet images…")
        inventory = dialog
        dialog.setAttribute("aria-label", "ControlNet inventory")
        dialog.append(el("h2", "Load ControlNet"), feedback, list, button("Close", () => dialog.close()))
        dialog.addEventListener("close", () => { inventory = null; dialog.remove() })
        document.body.append(dialog)
        dialog.showModal()
        try {
            if (!window.EDExperimentalStorage) throw Error("ControlNet storage is unavailable.")
            const records = await window.EDExperimentalStorage.list("controlnet")
            if (inventory !== dialog || !dialog.open) return
            const groups = groupInventory(records)
            feedback.textContent = groups.length ? "Choose a saved reference." : "No ControlNet references have been saved."
            for (const [preprocessor, items] of groups) {
                const folder = el("details", "", {open: groups.length === 1})
                folder.append(el("summary", preprocessor))
                const tiles = el("div", "", {className: "experimental-controlnet-tiles"})
                for (const record of items) {
                    const item = button(record.name || record.preprocessor, async () => {
                        if (item.disabled) return
                        item.disabled = true
                        const token = ++generation
                        try {
                            const blob = await window.EDExperimentalStorage.getBlob("controlnet", record.id)
                            await checkImage(blob)
                            if (token !== generation || inventory !== dialog || !dialog.open) return
                            state.loadControl(record, blob)
                            message = "Loaded saved ControlNet reference."
                            dialog.close()
                            render()
                            emit()
                        } catch (error) {
                            if (token === generation && dialog.open) { feedback.textContent = error.message; item.disabled = false }
                        }
                    })
                    if (typeof record.blobUrl === "string") {
                        try {
                            const url = new URL(record.blobUrl, location.href)
                            if (url.origin === location.origin) item.prepend(el("img", "", {src: url.href, alt: "", loading: "lazy"}))
                        } catch (_) { /* malformed thumbnail path */ }
                    }
                    tiles.append(item)
                }
                folder.append(tiles)
                list.append(folder)
            }
        } catch (error) {
            if (dialog.open) feedback.textContent = error.message
        }
    }
    document.addEventListener("ed:experimental-advanced-mode", event => {
        advancedMode = event.detail?.mode
        if (advancedMode !== editKind && state.snapshot().operation === editKind) finish()
        else render()
    })
    document.addEventListener("ed:experimental-owner-changed", () => {
        editCapabilityTicket++
        clearEditRequest()
        editDraft = {instruction: "", model: "", parameters: {}, gear: false}
        editCapabilities = null
        editArchive = []

        generation++
        pending = false
        inventory?.close()
        state.clear()
        message = ""
        render()
        emit()
    })
    document.addEventListener("refreshModels", () => {
        const {operation, result} = state.snapshot()
        if (!pending && !result && ["wd", "upscale"].includes(operation)) render()
    })
    window.EDExperimentalImage = Object.freeze({load, getInput: () => {
        const {loaded, source, activeControl, preprocessor} = state.snapshot()
        return loaded ? {...loaded, source, controlNet: activeControl, preprocessor} : null
    }})
    render()
})()
