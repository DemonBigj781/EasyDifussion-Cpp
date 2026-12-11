;(function () {
    "use strict"

    const controller = window.controlNetModeController
    const panel = document.getElementById("sdkit3-controlnet-panel")
    if (!controller || !panel || document.getElementById("tab-advanced-controls")) return

    const schemas = {
        controlnet: {name:"ControlNet", catalog:"controlnet"},
        uni: {name:"Uni-ControlNet", catalog:"uni-controlnet", family:"v1"},
        union: {name:"ControlNet Union", catalog:"controlnet-union", family:"xl"},
        lllite: {name:"ControlNet-LLLite", catalog:"controlnet-lllite"},
        ip_adapter: {name:"IP-Adapter", catalog:"ip-adapter", range:true},
        latent_interposer: {name:"ControlV Interpose"},
    }
    const families = {v1:"SD 1.x", xl:"SDXL", v3:"SD3", fx:"FLUX", anima:"Anima"}
    const labelFor = family => families[family] || "Unknown"
    const data = type => typeof modelsDB === "object" && modelsDB ? modelsDB[type] || {} : {}
    const checkpoint = document.getElementById("stable_diffusion_model")
    function modelFamily(name, tags = []) {
        const text = [name, ...tags].join(" ").toLowerCase()
        if (/(^|[^a-z])anima/.test(text)) return "anima"
        if (/flux/.test(text)) return "fx"
        if (/sd_xl|sdxl|playground_v2_5/.test(text)) return "xl"
        if (/sd_v3|sd3/.test(text)) return "v3"
        if (/sd_v1|sd15|sd1[._-][x5]/.test(text)) return "v1"
        return ""
    }
    function vaeFamily(name) {
        return (data("vae")[name]?.tags || []).find(tag => /^vae_(v1|xl|v3|fx|anima)$/.test(tag))?.slice(4) || ""
    }

    const queue = []
    let nextId = 0
    const el = (tag, text, className) => {
        const node = document.createElement(tag)
        if (text !== undefined) node.textContent = text
        if (className) node.className = className
        return node
    }
    const button = (title, listener) => {
        const node = el("button", title)
        node.type = "button"
        node.addEventListener("click", listener)
        return node
    }
    const option = (label, value) => new Option(label, value)
    const field = (text, control) => {
        const label = el("label", undefined, "control-flow-field")
        label.append(el("span", text), control)
        return label
    }

    const root = el("section", undefined, "advanced-control-flow")
    root.append(el("h2", "Advanced Control Order"),
        el("p", "Preview only. Plan the order here; no changes are sent to generation. Choose another ControlNet mode to render.", "control-flow-banner"))

    const stages = el("ol", undefined, "control-flow-stages")
    stages.setAttribute("aria-label", "Pipeline stages")
    const stage = (title, note) => {
        const item = el("li")
        item.append(el("strong", title))
        const info = el("small", note)
        item.append(info)
        stages.append(item)
        return info
    }
    const encode = stage("1. Encode VAE", "Inputs are encoded if needed.")
    stage("2. Initial interpose", "Automatic if the first step requires a different latent format.")
    const ordered = stage("3. Ordered controls", "No controls added.")
    const compatibility = stage("4. Sampler compatibility", "Automatic; not part of the editable queue.")
    const sampling = stage("5. KSampler", "Uses the generation model’s native format.")
    stage("6. Final interpose", "Automatic if the decode VAE requires a different format.")
    stage("7. Decode VAE", "Decodes the output to an image.")
    root.append(stages)

    const planner = el("section", undefined, "panel-box control-flow-planner")
    const heading = el("h3", "Control queue")
    heading.id = "control-flow-queue-title"
    planner.setAttribute("aria-labelledby", heading.id)
    const initial = el("select")
    initial.id = "control-flow-initial"
    initial.append(option("Auto (generation model)", ""))
    for (const [key, name] of Object.entries(families)) initial.append(option(name, key))
    initial.addEventListener("change", render)
    const type = el("select")
    type.id = "control-flow-type"
    for (const [key, schema] of Object.entries(schemas)) type.append(option(schema.name, key))
    const add = button("Add step", () => {
        const item = {id:++nextId, kind:type.value, enabled:true, strength:1, start:0, end:1}
        queue.push(item)
        render()
        list.querySelector('[data-step-id="' + item.id + '"] select')?.focus()
    })
    const actions = el("div", undefined, "control-flow-add")
    actions.append(field("Starting latent format (preview)", initial), field("Step type", type), add)
    const list = el("ol", undefined, "control-flow-queue")
    const empty = el("p", "No steps yet. Choose a step type and add it here.")
    const status = el("p", undefined, "control-flow-status")
    status.setAttribute("role", "status")
    planner.append(heading, actions, empty, list, status)
    root.append(planner)

    function catalogSelect(item, candidates, property, placeholder) {
        const select = el("select")
        select.append(option(placeholder, ""))
        const names = new Set()
        for (const [value, label] of candidates) {
            names.add(value)
            select.append(option(label, value))
        }
        if (item[property] && !names.has(item[property]))
            select.append(option(item[property] + " (unverified or incompatible)", item[property]))
        select.value = item[property] || ""
        select.addEventListener("change", () => {
            item[property] = select.value
            render()
            list.querySelector('[data-step-id="' + item.id + '"] select')?.focus()
        })
        return {select, names}
    }
    function numeric(item, key, label, max) {
        const input = el("input")
        input.type = "number"
        input.step = "0.05"
        input.min = "0"
        if (max !== undefined) input.max = String(max)
        input.value = item[key]
        input.addEventListener("change", () => {
            if (input.value !== "" && input.checkValidity()) item[key] = input.valueAsNumber
        })
        return field(label, input)
    }

    function render() {
        list.replaceChildren()
        empty.hidden = queue.length > 0
        const model = checkpoint?.dataset.path || ""
        const sampler = modelFamily(model, data("stable-diffusion")[model]?.tags || [])
        const start = initial.value || sampler
        let family = start, unresolved = 0, enabledCount = 0
        queue.forEach((item, index) => {
            const schema = schemas[item.kind], incoming = family
            const step = el("li", undefined, "control-flow-step")
            step.dataset.stepId = item.id
            const title = el("h4", (index + 1) + ". " + schema.name)
            const header = el("div", undefined, "control-flow-step-header")
            const checkbox = el("input")
            checkbox.type = "checkbox"
            checkbox.checked = item.enabled
            checkbox.addEventListener("change", () => {
                item.enabled = checkbox.checked
                render()
                list.querySelector('[data-step-id="' + item.id + '"] input[type=checkbox]')?.focus()
            })
            header.append(title, field("Enabled", checkbox))
            const controls = el("div", undefined, "control-flow-fields")
            let message, ok
            if (item.kind === "latent_interposer") {
                const options = Object.keys(data("vae")).filter(vaeFamily).map(name => [name, name + " (" + labelFor(vaeFamily(name)) + ")"])
                const {select} = catalogSelect(item, options, "model", options.length ? "Choose target VAE" : "No classified VAEs")
                const target = vaeFamily(item.model)
                const matches = target && incoming ? Object.keys(data("latent-interposer"))
                    .filter(name => name.toLowerCase().includes(incoming + "-to-" + target)) : []
                ok = !!incoming && !!target && (incoming === target || matches.length === 1)
                const action = !target ? "Choose a classified VAE." : !incoming ? "Input format is unknown." :
                    incoming === target ? "No format change needed." : matches.length === 1 ? "Matching interposer: " + matches[0] :
                    matches.length > 1 ? "More than one matching interposer." : "No matching interposer in the catalog."
                message = labelFor(incoming) + " → " + labelFor(target) + ". " + action
                controls.append(field("Control VAE (target format)", select))
                if (item.enabled) family = target
            } else {
                const models = data(schema.catalog)
                const candidates = Object.entries(models).filter(([name, meta]) =>
                    incoming && (schema.family || modelFamily(name, meta.tags || [])) === incoming)
                    .map(([name]) => [name, name])
                const {select, names} = catalogSelect(item, candidates, "model", candidates.length ? "Choose a model" : "No matching catalog models")
                controls.append(field("Control model", select), numeric(item, "strength", "Strength"))
                if (schema.range) controls.append(numeric(item, "start", "Start", 1), numeric(item, "end", "End", 1))
                const file = el("input")
                file.type = "file"
                file.accept = "image/*"
                file.addEventListener("change", () => {
                    item.image = file.files[0] || null
                    filename.textContent = item.image?.name || "No source image picked."
                })
                const filename = el("small", item.image?.name || "No source image picked.")
                const image = field("Source image (optional)", file)
                image.append(filename)
                controls.append(image)
                ok = names.has(item.model)
                message = "Input format: " + labelFor(incoming) + (ok ? "." : ". Choose a matching catalog model.")
            }
            if (item.enabled) {
                enabledCount++
                if (!ok) unresolved++
            }
            step.classList.toggle("control-flow-step-disabled", !item.enabled)
            const reorder = el("div", undefined, "control-flow-reorder")
            for (const [text, by] of [["Move up",-1],["Move down",1],["Remove",0]]) {
                const control = button(text, () => {
                    if (by === 0) queue.splice(index, 1)
                    else [queue[index],queue[index+by]] = [queue[index+by],queue[index]]
                    render()
                    const next = list.children[Math.min(index + by, list.children.length - 1)]
                    ;(next?.querySelector("select") || type).focus()
                })
                control.disabled = by !== 0 && (index + by < 0 || index + by >= queue.length)
                control.setAttribute("aria-label", text + ": " + title.textContent)
                reorder.append(control)
            }
            step.append(header, controls,
                el("p", item.enabled ? message : "Skipped. This step does not change the format.", "control-flow-step-note"), reorder)
            list.append(step)
        })
        encode.textContent = "Preview starting format: " + labelFor(start) + "."
        ordered.textContent = enabledCount ? enabledCount + " enabled " + (enabledCount === 1 ? "step." : "steps.") : "No enabled steps."
        compatibility.textContent = !family || !sampler ? "Format cannot be determined yet." :
            family === sampler ? "No conversion planned." : labelFor(family) + " → " + labelFor(sampler) + " if a compatible interposer is available."
        sampling.textContent = sampler ? "Native format: " + labelFor(sampler) + "." : "Choose a recognized generation model."
        status.textContent = (!queue.length ? "The queue is empty." : unresolved ?
            unresolved + (unresolved === 1 ? " enabled step needs" : " enabled steps need") + " review." :
            "Queue layout ready to review.") + " Preview only."
    }

    const openQueue = () => document.getElementById("tab-advanced-controls")?.click()
    const shortcut = el("div")
    shortcut.append(button("Open Advanced Control Queue", openQueue))
    ;(panel.querySelector("#controlnet-unified-content") || panel).append(shortcut)
    controller.register("advanced", shortcut)
    controller.registerValidator("advanced", () => "Advanced Control Order is a preview. Choose another ControlNet mode to render.")
    createTab({id:"advanced-controls",label:"Advanced Control Queue",icon:"sliders",content:root})
    const tab = document.getElementById("tab-advanced-controls")
    if (!tab) return
    function sync() {
        const active = controller.mode === "advanced"
        if (!active && tab.classList.contains("active")) document.getElementById("tab-main")?.click()
        tab.style.display = active ? "" : "none"
        render()
    }
    panel.addEventListener("controlnetModeChanged", sync)
    panel.querySelector("#controlnet_mode")?.addEventListener("change", () => {
        if (controller.mode === "advanced") openQueue()
    })
    document.addEventListener("refreshModels", render)
    checkpoint?.addEventListener("change", render)
    sync()
})()

