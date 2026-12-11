;(() => {
    "use strict"
    const layouts = Object.freeze({
        image: Object.freeze(["Model","Input References","Dimensions","Sampling","Parameters","Output"]),
        video: Object.freeze(["Model","Input References","Dimensions","Temporal Parameters","Sampling","Output"]),
        animation: Object.freeze(["Model","Input References","Sequence Parameters","Sampling","Output"]),
        text: Object.freeze(["Model","Input References","Generation Parameters","Output"]),
    })
    const slotKinds = new Set(["text","image","draw","mask","advanced","controlnet"])
    const fieldTypes = new Set(["number","integer","select","boolean","checkbox"])
    const idPattern = /^[A-Za-z0-9:_-]{1,180}$/
    const isSelectValue = (field, value) => (field.options || []).some(option => Object.is(option.value,value))
    function supported(field, value) {
        if (field.type === "select") return isSelectValue(field,value)
        if (field.type === "boolean" || field.type === "checkbox") return typeof value === "boolean"
        if (typeof value !== "number" || !Number.isFinite(value)) return false
        if (field.type === "integer" && !Number.isInteger(value)) return false
        if ((field.min != null && value < field.min) || (field.max != null && value > field.max)) return false
        if (Number.isFinite(field.step) && field.step > 0) {
            const scaled = (value - (field.min ?? 0)) / field.step
            if (Math.abs(scaled - Math.round(scaled)) > 1e-8 * Math.max(1,Math.abs(scaled))) return false
        }
        return true
    }
    function normalizedModel(mode, model) {
        if (!Object.hasOwn(layouts,mode) || typeof model?.id !== "string" || !model.id ||
            (Array.isArray(model.modes) && !model.modes.includes(mode))) return null
        const fields = Array.isArray(model.fields) ? model.fields : []
        const slots = Array.isArray(model.slots) ? model.slots : []
        // Refuse a malformed contract rather than posting with silently dropped required fields.
        if (fields.some(field => !idPattern.test(field?.id || "") || !fieldTypes.has(field.type) ||
                !layouts[mode].includes(field.section) || field.section === "Input References" ||
                (field.type === "select" && (!Array.isArray(field.options) || !field.options.length))) ||
            slots.some(slot => !idPattern.test(slot?.id || "") || !slotKinds.has(slot.kind)) ||
            new Set(fields.map(field => field.id)).size !== fields.length ||
            new Set(slots.map(slot => slot.id)).size !== slots.length ||
            slots.filter(slot => slot.kind === "controlnet").length > 1) return null
        return {...model, fields, slots}
    }
    function reconcile(fields, saved, previous) {
        return Object.fromEntries(fields.map(field => {
            const own = saved?.get(field.id)
            const prior = previous?.get(field.id)
            if (own?.type === field.type && supported(field,own.value)) return [field.id,own.value]
            if (prior?.type === field.type && prior.section === field.section && supported(field,prior.value)) return [field.id,prior.value]
            return [field.id,field.default]
        }))
    }
    function validate(model, parameters, refs) {
        if (!model) return "Choose a compatible model."
        for (const field of model.fields) {
            if (parameters[field.id] === undefined && !field.required && field.default === undefined) continue
            if (!supported(field, parameters[field.id])) return "Invalid setting: " + (field.label || field.id)
        }
        if (Object.keys(parameters).some(id => !model.fields.some(field=>field.id===id))) return "An unsupported setting was supplied."
        for (const slot of model.slots) {
            const record = refs.find(ref => ref.slot === slot.id)
            if (!record && !slot.required) continue
            if (!record) return "Choose " + (slot.label || slot.id) + "."
            if (record.status !== "ready" || !record.input) return "Missing input: " + (slot.label || slot.id)
            if (record.reference.kind !== slot.kind || (slot.role && record.input.role !== slot.role)) {
                return "Incompatible input: " + (slot.label || slot.id)
            }
            if (slot.kind === "text" && !record.input.text?.trim() && (slot.required || slot.allowEmpty === false)) {
                return "The selected " + (slot.label || slot.id) + " is empty."
            }
        }
        return null
    }
    if (typeof module === "object" && module.exports) {
        module.exports = {layouts, normalizedModel, reconcile, supported, validate}
        return
    }
    const mount = document.getElementById("experimental-generate-drawer")
    if (!mount) return
    const wrapper = mount.closest(".tab-content")
    const shell = document.getElementById("container")
    const states = new Map(Object.keys(layouts).map(mode => [mode,{modelId:"", settings:new Map(), collapsed:new Set()}]))
    let mode, models = [], catalogState = "idle", operation = "", lastError = "", pending = false
    let requestNumber = 0, workspaceVersion = 0, modelSelect, referenceZone, submit, feedback, parameterValues, renderedModel
    const boxes = new Map()
    const safeError = error => error instanceof Error ? error.message : String(error || "The backend did not complete the request.")
    const modeNow = () => window.EasyDiffusionWorkflow?.getContext()?.mode || "image"
    const backend = () => window.EDExperimentalGenerateBackend
    const refs = () => window.EDExperimentalGenerate
    const active = () => (!shell || shell.classList.contains("experimental-sidebar-enabled")) &&
        (!wrapper || wrapper.classList.contains("active"))
    function el(tag, text = "", attrs = {}) {
        const node = document.createElement(tag)
        if (text) node.textContent = text
        for (const [name,value] of Object.entries(attrs)) node.setAttribute(name,value)
        return node
    }
    function option(select, id, label) {
        select.add(new Option(label,id))
    }
    function fieldWrap(where, label, control) {
        const row = el("label", "", {class:"experimental-generate-field"})
        row.append(el("span",label),control)
        where.append(row)
    }
    const choiceLabel = mode => mode[0].toUpperCase() + mode.slice(1)
    function section(name, record) {
        const node = el("details", "", {"data-generate-section":name, class:"experimental-generate-section panel-box"})
        node.open = !record.collapsed.has(name)
        node.append(el("summary",name,{class:"experimental-generate-section-handle"}))
        node.addEventListener("toggle",()=>{
            if (!mount.contains(node)) return
            if (node.open) record.collapsed.delete(name)
            else record.collapsed.add(name)
        })
        const body=el("div","",{class:"experimental-generate-section-body"})
        node.append(body)
        boxes.set(name,body)
        return node
    }
    function render() {
        mount.replaceChildren()
        boxes.clear()
        const record=states.get(mode)
        const priorModel = renderedModel
        const priorSettings = priorModel && record.settings.get(priorModel.id)
        renderedModel=models.find(model=>model.id===record.modelId) || null
        const model = renderedModel
        const form=el("form","",{class:"experimental-generate-form","aria-label":choiceLabel(mode)+" generation"})
        form.append(el("h2",choiceLabel(mode)+" generation"))
        for (const name of layouts[mode]) form.append(section(name,record))
        mount.append(form)

        modelSelect = el("select","",{"data-generate-model":"","aria-label":"Compatible model"})
        option(modelSelect, "", catalogState==="loading" ? "Checking installed models…" : "Choose a compatible model")
        for (const item of models) option(modelSelect,item.id,item.label || item.id)
        modelSelect.value=model?.id || ""
        modelSelect.disabled=catalogState==="loading" || !models.length
        fieldWrap(boxes.get("Model"),"Compatible model",modelSelect)
        modelSelect.addEventListener("change",()=>{
            record.modelId=modelSelect.value
            operation=""; lastError=""
            render()
            modelSelect.focus()
        })
        if (model?.description) boxes.get("Model").append(el("p",model.description))
        if (catalogState==="error") boxes.get("Model").append(el("p",lastError || "The model catalog is unavailable."))
        else if (catalogState==="ready" && !models.length) boxes.get("Model").append(el("p",
            backend()?.unavailableReason?.(mode) || (mode==="text" ? "This backend does not expose a verified text generation route." : "No verified "+choiceLabel(mode)+" generation route is available for the installed catalog.")))
        if (catalogState!=="loading") {
            const refresh=el("button","Refresh models",{type:"button"})
            refresh.addEventListener("click",()=>refreshCatalog(true))
            boxes.get("Model").append(refresh)
        }

        parameterValues=model ? reconcile(model.fields,record.settings.get(model.id),priorSettings) : {}
        if (model && !record.settings.has(model.id)) record.settings.set(model.id,new Map())
        if (model) for (const field of model.fields) {
            const value=parameterValues[field.id]
            if (value !== undefined) writeSetting(record,model,field,value)
            let control
            if (field.type==="select") {
                control=el("select")
                if (value===undefined) option(control,"","Choose a value")
                field.options.forEach((entry,i)=>option(control,String(i),entry.label ?? String(entry.value)))
                const index=field.options.findIndex(entry=>Object.is(entry.value,value))
                control.value=index<0?"":String(index)
            } else {
                control=el("input","",{type:field.type==="boolean" || field.type==="checkbox"?"checkbox":"number"})
                if (control.type==="checkbox") control.checked=value===true
                else {
                    for (const property of ["min","max","step"])
                        if (field[property] != null) control.setAttribute(property,field[property])
                    if (field.type==="integer" && field.step==null) control.step=1
                    if (field.type==="number" && field.step==null) control.step="any"
                    if (value!==undefined) control.value=value
                }
            }
            control.dataset.generateParameter=field.id
            if (field.required) control.setAttribute("aria-required","true")
            const read=()=> {
                const chosen=field.type==="select" ? (control.value==="" ? undefined : field.options[+control.value]?.value) :
                    control.type==="checkbox" ? control.checked : (control.value==="" ? undefined : control.valueAsNumber)
                parameterValues[field.id]=chosen
                if (supported(field,chosen)) writeSetting(record,model,field,chosen)
                operation=""; lastError=""
                updateStatus()
            }
            control.addEventListener("change",read)
            control.addEventListener("input",read)
            fieldWrap(boxes.get(field.section),field.label || field.id,control)
        }

        for (const sectionName of layouts[mode].filter(name=>!["Model","Input References","Output"].includes(name))) {
            const body=boxes.get(sectionName)
            if (!body.children.length) body.append(el("p",model ? "No settings exposed for this model." : "Choose a model to see its supported settings."))
        }
        referenceZone=boxes.get("Input References")
        const output=boxes.get("Output")
        if (!output.childElementCount) output.append(el("p","No additional output settings are available."))
        // Keep the primary action reachable even when Output settings are folded away.
        const footer=el("div","",{class:"experimental-generate-actions panel-box"})
        submit=el("button", "Generate "+choiceLabel(mode), {type:"submit","data-generate-submit":""})
        feedback=el("p", "", {role:"status","aria-live":"polite",class:"experimental-generate-status"})
        footer.append(submit,feedback)
        form.append(footer)
        form.addEventListener("submit",send)
        renderReferences()
    }
    function writeSetting(record, model, field, value) {
        record.settings.get(model.id).set(field.id,{type:field.type,section:field.section,value})
    }
    function refsNow() {
        const known = refs()?.inspect(mode) || []
        return renderedModel ? known.filter(entry=>renderedModel.slots.some(slot=>slot.id===entry.slot)) : []
    }
    function renderReferences() {
        if (!referenceZone) return
        const focused = referenceZone.contains(document.activeElement) ? document.activeElement.dataset.generateReference : null
        referenceZone.replaceChildren()
        const model=renderedModel
        if (!model || !model.slots.length) {
            referenceZone.append(el("p",model?"This model does not expose input reference slots.":"Choose a model to see its input reference slots."))
            updateStatus()
            return
        }
        const known=refsNow()
        for (const slot of model.slots) {
            const existing=known.find(ref=>ref.slot===slot.id)
            const options=refs()?.available(slot.kind,slot.role) || []
            const select=el("select","",{"data-generate-reference":slot.id})
            option(select,"",slot.required?"Choose an input":"Do not use this input")
            for (const input of options) option(select,input.id,input.label || input.name || input.id)
            if(existing && (existing.reference.kind!==slot.kind || !options.some(input=>input.id===existing.reference.id))) {
                option(select,"!missing","Unavailable or incompatible reference ("+existing.reference.id+")")
                select.value="!missing"
            } else if (existing) select.value=existing.reference.id
            select.addEventListener("change",()=>{
                if(select.value==="!missing") return
                operation=""; lastError=""
                refs()?.bind(mode,slot.id,select.value?{kind:slot.kind,id:select.value}:null)
            })
            fieldWrap(referenceZone,(slot.label || slot.id)+(slot.required?" (required)":""),select)
            if (slot.kind==="controlnet" && existing?.status==="ready" && existing.input.preprocessor) {
                referenceZone.append(el("small","Originating preprocessor: "+existing.input.preprocessor))
            }
            if (!options.length) referenceZone.append(el("small","No eligible input prepared for "+(slot.label || slot.id)+"."))
            if (focused===slot.id) select.focus({preventScroll:true})
        }
        updateStatus()
    }
    function problemWith(model, parameters, records) {
        const issue=validate(model,parameters,records)
        if (issue) return issue
        try { backend()?.validate?.(model,parameters,records); return null }
        catch(error) { return safeError(error) }
    }
    let lastOptimizationSchema = ""
    function syncOptimizationControls() {
        const bridge = window.EDTextProcessing
        if (!bridge?.setOptimizationCapabilities) return
        const available = backend()?.optimizationCapabilities?.(
            modeNow(), modeNow() === mode ? renderedModel : null, parameterValues || {}) || {}
        const descriptor = JSON.stringify(available)
        if (descriptor !== lastOptimizationSchema) {
            lastOptimizationSchema = descriptor
            bridge.setOptimizationCapabilities(available)
        }
    }
    const effectiveOptimizations = () => window.EDTextProcessing?.getOptimizations?.() || {}
    function updateStatus() {
        syncOptimizationControls()
        if(!submit || !feedback) return
        const error=problemWith(renderedModel,parameterValues || {},refsNow())
        submit.disabled=pending || modeNow()!==mode || Boolean(error) || typeof backend()?.submit!=="function"
        submit.setAttribute("aria-busy",String(pending))
        feedback.textContent=pending ? operation : catalogState==="loading" ? "Checking model compatibility…" :
            error || lastError || operation || ""
    }
    async function refreshCatalog(force) {
        if (!active()) return
        const next=modeNow()
        if (!layouts[next]) return
        if (next===mode && !force && catalogState!=="idle") return
        const token=++requestNumber
        const oldMode=mode
        mode=next
        models=[]
        if (next!==oldMode) renderedModel=null
        operation="";lastError=""
        catalogState="loading"
        render()
        try {
            if (typeof backend()?.catalog!=="function") throw Error("The generation capability catalog is unavailable.")
            const result=await backend().catalog(next)
            if(token!==requestNumber || modeNow()!==next) return
            if (!Array.isArray(result)) throw Error("The backend returned an invalid model catalog.")
            models=[...new Map(result.map(model=>normalizedModel(next,model)).filter(Boolean).map(model=>[model.id,model])).values()]
            catalogState="ready"
        } catch (error) {
            if (token!==requestNumber || modeNow()!==next) return
            lastError=safeError(error);catalogState="error"
        }
        render()
    }
    async function send(event) {
        event.preventDefault()
        if (pending || !active()) return
        const useMode=mode, model=renderedModel, version=workspaceVersion
        const compactSettings = () => Object.fromEntries(Object.entries(parameterValues).filter(([,value])=>value!==undefined))
        const parameters=compactSettings()
        const optimizations={...effectiveOptimizations()}
        const records=refsNow()
        const problem=problemWith(model,parameters,records)
        if(problem) { lastError=problem; updateStatus(); return }
        pending=true
        operation="Preparing selected inputs…"; lastError="";updateStatus()
        try {
            const materialized=await Promise.all(records.map(record=>refs().materialize(record)))
            const stamp = items => JSON.stringify(items.map(entry =>
                [entry.slot,entry.reference.kind,entry.reference.id,entry.input?.text,entry.status]))
            if(version!==workspaceVersion || modeNow()!==useMode || renderedModel!==model ||
                    JSON.stringify(compactSettings())!==JSON.stringify(parameters) ||
                    JSON.stringify(effectiveOptimizations())!==JSON.stringify(optimizations) || stamp(refsNow())!==stamp(records)) {
                throw Error("The selected output, model, settings or inputs changed before submission.")
            }
            const error=problemWith(model,parameters,materialized)
            if(error) throw Error(error)
            operation="Submitting via the existing backend…";updateStatus()
            await backend().submit({mode:useMode,model:model.id,parameters,references:materialized,optimizations})
            if(version===workspaceVersion && modeNow()===useMode) operation=useMode==="text" ? "Generation completed." : "Generation completed. The result is on the floor."
        } catch(error) {
            if(version===workspaceVersion && modeNow()===useMode) {operation="";lastError=safeError(error)}
        } finally {pending=false;updateStatus()}
    }
    document.addEventListener("ed:workflowchange",()=>{ syncOptimizationControls(); refreshCatalog(false) })
    document.addEventListener("ed:experimental-text-optimizations-changed",updateStatus)
    document.addEventListener("tabClick",()=>refreshCatalog(false))
    for(const event of ["ed:experimental-generate-inputs-changed","ed:experimental-text-inputs-changed","ed:experimental-image-changed","ed:session-images-changed","ed:experimental-edit-layers-changed"]) {
        document.addEventListener(event,()=>{ if(active()) renderReferences() })
    }
    document.addEventListener("ed:experimental-owner-changed",()=>{
        workspaceVersion++;requestNumber++;
        for(const record of states.values()){record.modelId="";record.settings.clear();record.collapsed.clear()}
        catalogState="idle";mode=undefined;renderedModel=null;models=[];operation="";lastError=""
        mount.replaceChildren();referenceZone=null;submit=null;feedback=null
        syncOptimizationControls()
        refreshCatalog(false)
    })
    if (wrapper) new MutationObserver(()=>{if(active()) {refreshCatalog(false);renderReferences()}}).observe(wrapper,{attributes:true,attributeFilter:["class"]})
    refreshCatalog(false)
})()
