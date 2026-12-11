;(() => {
    "use strict"
    const fields = {
        width: (value, alignment) => ({id:"width",label:"Width",type:"number",default:value,min:alignment,max:2048,step:alignment,section:"Dimensions"}),
        height: (value, alignment) => ({id:"height",label:"Height",type:"number",default:value,min:alignment,max:2048,step:alignment,section:"Dimensions"}),
        steps: {id:"steps",label:"Steps",type:"number",default:20,min:1,max:200,step:1,section:"Sampling"},
        cfg: {id:"cfg",label:"Guidance scale",type:"number",default:7,min:1,max:20,step:.1,section:"Sampling"},
        strength: {id:"strength",label:"Image denoising strength",type:"number",default:.75,min:0,max:1,step:.05,section:"Parameters"},
        seed: {id:"seed",label:"Seed",type:"number",default:42,min:0,max:2147483647,step:1,section:"Sampling"},
        fps: {id:"fps",label:"Frames per second",type:"number",default:8,min:1,max:60,step:1,section:"Output"},
        format: {id:"format",label:"Image format",type:"select",default:"png",section:"Output",
            options:[{value:"png",label:"PNG"},{value:"jpeg",label:"JPEG"},{value:"webp",label:"WebP"}]},
        weight: {id:"weight",label:"ControlNet strength",type:"number",default:.75,min:0,max:1,step:.05,section:"Parameters"},
    }
    const prompt = {id:"positive",label:"Positive Prompt",kind:"text",role:"positive",required:true}
    const negative = {id:"negative",label:"Negative Prompt",kind:"text",role:"negative"}
    const loaded = {id:"source",label:"Loaded image",kind:"image"}
    const draw = {id:"draw",label:"Composited Draw result",kind:"draw"}
    const mask = {id:"mask",label:"Standard Inpaint mask",kind:"mask"}
    const control = {id:"controlnet",label:"Active ControlNet reference",kind:"controlnet"}
    const validModels = records => records.filter(x => x && x.installed !== false && x.model &&
        Array.isArray(x.tags) && x.tags.length && !x.malicious)
    const base = n => n.split(/[/\\]/).pop()
    const allowedImage = new Set(["sd_v1_base","sd_v1_inpainting","sd_xl_base","sd_xl_inpainting"])
    const unspecified = "Unspecified"
    function componentField(records, id, tag, label, preferred) {
        const options = records.filter(record=>record.tags.includes(tag))
            .map(record=>({value:record.model,label:record.name || record.model}))
        if (!options.length) return null
        const hasDefault = options.some(option=>option.value===preferred)
        if (hasDefault) options.unshift({value:unspecified,label:unspecified})
        return {id,label,section:"Model",type:"select",options,default:hasDefault ? unspecified : undefined,required:true}
    }
    function capabilities(mode, entries, sampling = {}) {
        const records = validModels(entries)
        const controls = records.filter(x => x.tags[0] === "controlnet" && /^control_v11p_sd15_canny$/i.test(base(x.model)))
        const motion = records.filter(x => x.tags[0] === "motion-module" &&
            (x.tags.includes("animatediff_v2") || /^(?:mm_sd_v15_v2|animatediffmotion_v15v2)(?:[_.-]|$)/i.test(base(x.model))))
        const models = new Map()
        for (const catalog of records) {
            const {model, tags} = catalog
            const type = tags[1]
            const split = tags.includes("sd15_unet_gguf")
            const common = {id:model,label:catalog.name || model,
                description:split ? "Split SD 1.5 GGUF · requires VAE and CLIP-L" : type,slots:[prompt,negative],fields:[]}
            if (split && mode !== "image") continue
            if (mode === "image" && tags[0] === "stable-diffusion" && allowedImage.has(type)) {
                const size = type.startsWith("sd_xl") ? 1024 : 512
                const isInpaint = type.endsWith("_inpainting")
                const controlModels = type === "sd_v1_base" ? controls.map(x=>x.model) : []
                const components = split ? [
                    componentField(records,"vae","sd15_external_vae","VAE","vae-ft-mse-840000-ema-pruned"),
                    componentField(records,"encoder","sd15_clip_l","CLIP-L","clip_l"),
                ] : []
                if (components.some(field=>!field)) continue
                models.set(model,{...common,type,engine:"render",inpaint:isInpaint,controlModels,split,
                    slots:[...common.slots,loaded,draw,...(isInpaint ? [mask] : []),...(controlModels.length ? [control] : [])],
                    fields:[...components,fields.width(size,8),fields.height(size,8),fields.steps,fields.cfg,fields.seed,fields.strength,fields.format,
                        ...(controlModels.length ? [{id:"controlModel", label:"Canny ControlNet weights",type:"select",section:"Parameters",
                            default:controlModels[0],options:controlModels.map(value=>({label:value,value}))},fields.weight] : [])]})
            } else if (mode === "animation" && tags[0] === "stable-diffusion" && type === "sd_v1_base" && motion.length) {
                models.set(model,{...common,type,engine:"video",description:"AnimateDiff v2 · GIF",
                    fields:[
                        {...fields.width(256,8),section:"Sequence Parameters"}, {...fields.height(256,8),section:"Sequence Parameters"},
                        {id:"motion",label:"Motion module",type:"select",default:motion[0].model,section:"Sequence Parameters",
                            options:motion.map(x=>({value:x.model,label:x.name||x.model}))},
                        {id:"frames",label:"Frames",type:"number",default:16,min:2,max:32,step:1,section:"Sequence Parameters"},
                        fields.steps,fields.cfg,fields.seed,fields.fps]})
            } else if (mode === "video" && ["video","stable-diffusion"].includes(tags[0]) && /^(wan_t2v_1_3b|wan_t2v_14b)$/.test(type)) {
                const vaes = records.filter(x=>x.tags[0]==="vae" && /wan.*2[._-]?1/i.test(x.model))
                const encoders = records.filter(x=>x.tags[0]==="text-encoder" && /(?:^|[/_-])umt5[_-]?xxl/i.test(x.model))
                if (!vaes.length || !encoders.length) continue
                const selector = (id,label,list) => ({id,label,type:"select",section:"Model",default:list[0].model,
                    options:list.map(x=>({value:x.model,label:x.name||x.model}))})
                models.set(model,{...common,type,engine:"video",description:"Wan native · ordered video frames",
                    fields:[selector("vae","Wan 2.1 video VAE",vaes),selector("encoder","UMT5 XXL text encoder",encoders),fields.width(480,16),
                        fields.height(272,16),{id:"frames",label:"Frames (4n + 1)",type:"number",default:25,min:5,max:129,step:4,section:"Temporal Parameters"},
                        fields.steps,{...fields.cfg,default:5},fields.seed,fields.fps]})
            }
        }
        return [...models.values()].map(model => ({...model, samplingOptimizations: {
            tome_ratio: sampling.tome_ratio === true,
            negative_guidance_min_sigma: sampling.negative_guidance_min_sigma === true,
        }})).sort((a,b)=>a.label.localeCompare(b.label))
    }

    function validate(model, choices, references) {
        const supplied = choices ?? {}
        const parameters = Object.create(null)
        for (const id of Object.keys(supplied)) {
            if (!model.fields.some(field=>field.id===id)) throw Error("Unsupported parameter: " + id)
        }
        for (const field of model.fields) {
            const value = Object.hasOwn(supplied,field.id) ? supplied[field.id] : field.default
            if (field.type==="select") {
                if (!field.options.some(option=>option.value===value)) throw Error("Unsupported value for " + field.label)
            } else if (typeof value!=="number" || !Number.isFinite(value) || value<field.min || value>field.max ||
                       Math.abs((value-field.min)/field.step-Math.round((value-field.min)/field.step))>1e-7) {
                throw Error("Invalid value for " + field.label)
            }
            parameters[field.id] = value
        }
        const bound = new Map()
        for (const item of references ?? []) {
            const slot = model.slots.find(x=>x.id===item.slot)
            if (!slot || bound.has(slot.id)) throw Error("Unsupported or duplicate input reference: " + item.slot)
            if (item.reference?.kind!==slot.kind || !item.reference?.id || !item.input || item.status==="missing") throw Error("Missing reference: " + slot.label)
            if (item.input.id && item.input.id !== item.reference.id) throw Error("Reference identity changed: " + slot.label)
            if (slot.kind==="text" && (item.input.role!==slot.role || typeof item.input.text!=="string")) throw Error("Wrong Text drawer role for " + slot.label)
            bound.set(slot.id,item)
        }
        for (const field of model.slots) {
            if (field.required && !bound.get(field.id)?.input?.text?.trim()) throw Error("Select a non-empty " + field.label + " reference")
        }
        if (bound.has("source") && bound.has("draw")) throw Error("Choose either a loaded image or a composited Draw result")
        if (bound.has("mask") && (!bound.has("draw") || bound.get("draw").reference.id!==bound.get("mask").reference.id)) {
            throw Error("A Standard Inpaint mask must reference the same image as the composited Draw result")
        }
        if (model.inpaint && !bound.has("mask")) throw Error("This inpainting checkpoint requires its image and Standard Inpaint mask")
        if (bound.has("controlnet") && bound.get("controlnet").input.preprocessor !== "canny") throw Error("This model only accepts a prepared Canny reference")
        return {parameters,bound}
    }
    const optimizationFields = Object.freeze({
        tome_ratio: {min:0,max:.5,step:.01},
        negative_guidance_min_sigma: {min:0,step:"any"},
    })
    function optimizationCapabilities(mode, model, parameters = {}) {
        const compatible = (mode === "image" && model?.engine === "render" && allowedImage.has(model.type)) ||
            (mode === "animation" && model?.engine === "video" && model.type === "sd_v1_base")
        const cfg = parameters.cfg ?? model?.fields?.find(field => field.id === "cfg")?.default
        return Object.fromEntries(Object.entries(optimizationFields).map(([id, range]) => {
            const reason = !model ? "Choose a compatible Generate model first." :
                !compatible ? "Requires a native SD 1.5 or SDXL UNet." :
                !model.samplingOptimizations?.[id] ? "The running native backend does not advertise this feature." :
                id === "negative_guidance_min_sigma" && !(Number.isFinite(cfg) && cfg > 1) ?
                "Requires standard classifier-free guidance greater than 1." : ""
            return [id,{...range,available:!reason,...(reason && {reason})}]
        }))
    }
    function validateOptimizations(mode, model, parameters, values) {
        const out = {}
        const caps = optimizationCapabilities(mode,model,parameters)
        for (const [id,value] of Object.entries(values ?? {})) {
            if (!Object.hasOwn(optimizationFields,id)) throw Error("Unsupported sampling optimization: " + id)
            const cap = caps[id]
            if (typeof value !== "number" || !Number.isFinite(value) || value < 0 ||
                !Number.isFinite(Math.fround(value)) || (cap.max != null && value > cap.max)) {
                throw Error("Invalid sampling optimization: " + id)
            }
            if (value > 0) {
                if (!cap.available) throw Error(id + ": " + cap.reason)
                out[id] = value
            }
        }
        return out
    }
    function dataURL(blob) {
        if (!(blob instanceof Blob) || !["image/png","image/jpeg","image/webp"].includes(blob.type) ||
            blob.size < 1 || blob.size > 16 * 1024 * 1024) throw Error("Select a supported image no larger than 16 MiB")
        return new Promise((resolve,reject) => {
            const reader = new FileReader()
            reader.onload = () => resolve(reader.result)
            reader.onerror = () => reject(Error("Could not read the referenced image"))
            reader.readAsDataURL(blob)
        })
    }
    async function payloadFor(mode, model, config, references, encode = dataURL, optimizations = {}) {
        const {parameters:p,bound} = validate(model,config,references)
        const input = id => bound.get(id)?.input
        const result = {
            use_stable_diffusion_model:model.id, prompt:input("positive").text,negative_prompt:input("negative")?.text||"",
            width:p.width,height:p.height,seed:p.seed,num_inference_steps:p.steps,guidance_scale:p.cfg,
            sampler_name:"euler",scheduler_name:"discrete",output_format:p.format||"png",temporary_output:true,
            stream_image_progress:false, ...validateOptimizations(mode,model,p,optimizations),
        }
        if (mode==="image") {
            if (model.split) {
                if (p.vae !== unspecified) result.use_vae_model = p.vae
                if (p.encoder !== unspecified) result.use_text_encoder_model = [p.encoder]
            }
            const source = input("source") || input("draw")
            if (source) { result.init_image = await encode(source.blob || source.image); result.prompt_strength = p.strength }
            if (input("mask")) result.mask = await encode(input("mask").blob || input("mask").mask)
            if (input("controlnet")) {
                result.use_controlnet_model = p.controlModel
                result.control_image_preprocessed = true
                result.control_image = await encode(input("controlnet").blob)
                result.control_alpha = p.weight
            }
        }
        if (model.engine === "video") {
            result.video_frames=p.frames
            result.video_steps=p.steps
            result.fps=p.fps
            result.cache_mode="disabled"
            if (mode==="animation") result.motion_module_model=p.motion
            else {
                result.scheduler_name="simple"
                result.use_vae_model=p.vae
                result.use_text_encoder_model=[p.encoder]
            }
        }
        return result
    }
    const api = {capabilities, validate, payloadFor, optimizationCapabilities, validateOptimizations}
    if (typeof module === "object" && module.exports) { module.exports = api; return }

    async function nativeSamplingCapabilities() {
        try {
            const response = await fetch("/get/sampling_optimizations", {cache:"no-store"})
            if (!response.ok) return {}
            return (await response.json())?.sampling_optimizations || {}
        } catch (_) {
            return {}
        }
    }
    async function actualCatalog(mode) {
        if (mode==="text") return []
        if (!window.SD?.getModels) throw Error("The application model catalog is unavailable")
        // Reuse a previously scanned catalog. If not initialized, ask the same SD API,
        // including the usual malicious-file check; never fall back to fabricated models.
        const catalog = typeof modelsCache !== "undefined" && Array.isArray(modelsCache?.models) &&
            modelsCache["scan_for_malicious"] === true ? modelsCache : await window.SD.getModels(true)
        if (catalog["scan-error"]) throw Error("The model catalog reported an unsafe model")
        return capabilities(mode,catalog.models,["image","animation"].includes(mode) ? await nativeSamplingCapabilities() : {})
    }
    function emit(name, detail) { document.dispatchEvent(new CustomEvent(name,{detail})) }
    async function run(request) {
        const {mode, model:selected, parameters, references, optimizations} = request
        if (mode==="text") throw Error("Local text generation is not available through the recovered inference API")
        const active = () => document.getElementById("container")?.classList.contains("experimental-sidebar-enabled")
        if (!active()) throw Error("Enable the experimental layout first")
        const session = await window.EDExperimentalStorage?.owner()
        const listed = await actualCatalog(mode)
        const model = listed.find(x=>x.id===(selected?.id || selected))
        if (!model) throw Error("The selected model is not installed or supported in this mode")
        const refList = Array.isArray(references) ? references : Object.values(references || {})
        const bound = refList.map(ref => {
            if (ref.reference?.kind !== "controlnet") return ref
            const control = window.EDExperimentalImage?.getInput()?.controlNet
            if (!control || control.id!==ref.reference.id) throw Error("The active ControlNet reference changed")
            return {...ref, input:control}
        })
        const reqBody = await payloadFor(mode,model,parameters,bound,dataURL,optimizations)
        if (!active() || (await window.EDExperimentalStorage?.owner()) !== session) throw Error("The workspace account changed")
        const Task = model.engine==="video" ? window.SD.VideoTask : window.SD.RenderTask
        if (!Task) throw Error("The existing inference task API is unavailable")
        const instance = new Task(reqBody, {experimentalFloorOnly:true})
        const task = {request: true}
        emit("ed:experimental-task-start",{task})
        let detail, completion
        const queued = await instance.enqueue(progress => {
            if (typeof progress?.detail === "string") detail = progress.detail
            if (progress?.update?.status === "succeeded") completion = progress.update
            // The existing task loop may briefly have no state on a fresh poll.
            // Keep following the queued task unless it explicitly reports an error.
            return !detail
        })
        const stepUpdate = queued?.status === "succeeded" ? queued : completion
        if (stepUpdate?.status!=="succeeded" || !stepUpdate.output?.length) {
            throw Error(detail || queued?.detail || "The inference API returned no usable result")
        }
        if (active() && (await window.EDExperimentalStorage?.owner()) === session) {
            emit("ed:experimental-task-success",{task,reqBody,stepUpdate})
        }
        return stepUpdate
    }
    window.EDExperimentalGenerateBackend = Object.freeze({catalog:actualCatalog,submit:run,validate,optimizationCapabilities,validateOptimizations})
})()
