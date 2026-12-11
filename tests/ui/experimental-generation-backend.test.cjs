const test = require("node:test")
const assert = require("node:assert/strict")
const vm = require("node:vm")
const fs = require("node:fs")
const path = require("node:path")
const filename = path.resolve(__dirname, "../../ui/media/js/experimental-generation-backend.js")
const {capabilities, validate, payloadFor} = require(filename)
const model = (model,...tags) => ({model,tags})
const catalog = [
    model("base","stable-diffusion","sd_v1_base"), model("inpaint","stable-diffusion","sd_xl_inpainting"),
    model("unknown","stable-diffusion","unverified"), model("render/text","language","text"),
    model("mm_sd_v15_v2","motion-module"), model("control_v11p_sd15_canny","controlnet"),
    model("wan","video","wan_t2v_1_3b"),model("Wan2.1_VAE","vae"),model("umt5_xxl_fp16","text-encoder"),
    {...model("unsafe","stable-diffusion","sd_v1_base"),malicious:true},
]
const get = (mode, id) => capabilities(mode,catalog).find(m=>m.id===id)
const reference = (slot,kind,id,input={}) => ({slot, reference:{kind,id}, input:{id,...input},status:"ready"})
const positive = reference("positive","text","text-42",{role:"positive",text:"ball"})
const control = reference("controlnet","controlnet","control-1",{preprocessor:"canny",blob:"control-data"})
const draw = reference("draw","draw","image-5",{blob:"pixels"})
const mask = reference("mask","mask","image-5",{blob:"white-mask"})

test("only supported catalog entries and companions qualify per mode", () => {
    assert.deepEqual(capabilities("image",catalog).map(m=>m.id),["base","inpaint"])
    assert.deepEqual(capabilities("animation",catalog).map(m=>m.id),["base"])
    assert.deepEqual(capabilities("video",catalog).map(m=>m.id),["wan"])
    assert.deepEqual(capabilities("text",catalog),[])
    assert.deepEqual(capabilities("video",catalog.filter(m=>m.tags[0]!=="vae")),[])
    assert.deepEqual(capabilities("animation",catalog.filter(m=>m.tags[0]!=="motion-module")),[])
})
test("unsupported parameters, invalid values, and wrong or deleted references are rejected", () => {
    const image = get("image","base")
    assert.throws(()=>validate(image,{frames:9},[positive]),/Unsupported parameter/)
    assert.throws(()=>validate(image,{width:123},[positive]),/Invalid value/)
    assert.throws(()=>validate(image,{},[]),/non-empty/)
    assert.throws(()=>validate(image,{},[{...positive,status:"missing"}]),/Missing reference/)
    assert.throws(()=>validate(image,{},[{...positive,input:{...positive.input,id:"new"}}]),/identity changed/)
    assert.throws(()=>validate(image,{},[{...positive,input:{...positive.input,role:"negative"}}]),/role/)
    assert.throws(()=>validate(image,{},[positive,draw,reference("source","image","image-6")]),/either/)
})
test("one active compatible ControlNet and proper standard mask composition", async () => {
    const image = get("image","base"), inp = get("image","inpaint")
    assert.throws(()=>validate(image,{},[positive,control,control]),/duplicate/)
    assert.throws(()=>validate(image,{},[positive,{...control,input:{...control.input,preprocessor:"depth"}}]),/Canny/)
    assert.throws(()=>validate(inp,{},[positive]),/requires/)
    assert.throws(()=>validate(inp,{},[positive,draw,reference("mask","mask","image-other")]),/same image/)
    const req = await payloadFor("image",inp,{},[positive,draw,mask],x=>x)
    assert.equal(req.init_image,"pixels")
    assert.equal(req.mask,"white-mask")
    const canny = await payloadFor("image",image,{},[positive,control],x=>x)
    assert.equal(canny.control_image,"control-data")
    assert.equal(canny.control_image_preprocessed,true)
    assert.equal(canny.use_controlnet_model,"control_v11p_sd15_canny")
    assert.equal(canny.temporary_output,true)
})
test("Wan and AnimateDiff use separate companion bindings via the existing video request contract", async () => {
    const wan = get("video","wan"), animation = get("animation","base")
    assert.throws(()=>validate(wan,{frames:24},[positive]),/Invalid value/)
    const w = await payloadFor("video",wan,{frames:9},[positive])
    assert.equal(w.video_frames,9)
    assert.equal(w.use_vae_model,"Wan2.1_VAE")
    assert.deepEqual(w.use_text_encoder_model,["umt5_xxl_fp16"])
    const a = await payloadFor("animation",animation,{},[positive])
    assert.equal(a.motion_module_model,"mm_sd_v15_v2")
    assert.equal("use_vae_model" in a,false)
    assert.equal(a.prompt,"ball")
})
test("browser transport uses real task constructor contract and sends only scoped completion", async () => {
    const emitted = [], submitted = []
    let outcome={status:"succeeded",output:[{data:"image"}]}, owner = "account-a", switchOwner = false
    class RenderTask { constructor(req) { submitted.push(["render",req]) } async enqueue() {
        if (switchOwner) owner = "account-b"
        return outcome
    } }
    class VideoTask extends RenderTask { constructor(req) { super(req); submitted.at(-1)[0]="video" } }
    const window = {SD:{getModels:async()=>({models:catalog}),RenderTask,VideoTask},
        EDExperimentalStorage:{owner:async()=>owner}}
    const document = {dispatchEvent:x=>emitted.push(x),getElementById:()=>({classList:{contains:()=>true}})}
    class CustomEvent { constructor(type,{detail}) { Object.assign(this,{type,detail}) } }
    vm.runInNewContext(fs.readFileSync(filename,"utf8"),{window,document,CustomEvent})
    const api = window.EDExperimentalGenerateBackend
    await api.submit({mode:"image",model:"base",references:[positive]})
    assert.equal(submitted[0][0],"render")
    assert.deepEqual(emitted.map(e=>e.type),["ed:experimental-task-start","ed:experimental-task-success"])
    assert.equal(emitted[0].detail.task,emitted[1].detail.task)
    await api.submit({mode:"animation",model:"base",references:[positive]})
    assert.equal(submitted[1][0],"video")
    await assert.rejects(api.submit({mode:"image",model:"base",references:[positive,control]}),/changed/)
    outcome={status:"failed",detail:"not loaded"}
    await assert.rejects(api.submit({mode:"image",model:"base",references:[positive]}),/not loaded/)
    assert.equal(emitted.filter(e=>e.type.endsWith("success")).length,2)
    outcome={status:"succeeded",output:[{data:"image"}]}
    switchOwner=true
    await api.submit({mode:"image",model:"base",references:[positive]})
    assert.equal(emitted.filter(e=>e.type.endsWith("success")).length,2)
})

test("sampling optimizations are opt-in and capability-, architecture-, and CFG-gated", async () => {
    const opts = {tome_ratio:0.2, negative_guidance_min_sigma:0.8}
    const native = {tome_ratio:true,negative_guidance_min_sigma:true}
    const sd1 = capabilities("image",catalog,native).find(m=>m.id==="base")
    const animation = capabilities("animation",catalog,native)[0]
    const wan = capabilities("video",catalog,native)[0]
    const {optimizationCapabilities, validateOptimizations} = require(filename)
    for (const [mode, selected] of [["image",sd1],["animation",animation]]) {
        const caps = optimizationCapabilities(mode,selected)
        assert.equal(caps.tome_ratio.available,true)
        assert.equal(caps.tome_ratio.max,.5)
        assert.equal(caps.negative_guidance_min_sigma.available,true)
        assert.equal("max" in caps.negative_guidance_min_sigma,false)
        const payload = await payloadFor(mode,selected,{},[positive],undefined,opts)
        assert.equal(payload.tome_ratio,.2)
        assert.equal(payload.negative_guidance_min_sigma,.8)
        const disabled = await payloadFor(mode,selected,{},[positive],undefined,{tome_ratio:0,negative_guidance_min_sigma:0})
        assert.equal("tome_ratio" in disabled,false)
        assert.equal("negative_guidance_min_sigma" in disabled,false)
    }
    for (const value of [-0.01,0.51,NaN,Infinity,"0.1",true]) {
        assert.throws(()=>validateOptimizations("image",sd1,{cfg:7},{tome_ratio:value}),/Invalid/)
    }
    for (const value of [-1,NaN,Infinity,"0.1",true,Number.MAX_VALUE]) {
        assert.throws(()=>validateOptimizations("image",sd1,{cfg:7},{negative_guidance_min_sigma:value}),/Invalid/)
    }
    assert.equal(validateOptimizations("image",sd1,{cfg:7},{negative_guidance_min_sigma:20}).negative_guidance_min_sigma,20)
    assert.throws(()=>validateOptimizations("image",sd1,{cfg:1},opts),/guidance greater than 1/)
    assert.throws(()=>validateOptimizations("image",get("image","base"),{cfg:7},opts),/does not advertise/)
    assert.throws(()=>validateOptimizations("video",wan,{cfg:7},opts),/UNet/)
    assert.throws(()=>validateOptimizations("image",sd1,{cfg:7},{arbitrary:1}),/Unsupported sampling optimization/)
})

test("transport checks the currently running binary before forwarding optimization flags", async () => {
    let advertised = true
    const submissions = []
    class RenderTask {
        constructor(req) { submissions.push(req) }
        async enqueue() { return {status:"succeeded",output:[{data:"image"}]} }
    }
    const window = {SD:{getModels:async()=>({models:catalog}),RenderTask},
        EDExperimentalStorage:{owner:async()=>"A"}}
    const document = {dispatchEvent(){},getElementById:()=>({classList:{contains:()=>true}})}
    const fetch = async (resource, options) => {
        assert.equal(resource,"/get/sampling_optimizations")
        assert.equal(options.cache,"no-store")
        return {ok:advertised,json:async()=>({sampling_optimizations:{tome_ratio:true,negative_guidance_min_sigma:true}})}
    }
    vm.runInNewContext(fs.readFileSync(filename,"utf8"),{window,document,fetch,CustomEvent:class {}})
    const api = window.EDExperimentalGenerateBackend
    const request={mode:"image",model:"base",references:[positive],optimizations:{tome_ratio:.2,negative_guidance_min_sigma:1}}
    await api.submit(request)
    assert.equal(submissions[0].tome_ratio,.2)
    assert.equal(submissions[0].negative_guidance_min_sigma,1)
    advertised=false
    await assert.rejects(api.submit(request),/running native backend does not advertise/)
    assert.equal(submissions.length,1)
})
