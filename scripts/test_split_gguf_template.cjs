const test = require("node:test")
const assert = require("node:assert/strict")
const {capabilities,payloadFor} = require("../ui/media/js/experimental-generation-backend.js")
const split = {model:"split",tags:["stable-diffusion","sd_v1_base","sd15_unet_gguf"]}
const full = {model:"full",tags:["stable-diffusion","sd_v1_base"]}
const vae = {model:"vae-ft-mse-840000-ema-pruned",tags:["vae","sd15_external_vae"]}
const clip = {model:"clip_l",tags:["text-encoder","sd15_clip_l"]}
const alternate = {model:"alternate",tags:["text-encoder","sd15_clip_l"]}
const prompt = [{slot:"positive",reference:{kind:"text",id:"p"},input:{id:"p",role:"positive",text:"test"}}]

test("split choices default independently and keep full checkpoints unchanged",async()=>{
    assert.deepEqual(capabilities("image",[split,full,vae]).map(x=>x.id),["full"])
    const entries = [split,full,vae,clip,alternate]
    const models = capabilities("image",entries)
    const model = models.find(x=>x.id==="split")
    assert.equal(model.fields.find(x=>x.id==="encoder").default,"Unspecified")
    assert.equal(models.find(x=>x.id==="full").fields.some(x=>x.id==="vae"),false)
    const request = await payloadFor("image",model,{encoder:"alternate"},prompt)
    assert.equal(request.use_vae_model,undefined)
    assert.deepEqual(request.use_text_encoder_model,["alternate"])
    const omitted = await payloadFor("image",model,{},prompt)
    assert.equal(omitted.use_vae_model,undefined)
    assert.equal(omitted.use_text_encoder_model,undefined)
    assert.deepEqual(capabilities("animation",[...entries,{model:"mm_sd_v15_v2",tags:["motion-module"]}]).map(x=>x.id),["full"])
})
