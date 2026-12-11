const test = require('node:test')
const assert = require('node:assert/strict')
const vm = require('node:vm')
const {readFileSync} = require('node:fs')
const path = require('node:path')
const source = readFileSync(path.resolve(__dirname,'../../ui/media/js/engine.js'),'utf8')
function fixture() {
    const calls = {checked:0,wrapped:0,captured:0,received:0,video:0}
    const context = {console, crypto:require('node:crypto').webcrypto, AbortController, TextDecoder,
        GenericEventSource: class {}, debounce: fn => fn,
        window: {
            addEventListener() {},
            AnonymousGallery: {
                async vaultKey() { return 'account-archive-key' },
                async captureEncrypted() { calls.captured++; return true },
            },
            EncryptedRender: {
                enabled() { calls.checked++; return {account:10} },
                key: ()=>'synthetic-request-key',
                async wrap() { calls.wrapped++; return 'archive-envelope' },
                async submit(_params,_key,_signal,wrapped) { calls.envelope=wrapped; return 'generation' },
                async poll() { return '{}' },
                async decrypt() { return 'blob' },
                async asDataURL() { return 'data:image/png;base64,AAAA' },
                async received() { calls.received++ },
            },
        }}
    vm.createContext(context)
    vm.runInContext('function getGlobal(){return globalThis}',context)
    vm.runInContext(source,context)
    const req = {prompt:'p',width:128,height:128,num_inference_steps:2}
    return {SD:context.SD,calls,req}
}
test('experimental video bypasses the image-only encrypted branch, legacy route remains unchanged', () => {
    const {SD,calls,req}=fixture()
    const video=new SD.VideoTask(req,{experimentalFloorOnly:true})
    video.post=()=>{calls.video++; return 'video-request'}
    assert.equal(video.start().next().value,'video-request')
    assert.equal(calls.checked,0)
    const legacyVideo=new SD.VideoTask(req)
    legacyVideo.post=()=>{calls.video++; return 'legacy-video-request'}
    assert.equal(legacyVideo.start().next().value,'legacy-video-request')
    assert.equal(calls.checked,0)
    assert.equal(calls.video,2)
})
test('experimental encrypted image output is delivered without archive wrapping or local gallery capture', async () => {
    const {SD,calls,req}=fixture()
    const image=new SD.RenderTask(req,{experimentalFloorOnly:true})
    const start=image.start()
    const {value:mode}=start.next()
    const {value:job}=start.next(mode)
    const result=await job
    assert.equal(result.status,'succeeded')
    assert.equal(result.output[0].encrypted_local,true)
    assert.equal(calls.received,1)
    assert.equal(calls.envelope,undefined)
    assert.equal(calls.wrapped,0)
    assert.equal(calls.captured,0)
    const legacy=new SD.RenderTask(req)
    legacy.post=()=> 'existing-legacy-image-request'
    assert.equal(legacy.start().next().value,'existing-legacy-image-request')
    assert.equal(calls.checked,1)
    assert.equal(calls.envelope,undefined)
    assert.equal(calls.wrapped,0)
    assert.equal(calls.captured,0)
})
