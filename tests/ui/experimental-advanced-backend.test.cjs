const assert = require("node:assert/strict")
const test = require("node:test")
const create = require("../../ui/media/js/experimental-advanced-backend.js")
const json = (status,result) => ({ok:status>=200 && status<300,status,json:async()=>result})

test("unsigned, unavailable, and malformed capabilities fail closed", async () => {
    for (const response of [json(401,{}),json(403,{}),json(404,{}), json(200,{available:true}),json(200,{available:true,models:[{}]})]) {
        const api = create(async()=>response)
        assert.equal((await api.capabilities("text")).available,false)
    }
    const api = create(async()=>json(200,{available:false,reason:"No verified model",models:[]}))
    assert.equal((await api.capabilities("image")).reason,"No verified model")
    await assert.rejects(api.image(),/No verified/)
})

test("capability read and text edit forward exactly the requested data and abort signal", async () => {
    const requests = []
    const model = {id:"verified.gguf",label:"Verified",parameters:[]}
    const signal = new AbortController().signal
    const api = create(async (url,options) => {
        requests.push([url,options])
        return json(200,url.endsWith("/text") && options.method==="POST" ?
            {text:"Changed text"} : {available:true,models:[model]})
    })
    assert.deepEqual(await api.capabilities("text",{signal}),{available:true,models:[model]})
    assert.equal(requests[0][1].signal,signal)
    assert.deepEqual(await api.text({text:"Input",instruction:"Edit text",model:model.id,parameters:{temperature:0},signal}),
        {text:"Changed text"})
    assert.equal(requests[1][0],"/advanced-editor/text")
    assert.equal(requests[1][1].signal,signal)
    assert.deepEqual(JSON.parse(requests[1][1].body),{text:"Input",instruction:"Edit text",model:model.id,parameters:{temperature:0}})
    await assert.rejects(api.text({text:"Input",instruction:"  ",model:model.id}), /instruction/)
    assert.equal(requests.length,2)
})

test("worker error and invalid output never produce edited text", async () => {
    const args = {text:"original",instruction:"rewrite",model:"ok"}
    await assert.rejects(create(async()=>json(503,{detail:"Local worker failed"})).text(args),/Local worker failed/)
    await assert.rejects(create(async()=>json(200,{text:"  "})).text(args),/returned no text/)
})
