const test = require('node:test')
const assert = require('node:assert/strict')
const {layouts, normalizedModel, reconcile, supported, validate} = require('../ui/media/js/experimental-generate-panel.js')

const width={id:'width',label:'Width',type:'integer',min:8,max:1024,step:8,default:512,section:'Dimensions'}
const choice={id:'vae',label:'VAE',type:'select',options:[{value:'wan-vae'}],default:'wan-vae',section:'Model'}
const positive={id:'positive',label:'Positive Prompt',kind:'text',role:'positive',required:true}
const oneControl={id:'controlnet',kind:'controlnet'}

test('all modes have their exact respective panels; disabled fields do not look supported', () => {
    assert.deepEqual(layouts.image,['Model','Input References','Dimensions','Sampling','Parameters','Output'])
    assert.deepEqual(layouts.video,['Model','Input References','Dimensions','Temporal Parameters','Sampling','Output'])
    assert.deepEqual(layouts.animation,['Model','Input References','Sequence Parameters','Sampling','Output'])
    assert.deepEqual(layouts.text,['Model','Input References','Generation Parameters','Output'])
    assert.equal(normalizedModel('image',{id:'v',modes:['video']}),null)
    assert.equal(normalizedModel('text',{id:'x',fields:[width]}),null)
    assert.equal(normalizedModel('video',{id:'video',fields:[width,choice]}).fields[1].id,'vae')
})
test('carry compatible setting values, discard incompatible ones, restore each model memory', () => {
    const prev=new Map([['width',{type:'integer',section:'Dimensions',value:640}]])
    const bad=new Map([['width',{type:'integer',section:'Dimensions',value:642}]])
    assert.equal(reconcile([width],null,prev).width,640)
    assert.equal(reconcile([{...width,max:512}],null,prev).width,512)
    assert.equal(reconcile([width],bad,null).width,512)
    assert.equal(reconcile([width],new Map([['width',{type:'integer',section:'Dimensions',value:768}]]),prev).width,768)
    assert.equal(supported(width,640),true)
    assert.equal(supported(width,641),false)
    assert.equal(supported(width,Infinity),false)
})
test('deleted, wrong-role and unbound references are explicit validation failures', () => {
    const m=normalizedModel('image',{id:'active',fields:[width],slots:[positive]})
    const ref={slot:'positive',status:'ready',reference:{id:'id',kind:'text'},input:{role:'positive',text:'sample'}}
    assert.match(validate(m,{width:512},[]),/Choose Positive Prompt/)
    assert.match(validate(m,{width:512},[{...ref,status:'missing',input:null}]),/Missing input/)
    assert.match(validate(m,{width:512},[{...ref,input:{role:'negative',text:'bad'}}]),/Incompatible input/)
    assert.match(validate(m,{width:513},[ref]),/Invalid setting/)
    assert.match(validate(m,{width:512,unknown:true},[ref]),/unsupported setting/)
    assert.equal(validate(m,{width:512},[ref]),null)
})
test('two active ControlNet slots invalidate the model contract', () => {
    assert.equal(normalizedModel('image',{id:'x',slots:[oneControl,{...oneControl,id:'otherControl'}]}),null)
})
