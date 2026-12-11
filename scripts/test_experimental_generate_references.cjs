const test = require('node:test')
const assert = require('node:assert/strict')
const {createInputReferences} = require('../ui/media/js/experimental-generate-references.js')
test('Generate uses explicit live IDs, not position, text concatenation or replacement', () => {
    const values = new Map([['x', {text: 'first'}], ['y', {text: 'second'}]])
    const refs = createInputReferences((_kind, id) => values.get(id))
    refs.bind('image', 'instruction', {kind: 'text', id: 'y'})
    refs.bind('video', 'instruction', {kind: 'text', id: 'x'})
    const prior = refs.inspect('image')[0]
    prior.reference.id = 'x'
    values.delete('x')
    values.set('replacement', {text: 'new'})
    assert.equal(refs.inspect('image')[0].input.text, 'second')
    assert.deepEqual(refs.inspect('video')[0], {slot:'instruction',reference:{kind:'text',id:'x'},input:null,status:'missing'})
    refs.clear()
    assert.deepEqual(refs.inspect('video'), [])
})
