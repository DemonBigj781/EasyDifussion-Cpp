;(() => {
    "use strict"
    const roles = Object.freeze(["positive", "negative", "neutral", "edit"])
    let fallbackNamespace = 0
    function randomPrefix() {
        if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID()
        if (globalThis.crypto?.getRandomValues) {
            return Array.from(globalThis.crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16).padStart(8, "0")).join("")
        }
        // Draft IDs are workspace-local, even on a browser without Web Crypto.
        return "session-" + Date.now().toString(36) + "-" + (++fallbackNamespace).toString(36) + "-" + Math.random().toString(36).slice(2)
    }
    const createTextEntries = (prefix = randomPrefix) => {
        const entries = new Map()
        const order = new Map(roles.map(role => [role, []]))
        const namespace = prefix()
        let serial = 0
        function add(role) {
            const ids = order.get(role)
            if (!ids) throw new RangeError("Unknown text drawer")
            const id = namespace + "-" + (++serial)
            entries.set(id, {id, role, text: ""})
            ids.push(id)
            return id
        }
        const belongs = (role, id) => entries.get(id)?.role === role && order.has(role)
        function update(role, id, text) {
            if (!belongs(role, id) || typeof text !== "string") return false
            entries.get(id).text = text
            return true
        }
        function remove(role, id) {
            if (!belongs(role, id)) return false
            const ids = order.get(role)
            ids.splice(ids.indexOf(id), 1)
            entries.delete(id)
            return true
        }
        function move(role, id, target, side) {
            if (id === target || !belongs(role, id) || !belongs(role, target) ||
                !["before", "after"].includes(side)) return false
            const ids = order.get(role)
            ids.splice(ids.indexOf(id), 1)
            ids.splice(ids.indexOf(target) + (side === "after" ? 1 : 0), 0, id)
            return true
        }
        const get = id => entries.has(id) ? {...entries.get(id)} : null
        const list = role => (order.get(role) || []).map(id => ({id, text: entries.get(id).text}))
        const snapshot = (role, selection) => {
            const selected = new Set(selection)
            return list(role).filter(({id}) => selected.has(id)).map(({text}) => text)
        }
        function insert(role, values, operation) {
            const ids = order.get(role)
            if (!ids || !["prepend", "append", "overwrite"].includes(operation) ||
                !Array.isArray(values) || !values.length || Array.from(values).some(value => typeof value !== "string")) {
                throw new RangeError("Invalid text import")
            }
            const previous = [...ids]
            const inserted = values.map(text => {
                const id = add(role)
                update(role, id, text)
                return id
            })
            if (operation === "overwrite") {
                for (const id of previous) entries.delete(id)
                order.set(role, inserted)
            } else if (operation === "prepend") {
                order.set(role, [...inserted, ...previous])
            }
            return [...inserted]
        }
        return Object.freeze({add, update, remove, move, get, list, snapshot, insert})
    }
    const api = Object.freeze({roles, createTextEntries})
    if (typeof module === "object" && module.exports) module.exports = api
    else globalThis.EDExperimentalTextEntries = api
})()
