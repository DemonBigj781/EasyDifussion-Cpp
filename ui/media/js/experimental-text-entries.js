;(() => {
    "use strict"
    const roles = Object.freeze(["positive", "negative", "neutral", "edit"])
    const createTextEntries = (prefix = () => globalThis.crypto?.randomUUID?.() || "session") => {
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
        return Object.freeze({add, update, remove, move, get, list})
    }
    const api = Object.freeze({roles, createTextEntries})
    if (typeof module === "object" && module.exports) module.exports = api
    else globalThis.EDExperimentalTextEntries = api
})()
