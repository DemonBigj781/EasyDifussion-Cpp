;(() => {
    "use strict"
    const modes = new Set(["image", "video", "animation", "text"])
    const kinds = new Set(["text", "image", "draw", "mask", "advanced", "controlnet"])
    const identifier = /^[a-zA-Z0-9:_-]{1,180}$/
    function createInputReferences(getInput, notify = () => {}) {
        const modesBySlot = new Map([...modes].map(mode => [mode, new Map()]))
        function bind(mode, slot, ref) {
            const slots = modesBySlot.get(mode)
            if (!slots || typeof slot !== "string" || !identifier.test(slot) || (ref !== null &&
                    (!ref || !kinds.has(ref.kind) || typeof ref.id !== "string" || !identifier.test(ref.id)))) {
                throw new TypeError("Invalid Generate input reference")
            }
            if (ref === null) slots.delete(slot)
            else slots.set(slot, {kind: ref.kind, id: ref.id})
            notify()
        }
        function inspect(mode) {
            const slots = modesBySlot.get(mode)
            if (!slots) throw new TypeError("Unknown output mode")
            return [...slots].map(([slot, reference]) => {
                const input = getInput(reference.kind, reference.id) ?? null
                return {slot, reference: {...reference}, input, status: input === null ? "missing" : "ready"}
            })
        }
        const clear = () => { for (const slots of modesBySlot.values()) slots.clear(); notify() }
        return Object.freeze({bind, inspect, clear})
    }
    if (typeof module === "object" && module.exports) {
        module.exports = {createInputReferences}
    } else {
        function available(kind, role) {
            if (kind === "text") {
                const roles = role ? [role] : ["positive", "negative", "neutral", "edit"]
                return roles.flatMap(name => (window.EDTextProcessing?.listInputs(name) || []).map((entry, i) =>
                    ({...entry, role: name, label: name + " " + (i+1) + (entry.text.trim() ? " · " + entry.text.trim().slice(0,56) : " · Empty")})))
            }
            const active = window.EDExperimentalImage?.getInput()
            if (kind === "controlnet") return active?.controlNet ? [{
                ...active.controlNet, label: (active.controlNet.name || "ControlNet reference") + " · " + active.controlNet.preprocessor,
            }] : []
            const floor = (window.EDSessionImages?.list() || []).map((item, i) => ({
                ...item, label: "Floor image " + (i+1), fromFloor: true,
            }))
            const floorIds = new Set(floor.map(item => item.id))
            const other = (window.EDExperimentalEditor?.listSources?.() || []).filter(item => !floorIds.has(item.id))
                .map((item,i) => ({...item, label: "Edited image " + (i+1), fromFloor: true}))
            const sources = [...new Map([
                ...(active ? [[active.id, {...active, label: active.name || "Loaded image"}]] : []),
                ...(active?.source && active.source.id !== active.id ? [[active.source.id, {
                    ...active.source, label: active.source.name + " · source",
                }]] : []),
                ...[...floor,...other].filter(item => item.id !== active?.id && item.id !== active?.source?.id).map(item => [item.id, item]),
            ]).values()]
            if (kind === "image") return sources
            return sources.filter(item => window.EDExperimentalEditor?.hasLayer?.(item.id, kind) === true ||
                (kind === "draw" && window.EDExperimentalEditor?.hasLayer?.(item.id, "mask") === true))
                .map(item => ({...item, label:item.label + " · " +
                    ({draw:"composited image",mask:"Standard Inpaint mask",advanced:"Advanced Inpaint overlay"}[kind] || "editing layer")}))
        }

        const lookup = (kind, id) => kind === "text" ? window.EDTextProcessing?.getInput(id) :
            available(kind).find(item => item.id === id)
        const refs = createInputReferences(lookup, () => document.dispatchEvent(new Event("ed:experimental-generate-inputs-changed")))

        async function materialize(record) {
            const {kind, id} = record.reference
            const input = lookup(kind,id)
            if (!input) throw Error("Input reference is missing: " + record.slot)
            let value = input
            if (kind === "image" && input.fromFloor) {
                const blob = await window.EDSessionImages?.getSource(id)
                if (!blob) throw Error("The selected floor image is no longer available.")
                value = {...input, blob}
            } else if (["draw","mask","advanced"].includes(kind)) {
                const composite = await window.EDExperimentalEditor?.composition(id)
                const blob = kind === "draw" ? composite?.image : composite?.[kind]
                if (!blob) throw Error("The selected editing layer is no longer available.")
                value = {...input, blob}
            }
            if (!lookup(kind,id)) throw Error("Input reference changed during preparation: " + record.slot)
            return {...record, kind, id, input: value}
        }

        window.EDExperimentalGenerate = Object.freeze({...refs, available, materialize})
        document.addEventListener("ed:experimental-owner-changed", refs.clear)
    }
})()
