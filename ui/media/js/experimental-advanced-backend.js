;(() => {
    "use strict"
    function createAdapter(fetchRequest) {
        const allowed = new Set(["text","image"])
        const unavailable = reason => ({available:false, reason, models:[]})
        async function capabilities(kind, {signal} = {}) {
            if (!allowed.has(kind)) return unavailable("Unknown advanced editor.")
            try {
                const response = await fetchRequest("/advanced-editor/capabilities/"+kind,{cache:"no-store",signal})
                if (!response.ok) return unavailable(response.status===401 || response.status===403 ?
                    "Sign in outside kiosk mode to use assisted editing." : "Editor capability could not be verified.")
                const result = await response.json()
                if (result?.available !== true || !Array.isArray(result.models) || !result.models.length) {
                    return unavailable(typeof result?.reason === "string" ? result.reason : "No verified editor is available.")
                }
                const models = result.models.filter(model => typeof model?.id === "string" && model.id &&
                    typeof model.label === "string" && Array.isArray(model.parameters))
                return models.length ? {available:true,models} : unavailable("No verified editor is available.")
            } catch (error) {
                if (signal?.aborted || error?.name === "AbortError") throw error
                return unavailable("Editor capability could not be verified.")
            }
        }
        async function text({text,instruction,model,parameters={},signal} = {}) {
            if (typeof text !== "string" || typeof instruction !== "string" || !instruction.trim() || !model) {
                throw Error("Select a local model and enter an edit instruction.")
            }
            const response = await fetchRequest("/advanced-editor/text", {
                method:"POST", headers:{"Content-Type":"application/json"}, cache:"no-store",signal,
                body:JSON.stringify({text,instruction,model,parameters}),
            })
            const result = await response.json().catch(()=>null)
            if (!response.ok) throw Error(typeof result?.detail === "string" ? result.detail : "The local editor could not complete the edit.")
            if (typeof result?.text !== "string" || !result.text.trim()) throw Error("The local editor returned no text.")
            return {text:result.text}
        }
        async function image() {
            throw Error("No verified instruction-guided image editing backend is configured.")
        }
        return Object.freeze({capabilities,text,image})
    }
    if (typeof module === "object" && module.exports) { module.exports = createAdapter; return }
    window.EDExperimentalAdvancedBackend = createAdapter((...args) => fetch(...args))
})()
