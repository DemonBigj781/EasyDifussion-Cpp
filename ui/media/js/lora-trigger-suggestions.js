;(function () {
    "use strict"

    const explicitKeys = ["modelspec.trigger_phrase", "ss_trigger_words", "trigger_words"]
    const triggerCache = new Map()
    const primaryCache = new Map()
    const TTL = 10 * 60 * 1000
    const localLimit = 64
    const civitaiTimeout = 8000
    function words(value, result, depth = 0) {
        if (depth > 4 || result.length >= localLimit) return
        if (Array.isArray(value)) {
            for (const item of value) {
                if (result.length >= localLimit) break
                words(item, result, depth + 1)
            }
        } else if (typeof value === "string") {
            const text = value.trim().slice(0, 16000)
            if (/^[\["]/.test(text)) {
                try {
                    const decoded = JSON.parse(text)
                    if (decoded !== text) return words(decoded, result, depth + 1)
                } catch {}
            }
            for (const part of text.split(/[,\n]/)) {
                const term = part.trim()
                if (term && term.length <= 250) result.push(term)
                if (result.length >= localLimit) break
            }
        }
    }
    const key = word => word.trim().toLowerCase()
    const unique = values => [...new Map(values.map(word => [key(word), word])).values()].slice(0, localLimit)
    function remember(cache, id, load) {
        const cached = cache.get(id)
        if (cached && cached.expiry > Date.now()) return cached.result
        if (cache.size >= 128) cache.delete(cache.keys().next().value)
        const result = Promise.resolve().then(load).catch(error => {
            if (cache.get(id)?.result === result) cache.delete(id)
            throw error
        })
        cache.set(id, {result, expiry:Date.now() + TTL})
        return result
    }
    async function embedded(model) {
        const reply = await fetch("/meta/get_triggers", {
            method:"POST",
            headers:{"Content-Type":"application/json"},
            body:JSON.stringify({filepath:model, include_metadata:true}),
        })
        if (!reply.ok) throw new Error("Local metadata is unavailable.")
        const result = (await reply.json()).meta
        if (!result || result.error) throw new Error("Local metadata is unavailable.")
        const output = []
        for (const name of explicitKeys) words(result.meta?.[name], output)
        return unique(output)
    }
    async function civitai(model) {
        const resource = model.split("/").map(encodeURIComponent).join("/")
        const response = await fetch("/sha256/lora/" + resource, {cache:"no-store"})
        if (!response.ok) throw new Error("Model hash is unavailable.")
        const sha = (await response.json()).digest
        if (typeof sha !== "string" || !/^[a-f0-9]{64}$/i.test(sha))
            throw new Error("Model hash is unavailable.")
        return remember(primaryCache, sha.toLowerCase(), async () => {
            const controller = new AbortController()
            const timer = setTimeout(() => controller.abort(), civitaiTimeout)
            try {
                const remote = await fetch("https://civitai.com/api/v1/model-versions/by-hash/" + sha, {
                    credentials:"omit", referrerPolicy:"no-referrer", signal:controller.signal,
                })
                if (remote.status === 404) return {terms:[], message:"No matching Civitai model."}
                if (!remote.ok) throw new Error("Civitai is unavailable.")
                const result = await remote.json(), output = []
                // Civitai's array already stores each trigger phrase as one entry.
                for (const term of (Array.isArray(result.trainedWords) ? result.trainedWords : []).slice(0, localLimit))
                    if (typeof term === "string" && term.trim() && term.trim().length <= 250) output.push(term.trim())
                return {terms:unique(output), message:"No trained words listed on Civitai."}
            } finally { clearTimeout(timer) }
        })
    }
    function lookup(model) {
        return remember(triggerCache, model, () => {
            // Independent sources: a network failure never erases local results.
            const result = {
                local:embedded(model).then(terms => ({terms, message:"No explicit trigger words in the file."}),
                    () => ({terms:[], message:"Could not read local trigger metadata."})),
                online:civitai(model).catch(() => ({terms:[], message:"Civitai lookup unavailable."})),
            }
            return result
        })
    }
    function node(tag, text) {
        const el = document.createElement(tag)
        if (text !== undefined) el.textContent = text
        return el
    }
    function useTrigger(word, input, separator) {
        if (!input) return
        const current = input.value.trimEnd()
        if (current.split(/[,\n]/).some(term => key(term) === key(word))) return
        input.value = current ? current + (separator === ", " && current.endsWith(",") ? " " : separator) + word : word
        input.dispatchEvent(new Event("input", {bubbles:true}))
    }

    function bind({anchor, getSelected, source, destination, separator = ", ", inline}) {
        if (!anchor || !source) return
        const panel = node("div")
        panel.className = "lora-trigger-suggestions"
        panel.hidden = true
        anchor.after(panel)
        let selectionKey = "", revision = 0, timer
        let targetId = "prompt", linkTrigger = true
        async function refresh() {
            const selected = [...new Set(getSelected().filter(model => typeof model === "string" && model))].slice(0, 16)
            const next = JSON.stringify(selected)
            if (next === selectionKey) return
            selectionKey = next
            const current = ++revision
            panel.replaceChildren()
            panel.hidden = !selected.length
            if (!selected.length) return
            panel.append(node("small", "Civitai is checked by file hash only. Click a trigger to add it."))
            if (inline && window.InlineLora) {
                const target = node("select")
                target.setAttribute("aria-label", "Insert LoRA notation into")
                target.add(new Option("Prompt", "prompt"))
                target.add(new Option("Negative Prompt", "negative_prompt"))
                target.value = targetId
                target.addEventListener("change", () => { targetId = target.value })
                const kind = node("select")
                kind.setAttribute("aria-label", "Trigger type")
                kind.add(new Option("LoRA-linked trigger", "linked"))
                kind.add(new Option("Text-only trigger", "text"))
                kind.value = linkTrigger ? "linked" : "text"
                panel.classList.toggle("lora-text-trigger-mode", !linkTrigger)
                kind.addEventListener("change", () => {
                    linkTrigger = kind.value === "linked"
                    panel.classList.toggle("lora-text-trigger-mode", !linkTrigger)
                })
                panel.append(target, kind)
            }
            for (const model of selected) {
                const block = node("section")
                const heading = node("strong", model)
                const group = title => {
                    const section = node("div")
                    const result = node("div", "Looking up triggers…")
                    result.setAttribute("aria-live", "polite")
                    section.append(node("span", title), result)
                    block.append(section)
                    return result
                }
                block.append(heading)
                if (inline && window.InlineLora) {
                    const adapter = node("button", "Insert whole LoRA")
                    adapter.type = "button"
                    adapter.className = "tertiaryButton smallButton lora-insert-adapter"
                    adapter.addEventListener("click", () => {
                        if (document.getElementById("extract_lora_from_prompt")?.checked === false) return
                        InlineLora.insert(document.getElementById(targetId), InlineLora.adapter(model))
                    })
                    block.append(adapter)
                }
                const primary = group("Primary triggers · Civitai")
                const secondary = group("Secondary triggers · LoRA metadata")
                panel.append(block)
                let primaryTerms = [], localResult
                const display = (target, terms, empty) => {
                    target.replaceChildren()
                    if (!terms.length) return target.append(node("small", empty))
                    for (const term of terms) {
                        const button = node("button", term)
                        button.type = "button"
                        button.className = "tertiaryButton smallButton"
                        if (inline && window.InlineLora) button.classList.add("lora-insert-trigger")
                        button.addEventListener("click", () => {
                            const enabled = inline && window.InlineLora && document.getElementById("extract_lora_from_prompt")?.checked !== false
                            const input = inline ? document.getElementById(targetId) : destination()
                            if (enabled) InlineLora.insert(input, InlineLora.trigger(linkTrigger ? model : "", term))
                            else useTrigger(term, input, separator)
                        })
                        target.append(button)
                    }
                }
                const showLocal = () => {
                    if (!localResult) return
                    const primaryKeys = new Set(primaryTerms.map(key))
                    const words = localResult.terms.filter(term => !primaryKeys.has(key(term)))
                    display(secondary, words, localResult.terms.length ? "Already listed under Civitai." : localResult.message)
                }
                lookup(model).then(({local, online}) => {
                    local.then(result => {
                        if (current !== revision) return
                        localResult = result
                        showLocal()
                    })
                    online.then(result => {
                        if (current !== revision) return
                        primaryTerms = result.terms
                        display(primary, primaryTerms, result.message)
                        showLocal()
                    })
                })
            }
        }
        function selectChanged() {
            clearTimeout(timer)
            timer = setTimeout(refresh, 50)
        }
        source.addEventListener("change", selectChanged)
        selectChanged()
    }
    window.LoraTriggerSuggestions = Object.freeze({bind})

    const lora = document.getElementById("lora_model")
    if (lora && typeof loraModelField !== "undefined") bind({
        anchor:lora,
        source:lora,
        getSelected:() => loraModelField.value.modelNames,
        destination:() => document.getElementById("prompt"),
        inline:true,
    })
})()

