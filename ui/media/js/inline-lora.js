;(function () {
    "use strict"

    const expression = /<(lora|lyco|trigger):([^<>]*)>/gi
    const embeddingExpression = /<embedding:([^<>]*)>/gi
    const references = /<(lora|lyco|trigger|embedding):([^<>]*)>/gi
    const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i
    function tokenValue(value) {
        if (!value || /[\x00-\x1f\x7f]/.test(value)) throw new Error("Incomplete LoRA prompt reference.")
        // The picker encodes delimiter characters, not filenames as a whole.
        return value.replace(/%([0-9a-f]{2})/gi, (match, hex) => {
            const decoded = String.fromCharCode(parseInt(hex, 16))
            return "%:<>|{}()[]\\+".includes(decoded) ? decoded : match
        })
    }
    function encode(value) {
        return String(value).replace(/[%:<>|{}()\[\]\\+]/g, c => "%" + c.charCodeAt(0).toString(16).padStart(2, "0").toUpperCase())
    }
    function weight(raw, label, defaultWeight) {
        if (raw === undefined || !raw.trim()) return defaultWeight
        const value = Number(raw)
        if (!decimal.test(raw.trim()) || !Number.isFinite(value)) throw new Error("Invalid " + label + " weight: " + raw)
        return value
    }
    function resolveModel(name, inventory) {
        if (inventory.includes(name)) return name
        const normalized = name.toLowerCase().replace(/\.safetensors$/, "")
        const matches = inventory.filter(path => {
            const lower = path.toLowerCase().replace(/\.safetensors$/, "")
            return lower === normalized || (!name.includes("/") && lower.split("/").at(-1) === normalized)
        })
        if (matches.length === 1) return matches[0]
        if (matches.length > 1) throw new Error("LoRA name is ambiguous: " + name + ". Use the folder-qualified name.")
        throw new Error("LoRA not found: " + name)
    }
    function isAnima(tags) {
        return Array.isArray(tags) && tags.includes("anima")
    }
    function artistSyntax() {
        // Protect angle-bracket references and escaped characters; never split email addresses.
        return /<[^<>\r\n]*(?:>|(?=\r?$))|\\[^\r\n]|(?<![\p{L}\p{N}_@])(@[\p{L}\p{N}_][\p{L}\p{N}_-]*)/gmu
    }
    function prepareArtistPrompt(text, anima) {
        const str = text || ""
        const ordinary = value => anima ? value.replaceAll("_", " ") : value
        let result = "", end = 0
        for (const match of str.matchAll(artistSyntax())) {
            const token = !anima && match[1] ? match[1].slice(1) : match[0]
            result += ordinary(str.slice(end, match.index)) + token
            end = match.index + match[0].length
        }
        return result + ordinary(str.slice(end))
    }
    function selectedUsesAnima() {
        if (typeof modelsDB === "undefined" || typeof stableDiffusionModelField === "undefined") return false
        return isAnima(modelsDB?.["stable-diffusion"]?.[stableDiffusionModelField.value]?.tags)
    }
    function apply(request, inventory, anima = false) {
        const input = [request.prompt || "", request.negative_prompt || ""]
        if (!input.some(value => /<(?:lora|lyco|trigger):/i.test(value))) return request
        const list = Array.isArray(request.use_lora_model) ? request.use_lora_model :
            request.use_lora_model ? [request.use_lora_model] : []
        const weights = Array.isArray(request.lora_alpha) ? request.lora_alpha :
            request.lora_alpha === undefined ? [] : [request.lora_alpha]
        const adapters = new Map(list.map((model, index) => [model, weights[index] ?? 0.5]))
        const models = [...new Set([...inventory, ...list])]
        const overrides = new Map()
        const parse = text => {
            const converted = text.replace(expression, (_, type, rest) => {
                const parts = rest.split(":")
                const trigger = type.toLowerCase() === "trigger"
                if (parts.length > (trigger ? 3 : 2) || (trigger && parts.length < 2))
                    throw new Error("Invalid LoRA notation. Use <lora:model:weight> or <trigger:model:phrase:weight>.")
                const reference = parts[0].trim()
                const model = trigger && !reference ? null : resolveModel(tokenValue(reference), models)
                if (model && !adapters.has(model)) adapters.set(model, 0.5)
                if (!trigger) {
                    const alpha = weight(parts[1], "LoRA", 1)
                    if (overrides.has(model) && overrides.get(model) !== alpha)
                        throw new Error("Conflicting global weights for " + model + ". Use one LoRA weight per render.")
                    overrides.set(model, alpha)
                    return ""
                }
                const text = tokenValue(parts[1].trim())
                const phrase = prepareArtistPrompt(text, anima).replace(/[\\()[\]<>]/g, c => "\\" + c)
                const emphasis = weight(parts[2], "trigger", 1)
                if (emphasis < 0) throw new Error("Trigger weight must be zero or higher.")
                const literalPhrase = phrase.replaceAll(";", "\\;")
                return emphasis === 1 ? literalPhrase : "(" + literalPhrase + ":" + emphasis + ")"
            })
            if (/<(?:lora|lyco|trigger):/i.test(converted)) throw new Error("An inline LoRA or trigger tag is not closed.")
            if (converted === text) return text
            return converted.split("\n").map(line => line.replace(/^[\s,]+|[\s,]+$/g, "")
                .replace(/,(?:\s*,)+/g, ",")).join("\n")
        }
        const [prompt, negative] = input.map(parse)
        for (const [model, alpha] of overrides) adapters.set(model, alpha)
        const names = [...adapters.keys()], alphas = [...adapters.values()]
        request.prompt = prompt
        request.negative_prompt = negative
        if (names.length) {
            request.use_lora_model = names.length === 1 ? names[0] : names
            request.lora_alpha = alphas.length === 1 ? alphas[0] : alphas
        }
        return request
    }

    function autoshorthandEnabled() {
        return document.getElementById("prompt_autoshorthand")?.checked !== false
    }
    function promptBreakEdits(text, complete = true) {
        return [...text.matchAll(/<[^<>\r\n]*(?:>|(?=\r?$))|\\[^\r\n]|[ \t]*\bBREAK\b/gm)]
            .filter(match => match[0].trim() === "BREAK" && (complete || match.index + match[0].length < text.length))
    }
    function canonicalizeBreaks(text) {
        const value = text || ""
        if (!autoshorthandEnabled()) return value
        return promptBreakEdits(value).reduceRight((result, match) =>
            result.slice(0, match.index) + ";" + result.slice(match.index + match[0].length), value)
    }
    function normalizeEditorBreaks(input, complete) {
        const edits = promptBreakEdits(input.value, complete)
        if (!edits.length) return
        let start = input.selectionStart, end = input.selectionEnd
        const direction = input.selectionDirection
        for (const match of edits.reverse()) {
            const left = match.index, right = left + match[0].length
            const relocate = offset => offset <= left ? offset : offset < right ? left + 1 : offset + 1 - match[0].length
            start = relocate(start)
            end = relocate(end)
            input.setRangeText(";", left, right, "preserve")
        }
        input.setSelectionRange(start, end, direction)
    }

    function embeddingToken(path) {
        return path.split("/").at(-1).replaceAll(" ", "_")
    }
    function applyEmbeddings(request, inventory) {
        const paths = new Set(), explicit = new Set()
        const route = text => {
            const converted = (text || "").replace(embeddingExpression, (_, rest) => {
                const fields = rest.split(":")
                if (fields.length > 2) throw new Error("Use <embedding:name:weight>.")
                const name = tokenValue(fields[0].trim())
                const matches = inventory.includes(name) ? [name] : inventory.filter(path => !name.includes("/") && embeddingToken(path).toLowerCase() === name.toLowerCase())
                if (matches.length !== 1) throw new Error(matches.length ?
                    "Embedding name is ambiguous: " + name + ". Use the folder-qualified name." : "Embedding not found: " + name)
                const path = matches[0], token = embeddingToken(path)
                const key = token.toLowerCase()
                if (explicit.has(key) && !paths.has(path))
                    throw new Error("Two embeddings use the same prompt token: " + token)
                const alpha = weight(fields[1], "embedding", 1)
                if (alpha < 0) throw new Error("Embedding weight must be zero or higher.")
                paths.add(path)
                explicit.add(key)
                const literalToken = token.replaceAll(";", "\\;")
                return alpha === 1 ? literalToken : "(" + literalToken + ":" + alpha + ")"
            })
            if (/<embedding:/i.test(converted)) throw new Error("An inline embedding tag is not closed.")
            return converted
        }
        const prompt = route(request.prompt), negative = route(request.negative_prompt)
        const words = new Set((prompt + " " + negative).toLowerCase().split(/[^a-z0-9_.-]+/))
        for (const path of inventory) {
            const token = embeddingToken(path).toLowerCase()
            if (!explicit.has(token) && words.has(token)) paths.add(path)
        }
        request.prompt = prompt
        request.negative_prompt = negative
        if (paths.size) request.use_embeddings_model = [...paths]
    }

    function wildcards(text) {
        const result = [], stack = []
        for (const match of text.matchAll(/\\[^\r\n]|<[^<>\r\n]*(?:>|(?=\r?$))|[{}|\r\n]/gm)) {
            const start = match.index
            if (match[0] === "{") stack.push({start, separators: [], nested: false})
            else if (match[0] === "|" && stack.length) stack.at(-1).separators.push(start)
            else if (match[0] === "}" && stack.length) {
                const group = stack.pop()
                if (stack.length) stack.at(-1).nested = true
                if (group.nested || !group.separators.length) continue
                const offsets = [group.start, ...group.separators, start]
                const options = offsets.slice(1).map((end, index) => text.slice(offsets[index] + 1, end).trim())
                if (options.some(option => !option)) continue
                result.push({start: group.start, end: start + 1, raw: text.slice(group.start, start + 1),
                    options, type: "wildcard"})
            } else if (match[0] === "\n" || match[0] === "\r") stack.length = 0
        }
        return result
    }
    function mapWildcards(text, replace) {
        const value = text || ""
        const groups = wildcards(value)
        let end = 0, result = ""
        for (const group of groups) {
            result += value.slice(end, group.start) + replace(group)
            end = group.end
        }
        return result + value.slice(end)
    }
    function maskWildcards(text) {
        let prefix = "\uE000wildcard"
        while (text.includes(prefix)) prefix += "x"
        const originals = []
        const value = mapWildcards(text, group => {
            originals.push(group.raw)
            return prefix + (originals.length - 1) + "\uE001"
        })
        return {value, restore: expanded =>
            expanded.replace(new RegExp(prefix + "(\\d+)\uE001", "g"), (_, index) => originals[Number(index)])}
    }
    function resolveWildcards(text, random = Math.random) {
        return mapWildcards(text, group => group.options[Math.floor(random() * group.options.length)].replaceAll("\\|", "|"))
    }

    function emphasisGroups(text, protectedGroups) {
        const stack = [], outer = [], closes = new Map(), marks = []
        let protectedIndex = 0
        for (const match of text.matchAll(/\\[^\r\n]|<[^<>\r\n]*(?:>|(?=\r?$))|[()\r\n]/gm)) {
            const index = match.index
            while (protectedIndex < protectedGroups.length && protectedGroups[protectedIndex].end <= index) protectedIndex++
            const protectedGroup = protectedGroups[protectedIndex]
            if (protectedGroup && protectedGroup.start <= index && index < protectedGroup.end) continue
            const char = match[0]
            if (char === "(") stack.push(index)
            else if (char === ")" && stack.length) {
                const start = stack.pop()
                closes.set(start, index)
                marks.push({index:start, change:1}, {index, change:-1})
                if (!stack.length && text.slice(start + 1, index).trim()) outer.push({start, end:index + 1})
            } else if (char === "\n" || char === "\r") stack.length = 0
        }
        marks.sort((a, b) => a.index - b.index)
        let first = 0
        for (const group of outer) {
            let depth = 1
            while (closes.get(group.start + depth) === group.end - depth - 1) depth++
            const start = group.start + depth, end = group.end - depth, runs = []
            let cursor = start, level = depth
            const add = (from, to, kind) => {
                if (from === to) return
                runs.push({from, to, kind,
                    bold: depth < 3 && level >= 2,
                    italic: level >= 3})
            }
            const addText = (from, to, atClose) => {
                const suffix = atClose && text.slice(from, to).match(/(?<!\\):[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/)
                if (!suffix) return add(from, to, "text")
                const weightStart = from + suffix.index
                add(from, weightStart, "text")
                add(weightStart, to, "weight")
            }
            while (first < marks.length && marks[first].index < start) first++
            while (first < marks.length && marks[first].index < end) {
                const {index, change} = marks[first++]
                addText(cursor, index, change < 0)
                level += change
                cursor = index + 1
            }
            addText(cursor, end, true)
            Object.assign(group, {runs, raw: text.slice(group.start, group.end), type:"emphasis"})
        }
        return outer
    }

    function tokens(text, anima = selectedUsesAnima()) {
        const boxes = Array.from(text.matchAll(references), match => {
            const [raw, type, rest] = match
            const fields = rest.split(":")
            const trigger = type.toLowerCase() === "trigger"
            let model, phrase
            try {
                model = trigger && !fields[0].trim() ? "" : tokenValue(fields[0].trim())
                phrase = trigger ? tokenValue(fields[1].trim()) : ""
            } catch { return null }
            return {start:match.index, end:match.index + raw.length, raw, trigger, type:type.toLowerCase(), model, phrase,
                weight:fields[trigger ? 2 : 1]?.trim() || "1"}
        }).filter(Boolean)
        for (const match of text.matchAll(artistSyntax())) {
            if (!match[1]) continue
            boxes.push({start: match.index, end: match.index + match[1].length, raw: match[1], type: "artist", active: anima})
        }
        const groups = wildcards(text)
        const emphasis = emphasisGroups(text, groups)
        return [...boxes.filter(box => !groups.some(group => group.start <= box.start && group.end >= box.end)), ...groups, ...emphasis]
            .sort((a,b) => a.start - b.start)
    }
    function insertAt(value, offset, raw) {
        for (const tag of tokens(value)) if (offset > tag.start && offset < tag.end) offset = tag.end
        const before = value.slice(0, offset), after = value.slice(offset)
        const prefix = !before || /(?:^|\n)[ \t]*$/.test(before) ? "" :
            /,[ \t]*$/.test(before) ? (/\s$/.test(before) ? "" : " ") :
            /\s$/.test(before) ? "" : ", "
        const suffix = !after || /^[ \t]*(?:,|\n)/.test(after) ? "" : /^[ \t]/.test(after) ? "," : ", "
        return {value:before + prefix + raw + suffix + after, start:offset + prefix.length, end:offset + prefix.length + raw.length}
    }
    function writeAt(input, next, select) {
        input.value = next.value
        input.focus()
        input.setSelectionRange(select ? next.start : next.end, next.end)
        input.dispatchEvent(new Event("input", {bubbles:true}))
    }
    function insert(input, raw) {
        if (!input || tokens(input.value).some(tag => tag.raw === raw)) return
        writeAt(input, insertAt(input.value, input.selectionEnd ?? input.value.length, raw), false)
    }
    function move(input, tag, offset) {
        const value = input.value
        if (value.slice(tag.start, tag.end) !== tag.raw || offset >= tag.start && offset <= tag.end) return false
        let start = tag.start, end = tag.end
        const before = value.slice(0, start), after = value.slice(end)
        const preceding = before.match(/,[ \t]*$/)
        const following = after.match(/^[ \t]*,[ \t]*/)
        if (following && (preceding || /(?:^|\n)[ \t]*$/.test(before))) end += following[0].length
        else if (preceding && /^[ \t]*(?:\n|$)/.test(after)) start -= preceding[0].length
        if (offset > start && offset < end) return false
        const removed = value.slice(0, start) + value.slice(end)
        writeAt(input, insertAt(removed, offset >= end ? offset - (end - start) : offset, tag.raw), true)
        return true
    }

    function bindEditor(input) {
        if (!input) return
        const panel = document.createElement("div")
        panel.className = "inline-lora-preview"
        panel.hidden = true
        input.after(panel)
        const line = document.createElement("div")
        line.className = "inline-lora-preview-line"
        line.setAttribute("aria-label", "Prompt reference order")
        const tools = document.createElement("div")
        const status = document.createElement("small")
        status.setAttribute("role", "status")
        const picker = document.createElement("select")
        picker.setAttribute("aria-label", "Reference to move")
        const moveButton = document.createElement("button")
        moveButton.type = "button"
        moveButton.textContent = "Move to cursor"
        moveButton.className = "tertiaryButton smallButton"
        moveButton.disabled = true
        tools.className = "inline-lora-preview-tools"
        tools.append(picker, moveButton, status)
        panel.append(line, tools)
        let selected, lastValue, lastAnima, references = [], rotations = [], rotationTimer
        picker.addEventListener("change", () => {
            selected = picker.value === "" ? null : references[Number(picker.value)]
            moveButton.disabled = !selected
            Array.from(line.querySelectorAll(".inline-lora-chip")).forEach((box, index) =>
                box.classList.toggle("inline-lora-selected", references[index] === selected))
            if (!selected) return
            input.focus()
            input.setSelectionRange(selected.start, selected.end)
            status.textContent = "Place the cursor at the new position, then click Move to cursor."
        })
        moveButton.addEventListener("click", () => {
            if (!selected) return
            if (!move(input, selected, input.selectionEnd))
                status.textContent = "Place the cursor somewhere else in this prompt, then try again."
        })
        const rangeByNode = new WeakMap()
        function locate(x, y) {
            const target = document.elementFromPoint(x, y)
            if (!target || !line.contains(target)) return null
            const box = target.closest(".inline-lora-chip")
            if (box) {
                const tag = references[Number(box.dataset.reference)]
                const bounds = box.getBoundingClientRect()
                return x < (bounds.left + bounds.right) / 2 ? tag.start : tag.end
            }
            const part = target.closest(".inline-lora-plain")
            if (!part) return lastValue.length
            const range = rangeByNode.get(part)
            const caret = document.caretPositionFromPoint?.(x, y)
            const legacy = !caret && document.caretRangeFromPoint?.(x, y)
            const node = caret?.offsetNode || legacy?.startContainer
            const offset = caret?.offset ?? legacy?.startOffset
            if (node === part.firstChild && Number.isInteger(offset)) {
                const text = part.textContent
                // Drop at a word boundary rather than splitting a plain word.
                let boundary = offset
                if (/\S/.test(text[boundary - 1] || "") && /\S/.test(text[boundary] || "")) {
                    while (boundary < text.length && /[^\s,]/.test(text[boundary])) boundary++
                }
                return range.start + boundary
            }
            return x < part.getBoundingClientRect().left + part.getBoundingClientRect().width / 2 ? range.start : range.end
        }
        function appendPlain(start, end, parent = line) {
            if (start === end) return
            const part = document.createElement("span")
            part.className = "inline-lora-plain"
            part.textContent = input.value.slice(start, end)
            rangeByNode.set(part, {start, end})
            parent.append(part)
        }
        function dragHandle(box, tag) {
            const handle = document.createElement("span")
            handle.className = "inline-lora-drag-handle"
            handle.textContent = "⠿"
            handle.title = "Drag to move this reference"
            handle.setAttribute("aria-hidden", "true")
            let drag
            handle.addEventListener("pointerdown", event => {
                if (event.button !== 0) return
                drag = {id:event.pointerId, x:event.clientX, y:event.clientY}
                try { handle.setPointerCapture(event.pointerId) } catch {}
                box.classList.add("inline-lora-dragging")
                event.preventDefault()
            })
            handle.addEventListener("pointercancel", () => {
                drag = null
                box.classList.remove("inline-lora-dragging")
            })
            handle.addEventListener("pointerup", event => {
                if (drag?.id !== event.pointerId) return
                const moved = Math.hypot(event.clientX - drag.x, event.clientY - drag.y) > 4
                drag = null
                box.classList.remove("inline-lora-dragging")
                if (!moved) return
                const target = locate(event.clientX, event.clientY)
                if (target !== null) move(input, tag, target)
            })
            return handle
        }
        function createBox(tag, index) {
            const box = document.createElement("span")
            box.dataset.reference = index
            if (tag.type === "emphasis") {
                box.className = "inline-lora-chip inline-emphasis"
                box.title = tag.raw
                const copy = document.createElement("span")
                copy.className = "inline-emphasis-syntax"
                picker.add(new Option((index + 1) + ". Group: " + tag.raw, String(index)))
                for (const run of tag.runs) {
                    const text = document.createElement("span")
                    text.className = run.kind === "weight" ? "inline-emphasis-weight" : "inline-emphasis-text"
                    text.classList.toggle("inline-emphasis-bold", run.bold)
                    text.classList.toggle("inline-emphasis-italic", run.italic)
                    appendRange(text, run.from, run.to, index + 1)
                    copy.append(text)
                }
                box.append(dragHandle(box, tag), copy)
                return box
            }
            if (tag.type === "wildcard") {
                box.className = "inline-lora-chip inline-wildcard"
                const syntax = document.createElement("span")
                syntax.className = "inline-wildcard-syntax"
                const options = document.createElement("span")
                options.className = "inline-wildcard-options"
                options.setAttribute("aria-hidden", "true")
                tag.options.forEach((option, index) => {
                    const span = document.createElement("span")
                    span.className = "inline-wildcard-option"
                    span.classList.toggle("inline-wildcard-current", index === 0)
                    span.textContent = option.replaceAll("\\|", "|")
                    options.append(span)
                })
                syntax.setAttribute("role", "img")
                syntax.setAttribute("aria-label", "Wildcard: " + tag.options.join(", "))
                syntax.append("{", options, "}")
                box.append(dragHandle(box, tag), syntax)
                box.title = tag.raw
                picker.add(new Option((index + 1) + ". Wildcard: " + tag.raw, String(index)))
                let position = 0
                rotations.push(() => {
                    options.children[position].classList.remove("inline-wildcard-current")
                    position = (position + 1) % options.children.length
                    options.children[position].classList.add("inline-wildcard-current")
                })
                return box
            }
            if (tag.type === "artist") {
                box.className = "inline-lora-chip inline-permanent-tag inline-anima-artist"
                const caption = document.createElement("span")
                caption.className = "inline-lora-kind"
                caption.textContent = tag.active ? "Anima Artist" : "Anima Artist (inactive)"
                const text = document.createElement("span")
                text.className = "inline-lora-reference-text"
                text.textContent = tag.raw
                box.append(dragHandle(box, tag), caption, text)
                box.title = tag.active ? "Anima Artist · Permanent tag" : "Sent as plain text without the @; artist parsing requires Anima"
                picker.add(new Option((index + 1) + ". " + caption.textContent + ": " + text.textContent, String(index)))
                return box
            }
            const linked = tag.trigger && !!tag.model
            const embedding = tag.type === "embedding"
            const kind = embedding ? "Embedding" : !tag.trigger ? "LoRA" : linked ? "LoRA trigger" : "Text trigger"
            const color = embedding ? "inline-embedding" : !tag.trigger ? "lora-insert-adapter" : linked ? "lora-insert-trigger" : "lora-insert-text-trigger"
            box.className = "inline-lora-chip " + color
            const caption = document.createElement("span")
            caption.textContent = kind
            caption.className = "inline-lora-kind"
            const text = document.createElement("span")
            text.className = "inline-lora-reference-text"
            text.textContent = tag.trigger ? tag.phrase + (linked ? " (" + tag.model + ")" : "") : tag.model
            const numeric = document.createElement("input")
            const description = embedding ? "Embedding weight" : tag.trigger ? "Trigger weight" : "LoRA weight"
            numeric.type = "number"
            numeric.value = tag.weight
            numeric.setAttribute("aria-label", description)
            numeric.title = description
            numeric.addEventListener("change", commit)
            numeric.addEventListener("keydown", event => {
                if (event.key === "Enter") {
                    event.preventDefault()
                    numeric.blur()
                }
            })
            box.append(dragHandle(box, tag), caption, text, numeric)
            numeric.step = "any"
            numeric.placeholder = "1"
            if (tag.trigger || embedding) numeric.min = "0"
            const label = () => kind + ": " + (tag.trigger ? tag.phrase : tag.model) +
                (linked ? " (" + tag.model + ")" : "") + " · " + tag.weight
            function commit() {
                const rawWeight = numeric.value || "1"
                if (!numeric.validity.valid) {
                    status.textContent = "Enter a valid weight."
                    numeric.value = tag.weight
                    return
                }
                numeric.value = rawWeight
                const weightSuffix = ":" + rawWeight
                const raw = tag.trigger ? "<trigger:" + encode(tag.model) + ":" + encode(tag.phrase) + weightSuffix + ">" :
                    "<" + tag.type + ":" + encode(tag.model) + weightSuffix + ">"
                if (input.value.slice(tag.start, tag.end) !== tag.raw || tag.raw === raw) return
                const oldEnd = tag.end, delta = raw.length - tag.raw.length
                lastValue = input.value.slice(0, tag.start) + raw + input.value.slice(oldEnd)
                input.value = lastValue
                Object.assign(tag, {raw, weight:rawWeight, end:oldEnd + delta})
                for (const other of references) {
                    if (other === tag) continue
                    if (other.start >= oldEnd) { other.start += delta; other.end += delta }
                    else if (other.type === "emphasis" && other.start < tag.start && other.end >= oldEnd) {
                        other.end += delta
                        other.raw = lastValue.slice(other.start, other.end)
                        const index = references.indexOf(other)
                        line.querySelector('[data-reference="' + index + '"]').title = other.raw
                        picker.options[index + 1].textContent = (index + 1) + ". Group: " + other.raw
                    }
                }
                for (const part of line.querySelectorAll(".inline-lora-plain")) {
                    const range = rangeByNode.get(part)
                    if (range.start >= oldEnd) { range.start += delta; range.end += delta }
                }
                box.title = raw
                picker.options[index + 1].textContent = (index + 1) + ". " + label()
                input.dispatchEvent(new Event("input", {bubbles:true}))
                status.textContent = "Reference updated."
            }
            box.title = tag.raw
            picker.add(new Option((index + 1) + ". " + label(), String(index)))
            return box
        }
        function appendRange(parent, start, end, first = 0) {
            let cursor = start
            for (let index = first; index < references.length; index++) {
                const tag = references[index]
                if (tag.start >= end) break
                if (tag.start < cursor || tag.end > end) continue
                appendPlain(cursor, tag.start, parent)
                parent.append(createBox(tag, index))
                cursor = tag.end
            }
            appendPlain(cursor, end, parent)
        }
        function render() {
            const anima = selectedUsesAnima()
            if (lastValue === input.value && lastAnima === anima) return
            lastValue = input.value
            lastAnima = anima
            references = tokens(lastValue, anima)
            picker.replaceChildren(new Option("Choose a reference to move", ""))
            selected = null
            moveButton.disabled = true
            status.textContent = "Edit the weight, drag the box by its handle, or use the move controls."
            clearInterval(rotationTimer)
            rotations = []
            line.replaceChildren()
            panel.hidden = references.length === 0
            appendRange(line, 0, lastValue.length)
            if (rotations.length) rotationTimer = setInterval(() => {
                if (document.hidden || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return
                rotations.forEach(next => next())
            }, 1000)
        }
        const update = event => {
            if (event?.isComposing) return
            if (autoshorthandEnabled()) normalizeEditorBreaks(input, event?.type !== "input")
            render()
        }
        input.addEventListener("input", update)
        input.addEventListener("change", update)
        input.addEventListener("blur", () => {
            const oldValue = input.value
            update()
            if (input.value !== oldValue) input.dispatchEvent(new Event("input", {bubbles:true}))
        })
        document.getElementById("stable_diffusion_model")?.addEventListener("change", render)
        document.addEventListener("refreshModels", render)
        render()
    }

    window.InlineLora = Object.freeze({
        apply, applyEmbeddings, canonicalizeBreaks, insert, prepareArtistPrompt, isAnima, maskWildcards, resolveWildcards,
        embeddingPaths:text => tokens(text).filter(tag => tag.type === "embedding").map(tag => tag.model),
        embedding:(path, alpha = 1) => "<embedding:" + encode(path) + ":" + alpha + ">",
        adapter:(model, alpha = 1) => "<lora:" + encode(model) + ":" + alpha + ">",
        trigger:(model, phrase, alpha = 1.0) => "<trigger:" + encode(model) + ":" + encode(phrase) + ":" + alpha + ">",
    })

    const init = () => {
        bindEditor(document.getElementById("prompt"))
        bindEditor(document.getElementById("negative_prompt"))
    }
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init, {once:true})
    else init()
})()

