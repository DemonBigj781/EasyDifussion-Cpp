"""Browser regression for automatic, source-labeled LoRA suggestions."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest

UI = Path(__file__).resolve().parents[1] / "ui"
ASSETS = {"/suggestions.js": "js/lora-trigger-suggestions.js", "/inline.js": "js/inline-lora.js", "/suggestions.css": "css/lora-trigger-suggestions.css"}
HTML = r"""<!doctype html><meta charset=utf-8>
<link rel="stylesheet" href="/suggestions.css">
<div id="lora_model"></div><textarea id="prompt">My prompt</textarea><textarea id="negative_prompt"></textarea>
<input id="stable_diffusion_model" value="renamed-checkpoint"><input id="prompt_autoshorthand" type="checkbox" checked><input id="tools-model"><textarea id="tools-keywords">Saved</textarea>
<script>
const authRequest=[];
const original=window.fetch.bind(window);
let modelNames=[];
const stableDiffusionModelField=document.getElementById("stable_diffusion_model");
const modelsDB={"stable-diffusion":{"renamed-checkpoint":{tags:["sdxl"]},"another-checkpoint":{tags:["anima"]}}};
let loraModelField={get value(){return {modelNames,modelWeights:[.75]}}};
const delay=(ms)=>new Promise(ok=>setTimeout(ok,ms));
const check=(ok,msg)=>{if(!ok)throw Error(msg)};
const responses={first:"a".repeat(64),offline:"b".repeat(64),stale:"c".repeat(64),tools:"d".repeat(64)};
window.fetch=async (url,options)=>{
    if(url==="/report") return original(url,options);
    authRequest.push([url,options]);
    if(url==="/meta/get_triggers") {
        const item=JSON.parse(options.body).filepath;
        if (item==="stale") await delay(250);
        return new Response(JSON.stringify({meta:{meta:{"modelspec.trigger_phrase":item==="first"?"matching, local phrase":item+" local","ss_tag_frequency":{"tags":999}},trigger_words:["ignored frequency tag"]}}));
    }
    if(url.startsWith("/sha256/lora/")) return new Response(JSON.stringify({digest:responses[url.split("/").at(-1)]}));
    if(url.endsWith(responses.offline)) return new Response("not found",{status:404});
    if(url.endsWith(responses.stale)) await delay(250);
    if(url.startsWith("https://civitai.com/")) return new Response(JSON.stringify({trainedWords:["Matching","author phrase"]}));
    throw Error("unexpected fetch "+url);
};
</script><script src="/inline.js"></script><script src="/suggestions.js"></script><script>
(async()=>{
    const input=document.getElementById("prompt");
    const picker=document.getElementById("lora_model");
    const wrap=()=>picker.nextElementSibling;
    const choose=async model=>{modelNames=[model];picker.dispatchEvent(new Event("change"));await delay(100)};
    const buttons=()=>Array.from(wrap().querySelectorAll(".lora-insert-trigger")).map(x=>x.textContent);
    await choose("first");
    check(buttons().join("|")==="Matching|author phrase|local phrase","Sources were not grouped and deduplicated");
    check(input.value==="My prompt","Selection changed the prompt automatically");
    const trigger=wrap().querySelector(".lora-insert-trigger");
    input.value="My prompt, other phrase";
    input.focus(); input.setSelectionRange(11,11);
    trigger.click(); trigger.click();
    check(input.value==="My prompt, <trigger:first:Matching:1>, other phrase","Trigger should insert at the caret once");
    const preview=input.nextElementSibling;
    const chip=preview.querySelector(".inline-lora-chip");
    check(chip.querySelector(".inline-lora-reference-text").textContent==="Matching (first)" && !preview.hidden,"Missing visible trigger subtext");
    check(chip.tagName==="SPAN" && !chip.hasAttribute("role") && !chip.querySelector("button"), "Reference boxes must not be buttons");
    const movePicker=preview.querySelector('[aria-label="Reference to move"]');
    movePicker.value="0"; movePicker.dispatchEvent(new Event("change"));
    check(input.value.slice(input.selectionStart,input.selectionEnd)==="<trigger:first:Matching:1>","Separate picker should select the notation");
    input.setSelectionRange(input.value.length,input.value.length);
    preview.querySelector("button.tertiaryButton").click();
    check(input.value==="My prompt, other phrase, <trigger:first:Matching:1>","Move to cursor failed or altered the surrounding prompt");
    check(preview.querySelector(".inline-lora-chip").classList.contains("lora-insert-trigger"),"Trigger styling was lost");
    const target=wrap().querySelector("select");
    target.value="negative_prompt"; target.dispatchEvent(new Event("change"));
    wrap().querySelector(".lora-insert-adapter").click();
    check(document.getElementById("negative_prompt").value==="<lora:first:1>","New whole adapter chip must start at 1, not the list weight");
    check(document.getElementById("negative_prompt").nextElementSibling.querySelector(".inline-lora-chip.lora-insert-adapter"),
        "Whole-LoRA chip should remain distinct in the negative prompt");
    check(input.value==="My prompt, other phrase, <trigger:first:Matching:1>","Negative insertion changed the positive prompt");
    const kind=wrap().querySelector('[aria-label="Trigger type"]');
    kind.value="text"; kind.dispatchEvent(new Event("change"));
    const negative=document.getElementById("negative_prompt");
    negative.setSelectionRange(negative.value.length,negative.value.length);
    trigger.click();
    check(negative.value.endsWith("<trigger::Matching:1>"),"Text-only picker must not embed a model reference");
    const styles=["lora-insert-adapter","lora-insert-trigger","lora-insert-text-trigger"].map(name=>
        getComputedStyle(document.querySelector(".inline-lora-chip."+name)).borderInlineStartColor);
    check(new Set(styles).size===3,"Three reference types need three distinct colors");
    const standalone={prompt:"<trigger::rust fur:1.2>"};
    InlineLora.apply(standalone,[]);
    check(standalone.prompt==="(rust fur:1.2)" && !standalone.use_lora_model &&
        standalone.lora_alpha===undefined,"Text-only trigger leaked an adapter assignment");

    const typeNotation=value=>{input.value=value;input.dispatchEvent(new Event("input",{bubbles:true}));};
    typeNotation("<lora:first>, <trigger:first:rust fur>, <trigger::green grass>");
    const defaultWeights=Array.from(preview.querySelectorAll("input[type=number]"));
    check(defaultWeights.length===3 && defaultWeights.every(input=>input.value==="1"),
        "Every closed tag without an explicit weight must start with editable 1");
    const implied={prompt:input.value,use_lora_model:"first",lora_alpha:.75};
    InlineLora.apply(implied,["first"]);
    check(implied.lora_alpha===1 && implied.prompt==="rust fur, green grass",
        "An explicit whole-model tag without a weight must run at 1");
    defaultWeights[0].value=""; defaultWeights[0].dispatchEvent(new Event("change"));
    check(defaultWeights[0].value==="1" && input.value.startsWith("<lora:first:1>"),
        "Clearing a tag weight must reset it to 1");
    typeNotation("sky, <lora:first:0.8");
    check(preview.hidden,"An opening angle bracket alone must not boxify a reference");
    typeNotation(input.value+">");
    check(preview.querySelector(".inline-lora-chip"),"Closing angle bracket must boxify a reference");
    typeNotation(input.value+", grass, <trigger::blue:1.2>");
    const first=preview.querySelector(".inline-lora-chip.lora-insert-adapter");
    const amount=first.querySelector('[aria-label="LoRA weight"]');
    check(first.querySelectorAll("input").length===1 && !first.querySelector("input[type=text]"),
        "LoRA has exactly one editable field");
    amount.value="0.625"; amount.dispatchEvent(new Event("change"));
    check(input.value.includes("<lora:first:0.625>") && first===preview.querySelector(".inline-lora-chip"),
        "Weight edits must update notation without replacing the editor or changing the model name");
    const second=preview.querySelector(".inline-lora-chip.lora-insert-text-trigger");
    const phraseWeight=second.querySelector('[aria-label="Trigger weight"]');
    phraseWeight.value="1.3"; phraseWeight.dispatchEvent(new Event("change"));
    check(input.value.endsWith("<trigger::blue:1.3>"), "Earlier length changes must not break other edits");
    const handle=first.querySelector(".inline-lora-drag-handle");
    const from=handle.getBoundingClientRect(), to=second.getBoundingClientRect();
    handle.dispatchEvent(new PointerEvent("pointerdown",{button:0,pointerId:1,clientX:from.x+2,clientY:from.y+2}));
    handle.dispatchEvent(new PointerEvent("pointerup",{button:0,pointerId:1,clientX:to.right-3,clientY:to.top+3}));
    check(input.value==="sky, grass, <trigger::blue:1.3>, <lora:first:0.625>","Drag should update the prompt order");

    typeNotation("sky");
    input.setSelectionRange(input.value.length,input.value.length);
    InlineLora.insert(input,InlineLora.embedding("folder/Soft_Light"));
    const embed=preview.querySelector(".inline-embedding");
    const strength=embed.querySelector('[aria-label="Embedding weight"]');
    check(strength.value==="1" && embed.querySelectorAll("input").length===1 &&
        embed.querySelector(".inline-lora-drag-handle"),"Embedding box must start at 1 and be draggable");
    check(!styles.includes(getComputedStyle(embed).borderInlineStartColor),"Embedding needs its own color");
    strength.value="0.8"; strength.dispatchEvent(new Event("change"));
    check(input.value==="sky, <embedding:folder/Soft_Light:0.8>","Embedding edit must preserve its folder and name");
    const breakText=InlineLora.canonicalizeBreaks("sky BREAK grass; <trigger::KEEP BREAK;INSIDE> BREAK dust\\;grain breakfast");
    check(breakText==="sky; grass; <trigger::KEEP BREAK;INSIDE>; dust\\;grain breakfast",
        "Legacy BREAK must become a semicolon without changing references, literal punctuation or ordinary words");
    typeNotation("sky BREAK");
    check(input.value==="sky BREAK","Wait for a separator or blur before autocorrecting the last word");
    input.setSelectionRange(9,9);
    input.dispatchEvent(new Event("blur"));
    check(input.value==="sky;" && input.selectionStart===4,"Autocorrect on blur must keep the caret at the converted break");
    typeNotation("sky BREAK grass");
    check(input.value==="sky; grass","Autocorrect while typing once BREAK is a complete word");
    negative.value="noise BREAK fog";
    negative.dispatchEvent(new Event("input"));
    check(negative.value==="noise; fog","Negative prompt must autocorrect too");
    const shorthand=document.getElementById("prompt_autoshorthand");
    shorthand.checked=false;
    typeNotation("fire BREAK water; earth");
    input.dispatchEvent(new Event("blur"));
    check(input.value==="fire BREAK water; earth" && InlineLora.canonicalizeBreaks(input.value)===input.value,
        "Disabling Autoshorthand must preserve both legacy BREAK and typed semicolons");
    shorthand.checked=true;
    input.dispatchEvent(new Event("input"));
    check(input.value==="fire; water; earth","Re-enabling Autoshorthand should resume conversion");
    const literal={prompt:"a; <trigger::semi;colon>"};
    InlineLora.apply(literal,[]);
    check(literal.prompt==="a; semi\\;colon","Compiled reference must protect its literal semicolon at conditioning");
    typeNotation("sky, <embedding:folder/Soft_Light:0.8>");
    const embRequest={prompt:input.value,negative_prompt:"<embedding:noise>, <embedding:folder/Soft_Light>"};
    InlineLora.apply(embRequest,[]);
    InlineLora.applyEmbeddings(embRequest,["folder/Soft_Light","other/Soft_Light","noise"]);
    check(embRequest.prompt==="sky, (Soft_Light:0.8)" && embRequest.negative_prompt==="noise, Soft_Light" &&
        embRequest.use_embeddings_model.join()==="folder/Soft_Light,noise" && !embRequest.use_lora_model,
        "Inline embeddings must route to the right prompt and select only the explicit model paths");
    let missing=false;
    try { InlineLora.applyEmbeddings({prompt:"<embedding:missing>"},["noise"]); } catch(error) { missing=error.message.includes("not found"); }
    check(missing,"Unknown embedding names must not silently become text");

    const request={prompt:"fox, <lora:first:0.9>, <trigger:first:red fox:1.3>",
        negative_prompt:"<trigger:second:blur:0.4>",use_lora_model:["first","second"],lora_alpha:[.7,.25]};
    InlineLora.apply(request, ["first","second"]);
    check(request.prompt==="fox, (red fox:1.3)" && request.negative_prompt==="(blur:0.4)" &&
        request.use_lora_model.join()==="first,second" && request.lora_alpha.join()==="0.9,0.25",
        "Adapter strengths and phrase emphasis must be independent");
    const sameModel={prompt:"<trigger:first:one:0.3>, <trigger:first:two:1.4>",use_lora_model:"first",lora_alpha:.7};
    InlineLora.apply(sameModel,["first"]);
    check(sameModel.use_lora_model==="first" && sameModel.lora_alpha===.7 && sameModel.prompt==="(one:0.3), (two:1.4)",
        "Trigger-only should load one adapter at its list weight");
    const invalid={prompt:"<lora:first:0.7>",negative_prompt:"<lora:first:0.9>"};
    let blocked=false;
    try { InlineLora.apply(invalid,["first"]) } catch { blocked=true }
    check(blocked && !invalid.use_lora_model,"Conflicting explicit weights must fail before altering the request");
    typeNotation("blue_sky, @artist_name, <embedding:folder/Soft_Light:1>");
    const awareness=preview.querySelector(".inline-anima-artist");
    check(awareness && awareness.classList.contains("inline-permanent-tag") && awareness.textContent.includes("(inactive)") &&
        awareness.querySelector(".inline-lora-reference-text").textContent==="@artist_name",
        "Non-Anima checkpoints should show the pink awareness box and keep the @");
    stableDiffusionModelField.value="another-checkpoint";
    stableDiffusionModelField.dispatchEvent(new Event("change"));
    const artist=preview.querySelector(".inline-anima-artist");
    check(artist.title.includes("Permanent tag") && !artist.textContent.includes("(inactive)") && artist.textContent.includes("@artist_name") &&
        !artist.querySelector("input") && artist.querySelector(".inline-lora-drag-handle") &&
        !styles.includes(getComputedStyle(artist).borderInlineStartColor),"Anima artist requires its own read-only draggable pink box");
    negative.value="bad_hands @second_artist"; negative.dispatchEvent(new Event("input"));
    check(negative.nextElementSibling.querySelector(".inline-anima-artist"),"Negative Anima prompt must recognize artist references");
    check(InlineLora.prepareArtistPrompt(input.value,true)==="blue sky, @artist_name, <embedding:folder/Soft_Light:1>",
        "Anima normalization must preserve the artist and embedding names");
    check(InlineLora.prepareArtistPrompt(negative.value,true)==="bad hands @second_artist","Artist rules must also apply to the negative prompt");
    check(InlineLora.prepareArtistPrompt(input.value,false)==="blue_sky, artist_name, <embedding:folder/Soft_Light:1>" &&
        InlineLora.prepareArtistPrompt(negative.value,false)==="bad_hands second_artist",
        "Other models must render the artist name as plain text without @ in either prompt");
    check(InlineLora.prepareArtistPrompt("user@example.com \\@literal @artist_name",false)==="user@example.com \\@literal artist_name",
        "Rendering must leave escaped @ and email addresses alone");
    const ordinaryTrigger={prompt:"<trigger::soft_light @artist_name:1.2>"};
    InlineLora.apply(ordinaryTrigger,[],false);
    check(ordinaryTrigger.prompt==="(soft_light artist_name:1.2)","Other models also drop only the artist @ in triggers");
    const mixed={prompt:"<trigger::soft_light @artist_name:1.2>"};
    InlineLora.apply(mixed,[],true);
    check(mixed.prompt==="(soft light @artist_name:1.2)","Anima trigger expansion must observe the same rules");
    stableDiffusionModelField.value="renamed-checkpoint";
    document.dispatchEvent(new Event("refreshModels"));
    check(preview.querySelector(".inline-anima-artist .inline-lora-reference-text").textContent==="@artist_name" &&
        input.value.includes("blue_sky, @artist_name"),
        "Switching away from Anima must leave the pink awareness box and prompt text intact");

    typeNotation("scene, {a|the widest option|mid}, lake");
    const wildcard=preview.querySelector(".inline-wildcard");
    const wildcardSyntax=wildcard.querySelector(".inline-wildcard-syntax");
    const wildcardOptions=wildcard.querySelector(".inline-wildcard-options");
    const shown=()=>wildcard.querySelector(".inline-wildcard-current").textContent;
    const width=wildcard.getBoundingClientRect().width;
    check(shown()==="a" && wildcardSyntax.firstChild.textContent==="{" && wildcardSyntax.lastChild.textContent==="}" &&
        getComputedStyle(wildcardOptions).textAlign==="center","Wildcard should start centered, with both braces visible");
    await delay(1120);
    check(shown()==="the widest option" && Math.abs(wildcard.getBoundingClientRect().width-width)<0.5 &&
        input.value==="scene, {a|the widest option|mid}, lake","Options should rotate without changing width, braces, or source prompt");
    await delay(1000);
    check(shown()==="mid","Wildcard rotation did not advance in order");
    check(InlineLora.resolveWildcards("sky, {a|wide choice|mid}, {day|night}",()=>0.99)==="sky, mid, night",
        "Render must select one option per wildcard without using the preview state");
    check(InlineLora.resolveWildcards("{one\\|two|other}",()=>0)==="one|two","Escaped pipe must be literal");
    const masked=InlineLora.maskWildcards("{a,b} {red|green, blue}|lake");
    check(masked.value.split("|").length===2 && masked.restore(masked.value)==="{a,b} {red|green, blue}|lake",
        "Wildcard alternatives must not enter the legacy top-level pipe or comma expansion");
    const groupSource="(one phrase), ((bold phrase)), (((italic phrase)))";
    typeNotation(groupSource);
    const groups=[...preview.querySelectorAll(".inline-emphasis")];
    const formats=groups.map(group=>getComputedStyle(group.querySelector(".inline-emphasis-text")));
    check(groups.length===3 && formats[0].fontWeight==="400" && formats[0].fontStyle==="normal" &&
        formats[1].fontWeight==="700" && formats[2].fontStyle==="italic" &&
        groups.every(group=>group.querySelector(".inline-lora-drag-handle")) && input.value===groupSource,
        "One box per matching group must preserve the original syntax and show regular, bold and italic text");
    const mixedSource="(boxed(bolded(italicized)))";
    typeNotation(mixedSource);
    const combined=preview.querySelector(".inline-emphasis");
    const runs=[...combined.querySelectorAll(".inline-emphasis-text")];
    const styleOf=run=>[getComputedStyle(run).fontWeight,getComputedStyle(run).fontStyle].join("/");
    check(preview.querySelectorAll(".inline-emphasis").length===1 &&
        runs.map(run=>run.textContent).join("|")==="boxed|bolded|italicized" &&
        runs.map(styleOf).join("|")==="400/normal|700/normal|700/italic" &&
        combined.querySelector(".inline-emphasis-syntax").textContent==="boxedboldeditalicized" && input.value===mixedSource,
        "Nested emphasis must style individual runs and retain its one outer box and original source");
    const weighted="(plain (bold:1.25) and (literal\\:8):0.85)";
    typeNotation(weighted);
    const weightedBox=preview.querySelector(".inline-emphasis-syntax");
    check([...weightedBox.querySelectorAll(".inline-emphasis-weight")].map(el=>el.textContent).join("|")===":1.25|:0.85" &&
        !/[()]/.test(weightedBox.textContent) && weightedBox.textContent.includes("literal\\:8") &&
        input.value===weighted, "Grouped preview must hide parentheses and show explicit numeric weights only");
    typeNotation("(((first)(second)))");
    const siblings=[...preview.querySelectorAll(".inline-emphasis-text")];
    check(preview.querySelectorAll(".inline-emphasis").length===1 &&
        siblings.map(run=>run.textContent).join("|")==="first|second" &&
        siblings.every(run=>styleOf(run)==="700/italic"),
        "Sibling italic runs must inherit the containing bold scope in one box");
    typeNotation("((with <embedding:folder/Soft_Light:1> and {x|y})), tail");
    const enclosing=preview.querySelector(".inline-emphasis");
    check(enclosing.querySelector(".inline-wildcard") && enclosing.querySelector(".inline-embedding"),
        "Existing reference boxes should remain available inside emphasis");
    const nestedWeight=enclosing.querySelector('input[aria-label="Embedding weight"]');
    nestedWeight.value="0.75"; nestedWeight.dispatchEvent(new Event("change"));
    check(enclosing.title==="((with <embedding:folder/Soft_Light:0.75> and {x|y}))",
        "Editing a nested box must update the outer group's source range");
    typeNotation("\\(literal\\), (unfinished");
    check(!preview.querySelector(".inline-emphasis"),"Escaped and open parentheses should remain plain text");
    const online=authRequest.find(([u])=>u.startsWith("https://civitai.com/"));
    check(online[0].endsWith(responses.first) && online[1].credentials==="omit" && online[1].referrerPolicy==="no-referrer","Only the hash should be sent to Civitai");
    await choose("stale"); await choose("offline"); await delay(275);
    check(buttons().join()==="offline local" && wrap().textContent.includes("No matching Civitai model."),"Local fallback failed or stale results leaked");
    const tools=document.getElementById("tools-model"), keywords=document.getElementById("tools-keywords");
    window.LoraTriggerSuggestions.bind({anchor:keywords,source:tools,getSelected:()=>[tools.value],destination:()=>keywords,separator:"\n"});
    tools.value="tools"; tools.dispatchEvent(new Event("change")); await delay(100);
    check(keywords.value==="Saved","LoRA Tools overwrote existing keywords");
    keywords.nextElementSibling.querySelector("button").click();
    check(keywords.value==="Saved\nMatching","LoRA Tools should append separate keyword lines");
    await fetch("/report",{method:"POST",body:"ok"});
})().catch(e=>fetch("/report",{method:"POST",body:e.message+"\n"+e.stack}));
</script>"""


@unittest.skipUnless(shutil.which("firefox"), "Firefox is required")
class LoRATriggerSuggestions(unittest.TestCase):
    def test_selection_sources_and_prompt_insertion(self):
        index = (UI / "index.html").read_text()
        self.assertLess(index.index("media/js/main.js"), index.index("media/js/lora-trigger-suggestions.js"))
        from html.parser import HTMLParser
        sources = []
        class Scripts(HTMLParser):
            def handle_starttag(self, tag, attributes):
                if tag == "script":
                    sources.append(dict(attributes).get("src", ""))
        Scripts().feed(index)
        for name in ("parameters", "auto-save", "searchable-models", "inline-lora", "main", "dnd"):
            self.assertTrue(any(src and src.split("?")[0] == f"media/js/{name}.js" for src in sources), name)
        parameters = (UI / "media/js/parameters.js").read_text()
        setting = parameters.split('id: "prompt_autoshorthand",', 1)[1].split("},", 1)[0]
        self.assertIn("default: true", setting)
        preferences = (UI / "media/js/auto-save.js").read_text()
        self.assertIn('"prompt_autoshorthand"', preferences.split("const GLOBAL_SETTINGS", 1)[1].splitlines()[0])
        self.assertIn('id="embeddings-button"', index)
        self.assertIn('id="negative-embeddings-button"', index)
        bootstrap = (UI / "plugins/ui/lora_plugin/lora-settings.plugin.js").read_text()
        self.assertNotIn("embedding-sets.plugin.html", bootstrap)
        self.assertNotIn("positive-embeddings.plugin.html", bootstrap)
        self.assertNotIn("negative-embeddings.plugin.html", bootstrap)
        main = (UI / "media/js/main.js").read_text()
        self.assertIn("InlineLora.insert(field, InlineLora.embedding(path))", main)
        self.assertNotIn("hiddenPositivePromptField", main)
        self.assertNotIn("hiddenNegativePromptField", main)
        done = Event()
        result = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if self.path in ASSETS:
                    data = (UI / "media" / ASSETS[self.path]).read_bytes()
                    mime = "text/css" if self.path.endswith(".css") else "text/javascript"
                elif self.path == "/":
                    data, mime = HTML.encode(), "text/html"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                result.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
                self.send_response(204)
                self.end_headers()
                done.set()

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, TemporaryDirectory() as temp:
            Thread(target=server.serve_forever, daemon=True).start()
            browser = subprocess.Popen(["firefox", "--headless", "--no-remote", "--profile", temp,
                                        f"http://127.0.0.1:{server.server_port}/"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                self.assertTrue(done.wait(22), result)
                self.assertEqual(result, ["ok"])
            finally:
                browser.terminate()
                try:
                    browser.wait(5)
                except subprocess.TimeoutExpired:
                    browser.kill()
                    browser.wait()
                server.shutdown()


if __name__ == "__main__":
    unittest.main()

