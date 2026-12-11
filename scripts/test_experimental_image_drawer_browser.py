#!/usr/bin/env python3
"""Headless browser fixture: real drawer UI, intentionally mocked processing/owner storage."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import base64
import struct
import zlib
import json
from pathlib import Path
import subprocess
import tempfile
from threading import Event, Thread

ROOT = Path(__file__).resolve().parents[1]
BODY = r"""<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/media/css/experimental-image-drawer.css">
<main id="experimental-image-drawer"></main>
<script>
const png = "data:image/png;base64,#__PNG__#";
const png2 = "data:image/png;base64,#__PNG2__#";
let unchanged = false;
let modelsCache = {models:[{model:"example-wd",tags:["wd14-tagger"]},{model:"example-esrgan",tags:["realesrgan"]}]};
const filters=[], transfers=[], editCalls=[];
let editAvailable = true, resolveEdit = null, deferEdit = false;
window.EDExperimentalAdvancedBackend = {
 capabilities: async mode => {
  if (mode !== "image" || !editAvailable) return {available:false,reason:"No installed image editing model."};
  return {available:true,models:[{id:"editor",label:"Fixture editor",parameters:[
   {id:"quality",label:"Quality",type:"number",default:2,min:1,max:4,step:1},
   {id:"tone",label:"Tone",type:"select",options:[{value:"warm",label:"Warm"},{value:"cool",label:"Cool"}],default:"warm"},
  ]}]};
 },
 image: async request => {
  editCalls.push(request);
  if (deferEdit) await new Promise(resolve => {resolveEdit = resolve;});
  return {blob:await (await fetch(png2)).blob()};
 },
};
const setMode = mode => document.dispatchEvent(new CustomEvent("ed:experimental-advanced-mode",{detail:{mode}}));
let stored=[], mockSaveCount=0;
const SD={filter: async body=>{filters.push(body);return {status:"succeeded",output:[body.filter==="realesrgan"&&!unchanged ? png2 : png]}}};
window.EDTextProcessing={requestInsertion: async (...args)=>{transfers.push(args);return true}};
window.EDExperimentalStorage={
 list:async bucket=>stored.filter(i=>i.bucket===bucket),
 put:async(bucket,record)=>{stored.push({...record,bucket});mockSaveCount++},
 getBlob:async(bucket,id)=>stored.find(i=>i.bucket===bucket&&i.id===id).blob,
};
</script><script src="/media/js/experimental-image-drawer.js"></script>
<script>
const check = (x,msg)=>{if(!x)throw Error(msg)};
const click = (name, root = document) => {
 const button = [...root.querySelectorAll("button")].find(b=>b.textContent.trim()===name);
 if (!button) throw Error("Missing button: "+name);
 button.click();
};
const wait = async (fn) => {
 for(let i=0;i<100;i++){ const value=fn();if(value)return value; await new Promise(r=>setTimeout(r,30));}
 throw Error("Timed out: "+document.body.innerText);
};
const has = (name) => [...document.querySelectorAll("button")].some(b=>b.textContent.trim()===name);
const selectInput = (title) => [...document.querySelectorAll("label")].find(x=>x.firstChild?.textContent===title)?.querySelector("input,select");
(async()=>{
 check(!has("WD Tagger"),"Tools before load");
 let blob=await (await fetch(png)).blob();
 await EDExperimentalImage.load({id:"source",name:"Original",blob});
 check(has("SAM")&&has("WD Tagger"),"Tools not revealed");
 click("SAM");
 check(document.body.innerText.includes("only accepts a point or box"),"SAM falsely configured");
 click("Scrap");
 click("WD Tagger");
 check(!has("SAM")&&selectInput("Tagger model").value==="example-wd","WD settings/capability");
 selectInput("General threshold").value="0.41";
 click("Generate");await wait(()=>has("Prepend"));
 document.querySelector("textarea").value="reviewed tags";
 click("Prepend");await wait(()=>has("SAM"));
 check(JSON.stringify(transfers)==='[["reviewed tags","prepend"]]',"Did not call explicit transfer");
 unchanged=true;click("Upscale");click("Submit");
 await wait(()=>document.body.innerText.includes("did not return the requested upscale dimensions"));
 check(!has("Adopt"),"An unchanged-size output can be adopted");click("Scrap");unchanged=false;
 click("Upscale");click("Submit");await wait(()=>has("Adopt"));
 check(document.querySelectorAll("#experimental-image-drawer img").length===2,"No comparison");
 click("Scrap");check(EDExperimentalImage.getInput().id==="source","Scrap replaced source");
 click("Upscale");click("Submit");await wait(()=>has("Adopt"));click("Adopt");
 check(EDExperimentalImage.getInput().id!=="source"&&EDExperimentalImage.getInput().source.id==="source","Adoption mutated source");
 click("Face Correction");
 check(document.body.innerText.includes("does not apply GFPGAN"),"Face capability not explicit");click("Scrap");
 const before = EDExperimentalImage.getInput().id;
 click("Pre-process");
 selectInput("High threshold").value="0.2";selectInput("Low threshold").value="0.1";
 click("Submit");await wait(()=>has("Save to ControlNet"));click("Scrap");
 check(mockSaveCount===0,"Scrap persisted an intermediate");
 click("Pre-process");
 selectInput("High threshold").value="0.22";selectInput("Low threshold").value="0.11";
 click("Submit");await wait(()=>has("Save to ControlNet"));click("Save to ControlNet");await wait(()=>has("Load ControlNet"));
 check(EDExperimentalImage.getInput().id===before&&EDExperimentalImage.getInput().controlNet===null,"Save changed active state");
 check(mockSaveCount===1&&stored[0].preprocessor==="canny"&&stored[0].args.high===0.22,"Metadata did not persist");
 check(filters.every(f=>f.temporary_output&&f.save_to_disk_path===null),"Filter didn't opt out of gallery");
 check(filters.at(-1).filter_params.controlnet_canny.ed_controlnet_strict,"Native strict flag missing");
 stored.push({...stored[0], id:"second", preprocessor:"older-preprocessor", name:"Second"});
 click("Load ControlNet");await wait(()=>document.querySelectorAll("dialog details").length===2);
 document.querySelectorAll("dialog details")[0].open=true;click(stored[0].name, document.querySelector("dialog"));
 await wait(()=>EDExperimentalImage.getInput()?.controlNet?.preprocessor==="canny");
 click("Load ControlNet");await wait(()=>document.querySelectorAll("dialog details").length===2);
 document.querySelectorAll("dialog details")[1].open=true;click("Second", document.querySelector("dialog"));
 await wait(()=>EDExperimentalImage.getInput()?.controlNet?.id==="second");
 check(EDExperimentalImage.getInput().preprocessor==="older-preprocessor","Associated preprocessor not selected");
 document.dispatchEvent(new Event("ed:experimental-owner-changed"));
 check(EDExperimentalImage.getInput()===null,"Owner boundary kept existing image");
 await EDExperimentalImage.load({id:"initial-edit",name:"Edit source",blob});
 check(!has("Image Editing"), "Edit shown outside Image Editing mode");
 setMode("image-editing");
 check(has("Image Editing"), "Edit mode not revealed");
 editAvailable=false;
 click("Image Editing");
 await wait(()=>document.body.innerText.includes("No installed image editing model"));
 click("Submit image edit");check(editCalls.length===0&&!has("Adopt"),"Unavailable editing fabricated a result");
 click("Collapse Image Editing");editAvailable=true;click("Image Editing");
 const editText=()=>document.querySelector("#experimental-image-drawer textarea");
 editText().value="Make this blue";editText().dispatchEvent(new Event("input"));
 const gear=()=>document.querySelector('[aria-label="Image editing model settings"]');
 gear().click();await wait(()=>selectInput("Editing model")?.value==="editor");
 selectInput("Quality").value="4";selectInput("Quality").dispatchEvent(new Event("input"));
 selectInput("Tone").value="1";selectInput("Tone").dispatchEvent(new Event("input"));
 click("Collapse Image Editing");click("Image Editing");
 await wait(()=>selectInput("Quality")?.value==="4");
 check(editText().value==="Make this blue"&&selectInput("Tone").value==="1","Collapse lost compatible draft");
 click("Submit image edit");await wait(()=>has("Archive for Later"));
 check(editCalls[0].image===blob&&editCalls[0].instruction==="Make this blue"&&editCalls[0].model==="editor"
   &&JSON.stringify(editCalls[0].parameters)===JSON.stringify({quality:4,tone:"cool"}),"Edit passed wrong request");
 check(document.querySelectorAll("#experimental-image-drawer img").length===2,"No editing comparison");
 click("Archive for Later");
 check(EDExperimentalImage.getInput().id==="initial-edit"&&mockSaveCount===1,"Archive replaced image or touched persistent storage");
 click("Image Editing");await wait(()=>selectInput("Editing model"));click("Submit image edit");
 await wait(()=>has("Adopt"));click("Adopt");
 const adopted=EDExperimentalImage.getInput();
 check(adopted.id!=="initial-edit"&&adopted.source.blob===blob,"Edit mutated original");
 click("Image Editing");await wait(()=>selectInput("Editing model"));click("Submit image edit");
 await wait(()=>has("Adopt"));click("Scrap");
 check(editCalls[2].image===adopted.blob&&EDExperimentalImage.getInput().id===adopted.id,"Iteration or scrap changed wrong asset");
 deferEdit=true;click("Image Editing");await wait(()=>selectInput("Editing model"));click("Submit image edit");
 await wait(()=>resolveEdit);document.dispatchEvent(new Event("ed:experimental-owner-changed"));
 check(editCalls[3].signal.aborted,"Owner switch failed to cancel edit");
 resolveEdit();await new Promise(resolve=>setTimeout(resolve,50));check(!has("Adopt")&&EDExperimentalImage.getInput()===null,"Late edit crossed owner");
 await EDExperimentalImage.load({id:"new-owner",name:"New owner",blob});
 click("Image Editing");check(editText().value==="","Owner inherited edit draft");
 setMode("image");check(!has("Image Editing")&&!editText(),"Mode exit left editing open");
 return {ok:true,tagCalls:1,filterCalls:filters.length,imageEditCalls:editCalls.length};
})().then(r=>fetch("/result",{method:"POST",body:JSON.stringify(r)}),e=>fetch("/result",{method:"POST",body:JSON.stringify({error:String(e),stack:e.stack})}));
</script>"""


def tiny_png(size):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    binary = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B",size,size,8,2,0,0,0))
    binary += chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\x00\x00" * size) * size)) + chunk(b"IEND", b"")
    return base64.b64encode(binary).decode()


def run():
    done, result, tag_requests = Event(), {}, []
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(BODY.replace("#__PNG__#", tiny_png(1)).replace("#__PNG2__#", tiny_png(2)).encode())
            else:
                super().do_GET()

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tag":
                tag_requests.append(data)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"tags":"simulated fixture tags"}')
            else:
                result.update(data)
                self.send_response(204)
                self.end_headers()
                done.set()

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(ROOT/"ui"))) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory(prefix="ed-image-fixture-") as profile:
            process = subprocess.Popen(["firefox", "--headless", "--no-remote", "--profile", profile,
                f"http://127.0.0.1:{server.server_port}/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                if not done.wait(45):
                    raise RuntimeError("Browser fixture did not report")
            finally:
                process.terminate()
                try:
                    process.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        server.shutdown()
    assert result.get("ok"), result
    assert len(tag_requests) == 1 and tag_requests[0]["model"] == "example-wd" and tag_requests[0]["threshold"] == 0.41
    return result


if __name__ == "__main__":
    print(run())
