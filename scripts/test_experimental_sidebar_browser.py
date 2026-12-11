#!/usr/bin/env python3
"""Exercise the NVMe rail scripts in Firefox using the real HTML and tab handlers.

The fixture omits app startup and inference; it does not need a running backend.
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Event, Thread

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("experimental-text-entries", "navigation-sidebar", "latest-generation", "text-processing",
           "workflow-mode", "output-gallery")
JS = r"""
(async () => {
 const $ = id => document.getElementById(id), checks = [];
 const assert = (value, label) => { if (!value) throw Error(label); checks.push(label); };
 async function until(fn, label) {
   for (let i=0;i<120;i++) { const result=fn(); if(result) return result; await new Promise(r=>setTimeout(r,25)); }
   throw Error("Timed out: "+label);
 }
 const open = node => node.dispatchEvent(new KeyboardEvent("keydown",{bubbles:true,key:"Enter"}));
 const modeButton = $("experimental-workflow-mode"), menu = $("experimental-workflow-menu");
 const pref = $("experimental-sidebar-setting"), nav = $("experimental-left-sidebar"), tabs=$("tab-container");
 const text = $("tab-text-processing"), close = $("experimental-nav-toggle");
 const panels = () => [...document.querySelectorAll("#text-processing-drawers [data-role].experimental-text-drawer")];
 async function role(id, label) {
   if (!$("tab-content-text-processing").classList.contains("active")) open(text);
   const chooser = $("experimental-nav-subpage-list");
   const btn = await until(() => [...chooser.querySelectorAll("button strong")].find(x => x.lastChild?.textContent === label)?.closest("button"),label);
   btn.click();
   return until(() => panels().find(x=>x.dataset.role===id&&!x.hidden),label+" panel");
 }
 async function choose(id) {
   modeButton.click();
   const option = await until(()=> !menu.hidden && menu.querySelector('[data-mode="'+id+'"]'),"output "+id);
   option.click();
   await until(()=>menu.hidden,"close output menu");
 }
 const entry = (panel, text) => {
   panel.querySelector("button[aria-label^=Add]").click();
   const input=[...panel.querySelectorAll("textarea")].at(-1);
   input.value=text; input.dispatchEvent(new Event("input",{bubbles:true})); return input;
 };
 const idFor = el => el.closest("li").dataset.entryId;
 assert(nav.hidden && !pref.checked && tabs.parentNode.id==="top-nav","Legacy remains default; original tab container stays on top");
 pref.click();
 await until(()=>text.hasAttribute("tabindex"),"visible keyboard bookmark");
 assert(!nav.hidden && text.parentNode===tabs && !text.hidden,"Existing toggle moves one tab container");
 assert($("experimental-nav-toolbar").children[0]===close &&
        $("experimental-nav-toolbar").children[1]===modeButton,"Retract and output occupy the first two bookmarks");
 let panel=await role("positive","Positive Prompt");
 assert(panel.querySelector("h2").firstElementChild.textContent==="+" &&
        panel.querySelector("hr").nextElementSibling.matches("button"),"Nested handle is icon-first and plus follows divider");
 const one=entry(panel,"first"), two=entry(panel,"second"), id1=idFor(one), id2=idFor(two);
 const transfer=new DataTransfer(), drag=two.closest("li").querySelector("[draggable=true]"), target=one.closest("li");
 drag.dispatchEvent(new DragEvent("dragstart",{bubbles:true,dataTransfer:transfer}));
 target.dispatchEvent(new DragEvent("drop",{bubbles:true,dataTransfer:transfer,clientY:target.getBoundingClientRect().top+1}));
 drag.dispatchEvent(new DragEvent("dragend",{bubbles:true,dataTransfer:transfer}));
 assert(idFor(panel.querySelector("textarea"))===id2 && window.EDTextProcessing.getInput(id1).text==="first",
        "Drag/order changes DOM order without altering ID references");
 const second=panel.querySelector("li");
 second.querySelector("[aria-label='Move entry down']").click();
 assert(idFor(panel.querySelector("textarea"))===id1,"Keyboard-accessible reorder works");
 close.click();
 await until(()=>$("tab-latest-generation").classList.contains("active"),"retract shelf");
 assert(panels().every(p=>p.hidden) && !nav.hidden && window.EDTextProcessing.getInput(id2).text==="second",
        "Retract-all closes nested drawers but retains content and rail");
 const imageOrder = [...tabs.children].map(x=>x.id).join(",");
 for(const mode of ["video","animation","text","image"]) {
   await choose(mode);
   assert(!text.hidden && window.EasyDiffusionWorkflow.getContext().mode===mode &&
          window.EDTextProcessing.getInput(id1).text==="first","Text and reference survive " + mode);
   if(mode==="video") assert([...tabs.children].map(x=>x.id).join(",")===imageOrder,"Mode keeps the established primary wall order");
 }
 for(const [id,label] of [["negative","Negative Prompt"],["neutral","Neutral"],["edit","Edit"]]) {
   const p=await role(id,label);
   const input=entry(p,label);
   assert(window.EDTextProcessing.getInput(idFor(input)).role===id,"Independent entry in "+label);
   close.click();
   await until(()=>$("tab-latest-generation").classList.contains("active"),"retract "+label);
 }
 panel=await role("positive","Positive Prompt");
 panel.querySelector("li [aria-label='Delete entry']").click();
 assert(window.EDTextProcessing.getInput(id1)===null && window.EDTextProcessing.getInput(id2).text==="second",
        "Deleting one entry leaves other IDs intact");
 pref.click();
 assert(nav.hidden && tabs.parentNode.id==="top-nav" && text.hidden && $("tab-main").classList.contains("active"),
        "Turning off restores the legacy layout and Generate tab");
 return {checks};
})().then(result => fetch("/result",{method:"POST",body:JSON.stringify(result)}),
          error => fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""


def run(firefox, width):
    ui = ROOT / "ui"
    html = (ui / "index.html").read_text()
    html = re.sub(r"<script\b[^>]*>.*?</script\s*>", "", html, flags=re.S | re.I)
    html = html.replace('style="visibility:hidden;"', "")
    main = (ui / "media/js/main.js").read_text()
    adapter = main[main.index("var tabElements = []"):main.index("function isTabActive")]
    adapter += '\n;document.querySelectorAll("#tab-container > .tab").forEach(linkTabContents)'
    html = html.replace("</body>", f"<script>{adapter}</script>" +
           "".join(f'<script src="/media/js/{s}.js"></script>' for s in SCRIPTS) +
           f"<script>{JS}</script></body>", 1)
    done = Event()
    result = {}

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = html.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            else:
                super().do_GET()
        def do_POST(self):
            if self.path != "/result":
                self.send_error(404)
                return
            result.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            done.set()
        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(ui))) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory(prefix="ed-firefox-test-") as profile:
            profile_path = Path(profile)
            (profile_path / "user.js").write_text(
                'user_pref("ui.prefersReducedMotion", 1);\n'
                f'user_pref("layout.css.devPixelsPerPx", "1.0");\n'
            )
            with (profile_path / "firefox.log").open("w+") as log:
                process = subprocess.Popen(
                    [firefox, "--headless", "--no-remote", "--profile", profile, "--width", str(width),
                     "--height", "840", f"http://127.0.0.1:{server.server_port}/"],
                    stdout=log, stderr=subprocess.STDOUT
                )
                try:
                    if not done.wait(45):
                        log.seek(0)
                        raise RuntimeError("Firefox fixture did not report: " + log.read()[-3000:])
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        server.shutdown()
    if "error" in result:
        raise AssertionError(result)
    return result["checks"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--firefox", default="firefox")
    parser.add_argument("--width", default=1280, type=int)
    args = parser.parse_args()
    for check in run(args.firefox, args.width):
        print("PASS", check)
