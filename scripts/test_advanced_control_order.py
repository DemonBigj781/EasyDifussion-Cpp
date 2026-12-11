"""Browser regression for the editable, non-executing advanced control order."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest

UI = Path(__file__).resolve().parents[1] / "ui"
ASSETS = {"/main.css": "css/main.css", "/flow.css": "css/advanced-controls.css",
          "/utils.js": "js/utils.js", "/flow.js": "js/advanced-controls.js"}
HTML = """<!doctype html><meta charset=utf-8>
<link rel="stylesheet" href="/main.css"><link rel="stylesheet" href="/flow.css">
<nav class="tab-container"><button id="tab-main" class="tab active">Generate</button></nav>
<main id="tab-content-wrapper"><input id="stable_diffusion_model" data-path="demo-sd15"><div id="sdkit3-controlnet-panel"><div id="controlnet-unified-content"><select id="controlnet_mode"><option value="off">Off</option><option value="advanced">Advanced</option></select></div></div></main>
<script>
let modelsDB = {
    "stable-diffusion":{"demo-sd15":{tags:["sd15"]}},
    "controlnet":{"edge-sd15":{tags:["sd15"]},"edge-SDXL":{tags:["sdxl"]}},
    "uni-controlnet":{"example-uni":{tags:[]}},
    "controlnet-union":{"example-union":{tags:[]}},
    "vae":{"sdxl-vae":{tags:["vae_xl"]},"v1-vae":{tags:["vae_v1"]},"unknown-vae":{tags:[]}},
    "latent-interposer":{"v1-to-xl":{},"xl-to-v1":{}}
};
const panel = document.getElementById("sdkit3-controlnet-panel");
const check = (ok,msg) => {if(!ok) throw Error(msg)};
const main = document.querySelector("main");
const report = body => fetch("/report",{method:"POST",body});
window.controlNetModeController = {
    mode:"off", register(mode,button){this.shortcut=button},
    registerValidator(mode,validate){this.validator=validate},
    select(mode){this.mode=mode;panel.dispatchEvent(new Event("controlnetModeChanged"))}
};
function linkTabContents(tab){
    tab.addEventListener("click",()=> {
        for (const other of document.querySelectorAll(".tab")) other.classList.toggle("active",other===tab);
        for (const c of main.querySelectorAll(".tab-content")) c.classList.toggle("active",c.id==="tab-content-"+tab.id.slice(4));
    });
}
linkTabContents(document.getElementById("tab-main"));
document.getElementById("controlnet_mode").addEventListener("change",e=>window.controlNetModeController.select(e.target.value));
</script><script src="/utils.js"></script><script src="/flow.js"></script>
<script>
(async () => {
    const tab = document.getElementById("tab-advanced-controls"), controller=window.controlNetModeController;
    check(tab && getComputedStyle(tab).display==="none", "Preview tab should start hidden in Off mode");
    const mode = document.getElementById("controlnet_mode");
    mode.value="advanced"; mode.dispatchEvent(new Event("change"));
    check(tab.classList.contains("active"), "Selecting Advanced should open the queue");
    document.getElementById("tab-main").click();
    controller.shortcut.querySelector("button").click();
    check(tab.classList.contains("active"), "Generate shortcut should reopen the preview");
    check(controller.validator().includes("preview"), "Advanced preview must not submit a render");
    const picker=document.getElementById("control-flow-type"), list=document.querySelector(".control-flow-queue");
    const add=document.querySelector(".control-flow-add button");
    const select=(el,v)=>{el.value=v;el.dispatchEvent(new Event("change"));};
    const append=kind=>{select(picker,kind);add.click()};
    const rows=()=>Array.from(list.children);
    const models=i=>Array.from(rows()[i].querySelector("select").options).map(o=>o.value);
    const stage=document.querySelector(".control-flow-stages");
    check(stage.children.length===7 && stage.children[3].textContent.includes("Sampler compatibility"),"Missing separate sampler correction stage");
    append("controlnet"); append("latent_interposer"); append("union"); append("latent_interposer");
    select(rows()[0].querySelector("select"),"edge-sd15");
    select(rows()[1].querySelector("select"),"sdxl-vae");
    check(!models(1).includes("unknown-vae"),"Unclassified VAE should not be offered");
    check(models(2).includes("example-union"),"ControlV must update subsequent control format");
    select(rows()[2].querySelector("select"),"example-union");
    select(rows()[3].querySelector("select"),"v1-vae");
    check(stage.children[3].textContent.includes("No conversion"),"Intermediate return to native format should not need correction");
    rows()[3].querySelector(".control-flow-reorder button:last-child").click();
    check(stage.children[3].textContent.includes("SDXL → SD 1.x"),"Sampler correction must stay outside the editable queue");
    rows()[1].querySelector("input[type=checkbox]").click();
    check(rows()[1].textContent.includes("Skipped") && !models(2).includes("example-union") ||
          rows()[1].textContent.includes("Skipped") && rows()[2].querySelector("select option:checked").textContent.includes("incompatible"),
          "Skipped ControlV cannot advance the latent format");
    rows()[1].querySelector("input[type=checkbox]").click();
    rows()[2].querySelector(".control-flow-reorder button").click();
    check(rows()[1].querySelector("h4").textContent.includes("ControlNet Union"),"Move up did not change order");
    for (const width of [300, 420, 960]){
        main.style.width=width+"px";
        const root=document.querySelector(".advanced-control-flow");
        check(root.clientWidth>=root.scrollWidth,"Layout overflows at "+width);
    }
    controller.select("off");
    check(getComputedStyle(tab).display==="none" && document.getElementById("tab-main").classList.contains("active"),"Leaving Advanced should return to Generate");
    await report("ok");
})().catch(e=>report(e.stack));
</script>"""


@unittest.skipUnless(shutil.which("firefox"), "Firefox is required")
class AdvancedControlOrder(unittest.TestCase):
    def test_queue_order_and_formats_in_firefox(self):
        index = (UI / "index.html").read_text()
        self.assertLess(index.index("media/js/main.js"), index.index("media/js/advanced-controls.js"))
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

