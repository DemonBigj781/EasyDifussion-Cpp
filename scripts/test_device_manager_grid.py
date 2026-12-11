"""Browser fixture for the demo and signed-in Device Manager layout."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Event, Thread
import unittest

ROOT = Path(__file__).resolve().parents[1] / "ui"
ASSETS = {
    "/grid.css": ("media/css/device-manager.css", "text/css"),
    "/app.css": ("media/css/main.css", "text/css"),
    "/demo.js": ("media/js/demo-admin.js", "text/javascript"),
    "/routing.js": ("plugins/ui/image_plugin/native-device-routing.plugin.js", "text/javascript"),
}
HTML = """<!doctype html><meta charset=utf-8><link rel=stylesheet href=/app.css><link rel=stylesheet href=/grid.css>
<main></main><div id="system-settings"><div id="system-settings-table"></div></div><script>
const demo = location.search === "?demo";
const report = body => fetch("/report", {method:"POST",body:JSON.stringify({demo,...body})});
window.modelsDB = {"stable-diffusion": {DreamShaper: {tags:["sd15"]}}};
const check = (condition, info) => {if (!condition) throw Error(info)};
window.createTab = ({content}) => document.querySelector("main").append(content);
const network = window.fetch.bind(window);
let saved;
window.fetch = (url, options) => url === "/device-profiles" && options?.method === "POST"
    ? (saved=JSON.parse(options.body), Promise.resolve(new Response("{}")))
    : url === "/auth/status"
    ? Promise.resolve(new Response(JSON.stringify(demo ? {demo:true,access_level:-1}
        : {authenticated:true,user:{access_level:1}})))
    : network(url, options);
window.addEventListener("error", e => report({error:e.message}));
(async () => {
    const load = document.createElement("script");
    load.src = demo ? "/demo.js" : "/routing.js";
    await new Promise((ok, no) => {load.onload=ok;load.onerror=no;document.head.append(load)});
    if (demo) await DemoAdmin.init();
    const ready = () => document.querySelector(".device-manager-filters") && document.querySelectorAll(".device-manager-table").length === 7;
    for (let i=0; i<100 && !ready(); i++) await new Promise(r=>setTimeout(r,25));
    check(ready(), "Missing layout grids");
    const main = document.querySelector("main");
    const filters = document.querySelector(".device-manager-filters");
    const [table, compute, vaeLoader, vae, latent, controls, other] = document.querySelectorAll(".device-manager-table");
    const advanced=document.getElementById(demo ? "demo-advanced-configuration" : "advanced-device-configuration");
    check(advanced?.getAttribute("role")==="switch" && !advanced.checked, "Advanced configuration must default off");
    if (!demo) check(advanced.closest("#system-settings"), "Advanced Configuration must be in Settings");
    const visible = table => Boolean(table.getClientRects().length);
    const setAdvanced = value => {advanced.checked=value; advanced.dispatchEvent(new Event("change"));};
    const heading = table => table.tHead.rows[0].cells[1].textContent;
    check(!visible(table) && !visible(vaeLoader) && heading(compute)==="Load & run on" &&
          heading(vae)==="Load & run on" && compute.querySelector("tbody label").textContent==="Checkpoint / KSampler",
          "Basic configuration should show one choice per component");
    setAdvanced(true);
    check(visible(table) && visible(vaeLoader) && !saved, "Switch failed to reveal placement or attempted a backend write");
    const cards = [...table.tBodies[0].rows, ...compute.tBodies[0].rows, ...vaeLoader.tBodies[0].rows, ...vae.tBodies[0].rows, ...latent.tBodies[0].rows, ...controls.tBodies[0].rows, ...other.tBodies[0].rows];
    check(vae.getAttribute("aria-label")==="VAE processing", "Missing VAE processing section");
    check(vaeLoader.tHead.rows[0].cells[1].textContent==="Load into" && vae.tHead.rows[0].cells[1].textContent==="Run on", "VAE placement and usage must be separate");
    check(vae.tBodies[0].rows.length===3 && !vae.textContent.toLowerCase().includes("interposer"), "VAE processing should contain only VAE roles");
    check(latent.getAttribute("aria-label")==="Latent interposer models" && latent.tBodies[0].rows.length===2 &&
          [...latent.tBodies[0].rows].every(row=>row.querySelector("label").textContent.endsWith("latent interposer")), "Latent interposers need a separate model group");
    for (const section of [vaeLoader, vae]) {
        const intermediate = section.tBodies[0].rows[1];
        check(intermediate.querySelector("label").textContent==="Intermediary VAE", "Missing intermediary VAE");
        check(intermediate.querySelector("select").disabled===!demo, "Pending intermediary must not write a live setting");
    }
    check([...document.querySelectorAll(".device-manager-section-note")].some(note => note.textContent.includes("Control VAE is the target VAE")), "Missing Control VAE definition");
    check(![...other.rows].some(row=>row.textContent.includes("VAE decoding")), "VAE routing leaked into another section");
    check(table.getAttribute("aria-label")==="Main Loader" && table.tBodies[0].rows.length===2, "Missing Main Loader");
    check(table.tHead.rows[0].cells.length===2 && other.tHead.rows[0].cells.length===2, "Expected Module and Device column headers");
    const clip=table.tBodies[0].rows[1];
    check(table.tHead.rows[0].cells[1].textContent==="Load into" && compute.tHead.rows[0].cells[1].textContent==="Run on",
          "Loading and processing are not separate");
    check(compute.tBodies[0].rows[0].textContent.includes("KSampler"), "KSampler must be in processing");
    check(clip.cells[0].textContent.includes("CLIP") && clip.cells[0].textContent.includes("separate file"), "Missing separate CLIP route");
    const controlRows = [...controls.tBodies[0].rows];
    check(controlRows.map(row=>row.querySelector("label").textContent).join("/") === "ControlNet/Uni-ControlNet/ControlNet Union/Lite/IP-Adapter",
          "Expected five separate control processor rows");
    check(![...other.tBodies[0].rows].some(row=>/ControlNet|IP.Adapter/.test(row.querySelector("label").textContent)),
          "Control processors must not be duplicated in Other");
    const controlSelects=controlRows.map(row=>row.querySelector("select"));
    check(cards.length === (demo ? 18 : 22), "Missing device selectors");
    for (const width of [260, 340, 745, 940]) {
        main.style.width = width+"px";
        const columns = el => getComputedStyle(el).gridTemplateColumns.split(" ").length;
        check(columns(filters)===3, "Expected three filters above the divider at "+width);
        check(filters.scrollWidth===filters.clientWidth && table.scrollWidth===table.clientWidth && compute.scrollWidth===compute.clientWidth && vaeLoader.scrollWidth===vaeLoader.clientWidth && vae.scrollWidth===vae.clientWidth && latent.scrollWidth===latent.clientWidth && controls.scrollWidth===controls.clientWidth && other.scrollWidth===other.clientWidth, "Layout overflow at "+width);
        const divider=demo ? table.closest(".device-manager-assignments-divider") : document.getElementById("device-profile-controls");
        check(getComputedStyle(divider).borderTopWidth==="1px", "Missing horizontal divider");
        check(columns(divider)===(width===940 ? 2 : 1), "Wrong advanced layout at "+width);
        const group = table => table.closest(".device-manager-placement, .device-manager-processing");
        for (const [placement, processing] of [[table, compute], [vaeLoader, vae]]) {
            const left = group(placement).getBoundingClientRect(), right = group(processing).getBoundingClientRect();
            check(width===940 ? left.top===right.top && left.right<right.left : left.left===right.left && left.bottom<right.top,
                  "Load and Run not arranged correctly at "+width);
        }
        if (width===940) {
            setAdvanced(false);
            check(columns(divider)===1 && !visible(table) && !visible(vaeLoader), "Simple desktop should collapse the advanced columns");
            setAdvanced(true);
        }
        const filterTops=[...filters.children].map(card=>card.getBoundingClientRect().top);
        check(new Set(filterTops).size===1, "Model filter moved out of the top row at "+width);
        for (const card of filters.children) {
            check(card.classList.contains("device-manager-card") && getComputedStyle(card).borderTopWidth==="1px",
                  "Not a bordered card");
            check(card.querySelector("select").getBoundingClientRect().width<=card.getBoundingClientRect().width,
                  "Select overflows the card at "+width);
        }
        for (const row of cards) {
            const [name, device] = row.cells;
            check(row.cells.length===2 && name.querySelector("label") && name.querySelector("small"), "Missing module name or description");
            check(device.querySelector("select") && name.getBoundingClientRect().left < device.getBoundingClientRect().left,
                  "Device selector is not to the right of its module");
            check(device.querySelector("select").getBoundingClientRect().width <= device.getBoundingClientRect().width,
                  "Device selector overflows at "+width);
        }
    }
    if(demo) {
        controlSelects[0].value="Demo CPU"; controlSelects[0].dispatchEvent(new Event("change"));
        controlSelects[1].value="Demo GPU 1"; controlSelects[1].dispatchEvent(new Event("change"));
        check(controlSelects[0].value==="Demo CPU" && controlSelects[1].value==="Demo GPU 1", "Demo processor choices are not independent");
        const first=cards[0].querySelector("select");
        first.value="Demo CPU RAM";first.dispatchEvent(new Event("change"));
        const sampler=compute.tBodies[0].rows[0].querySelector("select");
        sampler.value="Demo GPU 0";sampler.dispatchEvent(new Event("change"));
        setAdvanced(false);
        check(!visible(table) && !visible(vaeLoader) && sampler.value==="Demo GPU 0", "Basic mode lost the shared device selection");
        setAdvanced(true);
        check(first.value==="Demo CPU RAM" && sampler.value==="Demo GPU 0", "Toggling lost an independent placement");
        const category=document.getElementById("demo-category");
        category.value="Video";category.dispatchEvent(new Event("change"));
        category.value="Image";category.dispatchEvent(new Event("change"));
        check(table.querySelector("select").value==="Demo CPU RAM" && compute.querySelector("select").value==="Demo GPU 0","Demo choice lost across category changes");
    } else {
        check(clip.querySelector("select").disabled, "UI-only placement should not send a live setting");
        const encoder=compute.tBodies[0].rows[1].querySelector("select");
        for(let i=0;i<100 && encoder.disabled;i++) await new Promise(r=>setTimeout(r,25));
        setAdvanced(false);
        check(!visible(table) && !visible(vaeLoader) && !saved, "Switch must not send a profile write");
        setAdvanced(true);
        check(localStorage.getItem("easy-diffusion-advanced-device-configuration-v1")==="1", "Browser preference was not saved");
        check(controlSelects.filter(select=>select.disabled).length===3 &&
              controlSelects.slice(1,4).every(select=>select.disabled && select.options[0].text==="Pending hookup"),
              "Only processors with independent native routing should be selectable");
        controlSelects[0].value="cuda"; controlSelects[0].dispatchEvent(new Event("change"));
        check(saved?.assignments?.controlnet==="cuda", "ControlNet did not use the existing routing key");
        controlSelects[4].value="cuda"; controlSelects[4].dispatchEvent(new Event("change"));
        check(saved?.assignments?.ip_adapter==="cuda", "IP-Adapter did not use its separate routing key");
        encoder.value="cuda";encoder.dispatchEvent(new Event("change"));
        check(saved?.assignments?.te==="cuda", "CLIP did not use the existing text-encoder routing key");
        check(saved.co_locate===false, "Advanced selector must not force placement");
        setAdvanced(false);
        encoder.value="cuda"; encoder.dispatchEvent(new Event("change"));
        check(saved?.assignments?.te==="cuda" && saved.co_locate===true,
              "Simple selector must route weights and processing together");
    }
    await report({ok:true});
})().catch(e=>report({error:e.message}));
</script>"""


@unittest.skipUnless(shutil.which("firefox"), "Firefox is required for browser layout verification")
class DeviceManagerLayout(unittest.TestCase):
    def test_compact_grids(self):
        done = Event()
        results = {}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def send(self, data, mime):
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            def do_GET(self):
                if self.path in ASSETS:
                    filename, mime = ASSETS[self.path]
                    self.send((ROOT / filename).read_bytes(), mime)
                elif self.path.startswith("/device-profiles"):
                    self.send(b"{}", "application/json")
                elif self.path == "/get/backend_devices":
                    self.send(b'{"devices":[{"selector":"cuda","description":"An exceptionally long hypothetical GPU driver label","backend":"cuda"}]}', "application/json")
                elif self.path in {"/?demo","/?native"}:
                    self.send(HTML.encode(), "text/html")
                else:
                    self.send_error(404)
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                results[data.pop("demo")] = data
                if len(results) == 2:
                    done.set()
                self.send(b"", "text/plain")
        with ThreadingHTTPServer(("127.0.0.1",0), Handler) as server, tempfile.TemporaryDirectory() as temp:
            Thread(target=server.serve_forever,daemon=True).start()
            urls = [f"http://127.0.0.1:{server.server_port}/?{mode}" for mode in ("demo", "native")]
            browser = subprocess.Popen(["firefox","--headless","--no-remote","--profile",temp,*urls],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                self.assertTrue(done.wait(20), results)
                self.assertEqual(results, {True:{"ok":True},False:{"ok":True}})
            finally:
                browser.terminate()
                try:
                    browser.wait(4)
                except subprocess.TimeoutExpired:
                    browser.kill()
                    browser.wait()
                server.shutdown()

if __name__ == "__main__":
    unittest.main()
