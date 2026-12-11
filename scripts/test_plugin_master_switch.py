"""Firefox regression fixture for the optional Plugins master switch."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest

UI = Path(__file__).resolve().parents[1] / "ui"
HTML = "<!doctype html><meta charset=utf-8>\n<style>[hidden] {display:none!important}</style>\n<div id=\"tab-container\"><span id=\"tab-main\"></span><span id=\"tab-settings\"></span><span id=\"tab-image-editor-page\"></span></div>\n<div id=\"tab-content-wrapper\"><div id=\"tab-content-settings\"><input id=\"enable-optional-ui-plugins\" type=\"checkbox\"><p id=\"optional-plugins-reload\" hidden></p><p id=\"optional-plugins-error\"></p></div></div>\n<script>\nclass ServiceContainer {}\nconst loaded = [];\nconst check = (ok, message) => { if (!ok) throw new Error(message) };\nconst tick = () => new Promise(r=>setTimeout(r,30));\nwindow.linkTabContents = () => {};\nwindow.selectTab = id => {\n    document.querySelectorAll(\"#tab-container .active\").forEach(t=>t.classList.remove(\"active\"));\n    document.getElementById(id).classList.add(\"active\");\n};\nwindow.loadRequiredPluginHTML = () => \"<input class='optional-ui-plugin-filter'>\";\nwindow.fetch = new Proxy(window.fetch, {apply(fn, self, args) {\n    return args[0]===\"/auth/status\" ? Promise.resolve(new Response('{\"authenticated\":true,\"user\":{\"access_level\":2}}')) : Reflect.apply(fn,self,args);\n}});\n</script>\n<script src=\"/prefs.js\"></script>\n<script src=\"/plugins.js\"></script>\n<script>\nloadScript = async url => { loaded.push(url) };\n(async () => {\n    await loadFirstLoadUITabs();\n    await loadRequiredUIPlugins();\n    const prefs = window.LocalPluginPreferences;\n    const toggle = document.getElementById(\"enable-optional-ui-plugins\");\n    check(prefs.getEnabled().size === 0 && !toggle.checked, \"Plugins must default off, even with saved selections\");\n    check(!document.getElementById(\"tab-plugin\") && !document.getElementById(\"tab-content-plugin\"), \"Off must start without the Plugins page\");\n    check(loaded.every(path => REQUIRED_UI_PLUGINS.includes(path)), \"Optional code loaded while off\");\n    const startup = loaded.length;\n    if (location.search === \"?reload\") {\n        check(prefs.getSelected().has(\"perchance-gallery\") && prefs.getSelected().has(\"cpp-gifs\"), \"Master off lost previous choices\");\n        toggle.click(); await tick();\n        check(loaded.slice(startup).length === 4, \"Re-enable should restore only saved scripts and their dependencies\");\n    } else {\n        toggle.click();\n        check(document.getElementById(\"tab-plugin\") && !document.getElementById(\"tab-plugin\").hidden, \"On did not show Plugins tab\");\n        check(!document.querySelector('[data-optional-plugin-id]:checked'), \"An optional plugin is set to on by default\");\n        check(loaded.length === startup, \"Master switch alone loaded unselected plugins\");\n        document.querySelector('[data-optional-plugin-id=\"perchance-gallery\"]').click(); await tick();\n        document.querySelector('[data-optional-plugin-id=\"cpp-gifs\"]').click(); await tick();\n        check(loaded.slice(startup).map(p=>p.split(\"/\").at(-1)).join(\",\")===\"perchance.plugin.js,perchance-gallery.tab.plugin.js,gif.js,mads-gifs-cpp.plugin.js\", \"Missing or out-of-order dependencies\");\n        selectTab(\"tab-plugin\");\n        toggle.click();\n        check(document.getElementById(\"tab-plugin\").hidden && document.getElementById(\"tab-content-plugin\").hidden, \"Off did not hide Plugins page\");\n        check(document.getElementById(\"tab-settings\").classList.contains(\"active\"), \"No safe navigation away from hidden Plugins page\");\n        check(!document.getElementById(\"optional-plugins-reload\").hidden, \"Missing notice about loaded scripts\");\n        check(prefs.getEnabled().size === 0 && prefs.getSelected().size === 2, \"Master off must suspend without forgetting\");\n        location.href=\"/?reload\";\n        return;\n    }\n    await fetch(\"/report\", {method:\"POST\",body:\"ok\"});\n})().catch(error=>fetch(\"/report\", {method:\"POST\",body:error.stack}));\n</script>"

@unittest.skipUnless(shutil.which("firefox"), "Firefox is required")
class PluginSettings(unittest.TestCase):
    def test_default_off_hide_and_resume_opted_in_plugins(self):
        done = Event()
        result = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_GET(self):
                files = {"/prefs.js": "local-plugin-preferences.js", "/plugins.js": "plugins.js"}
                if self.path in files:
                    data = (UI / "media/js" / files[self.path]).read_bytes()
                    mime = "text/javascript"
                elif self.path in ("/", "/?reload"):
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

