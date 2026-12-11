"""Run the browser crypto and local gallery against an isolated loopback fixture."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Event, Thread
import unittest

JS = Path(__file__).resolve().parents[1] / "ui/media/js"
HTML = b"""<!doctype html><meta charset="utf-8"><body><script src="/encrypted-render.js"></script>
<script src="/local-gallery.js"></script><script src="/utils.js"></script><script src="/engine.js"></script><script>
window.createTab = config => { document.body.insertAdjacentHTML("beforeend", config.content) }
const check = (value, message) => { if (!value) throw Error(message) }
const id = "12345678-1234-4123-8123-1234567890ab"
async function run() {
  // Parse the real integration code using a supported browser engine.
  for (const name of ["engine.js", "main.js"])
    new Function(await (await fetch("/" + name)).text())
  const api = EncryptedRender, gallery = AnonymousGallery
  if (location.search === "?reopen=1") {
    await gallery.init()
    const link = document.querySelector('a[download$=".json"]')
    const img = document.querySelector("#local-gallery-grid img")
    check(link && img, "local image or metadata missing after reload")
    const record = await (await fetch(link.href)).json()
    const pixels = await createImageBitmap(await (await fetch(img.src)).blob())
    check(record.prompt === "full original text" && pixels.width === 1, "reopened local result differs")
    return
  }
  check((await api.enabled()).account === 2, "did not recognize signed-in session")
  const master = await gallery.vaultKey(2), wanted = api.key()
  check((await gallery.vaultKey(2, false)) === master, "did not persist master key")
  const wrapped = await api.wrap(master, wanted)
  check(wrapped.length === 80 && await api.unwrap(master, wrapped) === wanted, "key wrapping mismatch")
  let blocked = false
  try { await api.unwrap(api.key(), wrapped) } catch (_) { blocked = true }
  check(blocked, "wrong browser key unwrapped the result")
  const result = await api.submit({prompt: "full original text", seed: 4}, wanted, undefined, wrapped)
  check(result === id, "did not accept a valid UUID download URL")
  const sealed = await api.poll(id)
  const image = await api.decrypt(id, wanted, sealed)
  check(image.type === "image/png", "wrong data format")
  const pixels = await createImageBitmap(image)
  check(pixels.width === 1 && pixels.height === 1, "did not decrypt a valid PNG")
  const meta = await (await fetch("/sample-metadata")).text()
  check((await api.metadata(id, wanted, meta)).prompt === "full original text", "server metadata did not decrypt")
  const options = {prompt:"full original text", seed:4, width:1, height:1, init_image:"not metadata"}
  const nativeAdd = IDBObjectStore.prototype.add
  let writeSucceeded = false
  IDBObjectStore.prototype.add = function (...args) {
    const write = nativeAdd.apply(this, args)
    if (this.name === "images") {
      write.addEventListener("success", () => {
        writeSucceeded = true
        this.transaction.abort()
      }, {once:true})
    }
    return write
  }
  try {
    await new SD.RenderTask(options)._startEncrypted(undefined, {account:2})
  } finally { IDBObjectStore.prototype.add = nativeAdd }
  check(writeSucceeded, "fixture never aborted after the put succeeded")
  check((await (await fetch("/receipts")).json()).count === 0, "server got a receipt after aborted storage")
  const success = await new SD.RenderTask(options)._startEncrypted(undefined, {account:2})
  check(success.status === "succeeded" && success.output[0].encrypted_local, "render did not complete")
  check((await (await fetch("/receipts")).json()).count === 1, "committed image did not yield exactly one receipt")
  await gallery.init()
  const link = document.querySelector('a[download$=".json"]')
  check(link, "the gallery does not expose a metadata export")
  const local = await (await fetch(link.href)).json()
  check(local.prompt === "full original text" && local.seed === 4 && !("init_image" in local),
        "browser metadata was not preserved correctly")
  const items = await new Promise((resolve, reject) => {
    const request = indexedDB.open("easy-diffusion-anonymous-gallery", 2)
    request.onsuccess = () => {
      const query = request.result.transaction("images", "readonly").objectStore("images").getAll()
      query.onsuccess = () => { resolve(query.result); request.result.close() }
      query.onerror = () => reject(query.error)
    }
    request.onerror = () => reject(request.error)
  })
  check(items.length === 1 && items[0].key.length === 43 && items[0].blob.type === "image/png"
        && !("sealed" in items[0]), "browser did not persist the clear image and its key")
  location.replace("/?reopen=1")
  return "reloading"
}
run().then(value => value === "reloading" ? null : ({ok:true}), error => ({error:String(error), stack:error.stack}))
    .then(body => body && fetch("/report", {method:"POST", body:JSON.stringify(body)}))
</script>"""


@unittest.skipUnless(shutil.which("firefox"), "Firefox is required for this integration test")
class BrowserCryptoTest(unittest.TestCase):
    def test_browser_decrypts_and_exports_local_metadata(self):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from io import BytesIO
        import base64
        import secrets
        from PIL import Image

        generation = "12345678-1234-4123-8123-1234567890ab"
        result_url = f"/image/result/{generation}.enc"
        report = {}
        storage = {"receipts":0}
        finished = Event()

        def seal(cipher, raw, label):
            nonce = secrets.token_bytes(12)
            return nonce + cipher.encrypt(nonce, raw, (label + generation).encode())

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, body, type_, status=200):
                self.send_response(status)
                self.send_header("Content-Type", type_)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path in {"/", "/?reopen=1"}:
                    self.send(HTML, "text/html")
                elif self.path in {"/encrypted-render.js", "/local-gallery.js", "/engine.js", "/main.js", "/utils.js"}:
                    self.send((JS / self.path[1:]).read_bytes(), "text/javascript")
                elif self.path == "/auth/status":
                    self.send(b'{"authenticated":true,"user":{"id":2}}', "application/json")
                elif self.path == result_url:
                    if self.headers.get("Cookie") or self.headers.get("X-Render-Request-Key"):
                        self.send(b"Unexpected key or session", "text/plain", 400)
                    else:
                        self.send(storage["image"], "application/octet-stream")
                elif self.path == "/receipts":
                    self.send(json.dumps({"count":storage["receipts"]}).encode(), "application/json")
                elif self.path == "/sample-metadata":
                    self.send(storage["metadata"], "text/plain")
                elif self.path == "/image/account-results":
                    self.send(b'{"generations":[]}', "application/json")
                else:
                    self.send(b"", "text/plain", 404)

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == result_url + "/received":
                    storage["receipts"] += 1
                    self.send(b"", "text/plain", 204)
                    return
                if self.path == "/report":
                    report.update(json.loads(body))
                    finished.set()
                    self.send(b"", "text/plain")
                    return
                if self.path != "/render" or len(self.headers.get("X-Render-Wrapped-Key", "")) != 80:
                    self.send(b"missing wrapped key", "text/plain", 400)
                    return
                key = base64.urlsafe_b64decode(self.headers["X-Render-Request-Key"] + "=")
                cipher = AESGCM(key)
                png = BytesIO()
                Image.new("RGB", (1, 1), (1, 2, 3)).save(png, "PNG")
                storage["image"] = seal(cipher, png.getvalue(), "EasyDiffusion anonymous PNG v1:")
                storage["metadata"] = base64.b64encode(seal(cipher, body, "EasyDiffusion account metadata v1:"))
                self.send(json.dumps({"generation": generation, "result": result_url}).encode(), "application/json", 202)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as profile:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            proc = subprocess.Popen(["firefox", "--headless", "--no-remote", "--profile", profile,
                                     f"http://127.0.0.1:{server.server_port}/"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                self.assertTrue(finished.wait(25), "Firefox did not report a result")
                self.assertEqual(report, {"ok": True})
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                server.shutdown()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
