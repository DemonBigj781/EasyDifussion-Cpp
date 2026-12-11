"""Loopback HTTP regressions for transient Experimental Floor rendering."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from queue import Queue
from threading import Thread
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image, PngImagePlugin
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ui"), str(ROOT)]
IMPORT_ROOT = tempfile.TemporaryDirectory(prefix="ed-test-encrypted-import-")
os.environ["SD_UI_ROOT"] = IMPORT_ROOT.name
os.environ["SD_UI_PATH"] = str(ROOT / "ui")
from easydiffusion import app, server
from ui.plugins.server.tasks.task import Task
from ui.plugins.server.tasks.render_images import make_images

KEY = bytes(range(32))
ENCODED = base64.urlsafe_b64encode(KEY).decode().rstrip("=")
KEY_HEADERS = {"X-Render-Request-Key": ENCODED}
AAD = b"EasyDiffusion anonymous PNG v1:"


def data_uri(color, note):
    pixels = Image.new("RGBA", (2, 2), color)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("prompt", note)
    out = BytesIO()
    pixels.save(out, "PNG", pnginfo=metadata)
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


class EncryptedRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = {}
        cls.captures = {}
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.addClassCleanup(IMPORT_ROOT.cleanup)

        def fake_render(req, anonymous_capture=None):
            assert req["temporary_output"] is True and req["save_to_disk_path"] is None
            task = Task(req["session_id"])
            cls.cache[task.id] = task
            if anonymous_capture is not None:
                cls.captures[task.id] = anonymous_capture
                task.lock.acquire()
            else:
                task.response = {"status": "succeeded", "output": [{"data": "browser-image"}]}
            from fastapi.responses import JSONResponse
            return JSONResponse({"task": task.id, "stream": f"/image/stream/{task.id}", "status": "queued"})

        from easydiffusion import task_manager
        for p in (patch.object(app, "ROOT_DIR", cls.tmp.name),
                  patch.object(app, "UI_PLUGINS_SOURCES", ((str(ROOT / "ui/plugins/ui"), "core"),)),
                  patch.object(server, "render_internal", side_effect=fake_render),
                  patch.object(server, "_interrupt_active_backend"),
                  patch.object(task_manager, "get_cached_task", side_effect=lambda task_id, **kw: cls.cache.get(task_id)),
                  patch.dict("os.environ", {"EASY_DIFFUSION_DEV_MODE": "",
                                            "EASY_DIFFUSION_BEARER_TOKEN_FILE": "",
                                            "EASY_DIFFUSION_RUN_HISTORY_TOKEN_FILE": "",
                                            "EASY_DIFFUSION_BEARER_TOKEN": "",
                                            "EASY_DIFFUSION_GALLERY_ROOT": "",
                                            "EASY_DIFFUSION_ADMIN_GALLERY_PUBLIC_KEY_FILE": ""})):
            p.start()
            cls.addClassCleanup(p.stop)
        server.init()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        cls.addClassCleanup(sock.close)
        cls.url = "http://127.0.0.1:" + str(sock.getsockname()[1])
        instance = uvicorn.Server(uvicorn.Config(server.server_api, lifespan="off", log_level="error", proxy_headers=False))
        t = Thread(target=instance.run, kwargs={"sockets": [sock]}, daemon=True)
        t.start()

        def stop():
            instance.should_exit = True
            t.join(timeout=5)

        cls.addClassCleanup(stop)
        for _ in range(100):
            if instance.started:
                break
            time.sleep(.02)
        if not instance.started:
            raise RuntimeError("Test server did not start")

    def call(self, path, method="GET", headers=None, body=None):
        r = Request(self.url + path, method=method, headers=headers or {}, data=body)
        try:
            response = urlopen(r, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.code, response.headers, response.read()

    def login(self, kind="anonymous"):
        status, headers, _ = self.call("/auth/" + kind, "POST", {"Origin": self.url})
        self.assertEqual(status, 200)
        return next(v.split(";", 1)[0] for v in headers.get_all("Set-Cookie") if v.startswith("ed-anonymous="))

    def submit(self, cookie, key=None):
        headers = {"Cookie": cookie, "Content-Type": "application/json"}
        headers.update(key or {})
        status, rh, raw = self.call("/render", "POST", headers, b'{"save_to_disk_path":"/ignored"}')
        return status, rh, json.loads(raw)

    def test_encrypted_uuid_and_original_key(self):
        cookie = self.login()
        status, headers, response = self.submit(cookie, KEY_HEADERS)
        self.assertEqual(status, 202)
        self.assertEqual(response["status"], "accepted")
        self.assertEqual(set(response), {"status", "generation", "result"})
        self.assertEqual(UUID(response["generation"]).version, 4)
        url = "/image/result/" + response["generation"] + ".enc"
        self.assertEqual(response["result"], url)
        self.assertIn("no-store", headers["Cache-Control"])
        self.assertEqual(self.call(url)[0], 425)
        task_id, finish = list(self.captures.items())[-1]
        self.assertEqual(self.call(f"/image/stream/{task_id}", headers={"Cookie": cookie})[0], 404)
        self.assertEqual(self.call(url, headers=KEY_HEADERS)[0], 400)

        task = self.cache[task_id]
        task.anonymous_capture = finish
        images = [data_uri((1, 2, 3, 4), "earlier image"),
                  data_uri((5, 10, 50, 73), "secret prompt")]
        progress = Queue()
        with patch("ui.plugins.server.tasks.render_images.make_images_internal",
                   return_value=(images, [123, 124], [None, None])):
            task.response = make_images(None, None, None, None, None, None, progress, [], None, task)
        self.assertEqual(task.response, {"status": "succeeded"})
        self.assertTrue(progress.empty())
        task.lock.release()
        status, headers, ciphertext = self.call(url)
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "application/octet-stream")
        self.assertIn(response["generation"] + ".enc", headers["Content-Disposition"])
        self.assertIn("no-store", headers["Cache-Control"])
        self.assertNotIn(b"secret prompt", ciphertext)
        self.assertFalse(ciphertext.startswith(b"\x89PNG"))
        aad = AAD + response["generation"].encode()
        png = AESGCM(KEY).decrypt(ciphertext[:12], ciphertext[12:], aad)
        with Image.open(BytesIO(png)) as img:
            self.assertEqual(img.getpixel((0, 0)), (5, 10, 50, 73))
            self.assertEqual(img.info, {})
        with self.assertRaises(InvalidTag):
            AESGCM(bytes(reversed(KEY))).decrypt(ciphertext[:12], ciphertext[12:], aad)
        with self.assertRaises(InvalidTag):
            AESGCM(KEY).decrypt(ciphertext[:12], ciphertext[12:], AAD + str(uuid4()).encode())
        self.assertEqual(self.call(url)[2], ciphertext)
        self.assertEqual(self.call(url, headers={"Origin": "https://elsewhere.example"})[0], 403)
        self.assertEqual(self.call(url, headers={"Host": "remote.example"})[0], 403)
        self.assertEqual(self.call("/image/result/" + str(uuid4()) + ".enc")[0], 404)
        self.assertIn(self.call("/gallery/images")[0], (401, 403))

    def test_unkeyed_browser_keeps_its_normal_image_stream(self):
        cookie = self.login()
        status, _, response = self.submit(cookie)
        self.assertEqual(status, 200)
        self.assertNotIn("generation", response)
        self.assertEqual(self.call(response["stream"], headers={"Cookie": cookie})[0], 200)
        self.assertEqual(self.call(response["stream"], headers={"Cookie": self.login()})[0], 404)

    def auth(self, user):
        token = (Path(self.tmp.name) / f"user-{user}.token").read_text().strip()
        return {"Authorization": "Bearer " + token}

    def test_signed_in_floor_is_temporary_and_demo_cannot_request_keys(self):
        status, _, response = self.call("/render", "POST", {
            **self.auth(2), **KEY_HEADERS, "Content-Type": "application/json",
        }, b'{"temporary_output":false,"save_to_disk_path":"/not-used"}')
        self.assertEqual(status, 202, response)
        self.assertFalse((Path(self.tmp.name) / "outputs" / "galleries" / "user_2").exists())
        self.assertEqual(self.submit(self.login("demo"), KEY_HEADERS)[0], 403)


if __name__ == "__main__":
    unittest.main()
