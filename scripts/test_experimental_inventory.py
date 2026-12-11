"""Owner boundary and persistence tests for the isolated experimental inventories."""
import asyncio
import base64
import io
import json
from types import SimpleNamespace
from urllib.parse import urlsplit
from pathlib import Path
import tempfile
import unittest

from fastapi import FastAPI, Request
from PIL import Image

from easydiffusion.experimental_inventory import create_inventory_router

PNG = io.BytesIO()
Image.new("RGBA", (2, 2), (20, 80, 100, 122)).save(PNG, "PNG")
PNG = PNG.getvalue()


class TestClient:
    """Tiny localhost ASGI driver to avoid adding HTTP test dependencies."""
    def __init__(self, app):
        self.app = app

    def __getattr__(self, method):
        return lambda url, headers=None, json=None: asyncio.run(self.request(method.upper(), url, headers or {}, json))

    async def request(self, method, url, headers, payload):
        target = urlsplit(url)
        body = b"" if payload is None else json.dumps(payload).encode()
        options = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                   "http_version": "1.1", "method": method, "scheme": "http", "path": target.path,
                   "raw_path": target.path.encode(), "query_string": target.query.encode(),
                   "headers": [(k.lower().encode(), v.encode()) for k, v in
                               ({"Host": "testserver", "Content-Length": str(len(body))} | headers).items()],
                   "client": ("127.0.0.1", 32101), "server": ("testserver", 80)}
        sent = []
        first = True

        async def receive():
            nonlocal first
            if first:
                first = False
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.Future()

        async def send(message):
            sent.append(message)

        await asyncio.wait_for(self.app(options, receive, send), 10)
        response = next(value for value in sent if value["type"] == "http.response.start")
        content = b"".join(value.get("body", b"") for value in sent if value["type"] == "http.response.body")
        return SimpleNamespace(status_code=response["status"], content=content,
                               headers={k.decode(): v.decode() for k, v in response["headers"]},
                               raw_headers=response["headers"],
                               json=lambda: json.loads(content))


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.client = self.build()

    def build(self, kiosk=False):
        app = FastAPI()

        @app.middleware("http")
        async def owner_fixture(request: Request, call_next):
            identity = request.headers.get("X-Verified-Account")
            request.state.user = {"id": int(identity)} if identity else None
            return await call_next(request)

        app.include_router(create_inventory_router(lambda: self.root, lambda: kiosk))
        return TestClient(app)

    def headers(self, owner, expected=None):
        return {"X-Verified-Account": str(owner), "X-ED-Inventory-Owner": str(expected or owner)}

    def path(self, kind, id=""):
        return "/experimental-inventory/" + kind + ("/" + id if id else "")

    def test_owner_scope_includes_byte_reads_updates_and_deletes(self):
        path = self.path("controlnet", "mask1")
        record = {"record": {"id": "mask1", "preprocessor": "canny"},
                  "blob": base64.b64encode(PNG).decode()}
        self.assertEqual(self.client.put(path, headers=self.headers(11), json=record).status_code, 200)
        self.assertEqual(self.client.get(self.path("controlnet"), headers=self.headers(12)).json(), [])
        self.assertEqual(self.client.get(path + "/blob?owner=11", headers=self.headers(12)).status_code, 403)
        self.assertEqual(self.client.get(path + "/blob?owner=12", headers=self.headers(12)).status_code, 404)
        self.assertEqual(self.client.delete(path, headers=self.headers(12)).status_code, 404)
        reply = self.build().get(path + "/blob?owner=11", headers=self.headers(11))
        self.assertEqual(reply.content, PNG)
        self.assertIn("no-store", reply.headers["cache-control"])
        self.assertEqual(reply.headers["content-type"], "image/png")

    def test_order_and_contents_persist_across_instances(self):
        url = self.path("text", "set1")
        text = {"id": "set1", "role": "positive", "kind": "set", "entries": ["a", "b"]}
        self.assertEqual(self.client.put(url, headers=self.headers(11), json={"record":text}).status_code, 200)
        self.assertEqual(self.build().get(self.path("text"), headers=self.headers(11)).json(), [text])

    def test_anonymous_kiosk_and_stale_owner_all_rejected(self):
        url = self.path("text")
        self.assertEqual(self.client.get(url, headers={"X-ED-Inventory-Owner": "11"}).status_code, 403)
        self.assertEqual(self.build(kiosk=True).get(url, headers=self.headers(11)).status_code, 403)
        self.assertEqual(self.client.get(url, headers=self.headers(12, 11)).status_code, 403)

    def test_rejects_mismatched_ids_invalid_images_and_cross_origin_writes(self):
        url = self.path("controlnet", "image")
        data = {"record": {"id": "other", "preprocessor": "canny"}, "blob": base64.b64encode(PNG).decode()}
        self.assertEqual(self.client.put(url, headers=self.headers(11), json=data).status_code, 400)
        data["record"]["id"] = "image"
        self.assertEqual(self.client.put(url, headers=self.headers(11) | {"Origin": "https://elsewhere.invalid"}, json=data).status_code, 403)
        data["blob"] = base64.b64encode(b"<svg/>").decode()
        self.assertEqual(self.client.put(url, headers=self.headers(11), json=data).status_code, 400)


if __name__ == "__main__":
    unittest.main()
