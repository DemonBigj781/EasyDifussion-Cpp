#!/usr/bin/env python3
"""FastAPI and worker boundary regression fixtures (no model binaries needed)."""
import os
import json
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request as HttpRequest, urlopen
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, Request
import uvicorn

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "ui"), str(Path(__file__).resolve().parents[1])]
from easydiffusion import advanced_editor as editor  # noqa: E402


class Http:
    def __init__(self, port):
        self.origin = f"http://127.0.0.1:{port}"

    class Response:
        def __init__(self, raw):
            self.text = raw.read().decode()
            self.headers = raw.headers
            self.status_code = raw.code

        def json(self):
            return json.loads(self.text)

    def _send(self, path, headers=None, body=None):
        req = HttpRequest(self.origin + path, headers={"Content-Type": "application/json", **(headers or {})},
                          data=json.dumps(body).encode() if body is not None else None)
        try:
            with urlopen(req, timeout=10) as response:
                return self.Response(response)
        except HTTPError as response:
            with response:
                return self.Response(response)

    def get(self, path, headers=None):
        return self._send(path, headers)

    def post(self, path, json, headers=None):
        return self._send(path, headers, json)


class EditorRoutes(unittest.TestCase):
    def setUp(self):
        app = FastAPI()

        @app.middleware("http")
        async def identity(request: Request, next_handler):
            request.state.user = {"id": 1} if "x-test-signed-in" in request.headers else None
            return await next_handler(request)

        app.include_router(editor.router)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.client = Http(sock.getsockname()[1])
        worker = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error"))
        thread = threading.Thread(target=worker.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        def stop():
            worker.should_exit = True
            thread.join(10)
            sock.close()
        self.addCleanup(stop)
        for _ in range(100):
            if worker.started:
                break
            time.sleep(.02)
        else:
            self.fail("Loopback editor fixture did not start")
        self.user = {"x-test-signed-in": "1"}
        self.payload = {"model": "approved.gguf", "text": "ORIGINAL DO NOT REPEAT", "instruction": "Fix grammar", "parameters": {}}

    def test_permission_gate_denies_anonymous_and_kiosk(self):
        self.assertEqual(self.client.get("/advanced-editor/capabilities/text").status_code, 403)
        self.assertEqual(self.client.post("/advanced-editor/text", json=self.payload).status_code, 403)
        with patch.object(editor.kiosk, "enabled", return_value=True):
            self.assertEqual(self.client.get("/advanced-editor/capabilities/text", headers=self.user).status_code, 403)
            self.assertEqual(self.client.post("/advanced-editor/text", json=self.payload, headers=self.user).status_code, 403)

    def test_inventory_opt_in_paths_and_schema_and_no_fake_image(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(editor.kiosk, "enabled", return_value=False):
            root = Path(directory)
            (root / "approved.gguf").write_bytes(b"GGUFfixture")
            (root / "wrong.gguf").write_text("invalid magic")
            (root / "symlink.gguf").symlink_to(root / "approved.gguf")
            with patch.dict(os.environ, {"ED_TEXT_EDITOR_MODEL_DIR": str(root)}), patch.object(editor, "private_server_executable", return_value=Path("/private")):
                response = self.client.get("/advanced-editor/capabilities/text", headers=self.user)
                self.assertEqual(response.headers.get("cache-control"), "no-store")
                self.assertEqual([m["id"] for m in response.json()["models"]], ["approved.gguf"])
                self.assertEqual(editor.capabilities("image")["models"], [])
                payload = {**self.payload, "model": "../approved.gguf"}
                self.assertEqual(self.client.post("/advanced-editor/text", json=payload, headers=self.user).status_code, 400)
            with patch.dict(os.environ, {"ED_TEXT_EDITOR_MODEL_DIR": str(root)}), patch.object(editor, "private_server_executable", return_value=None):
                self.assertFalse(editor.capabilities("text")["available"])

    def test_edit_closes_worker_and_rejects_partial_or_unexpected_parameters(self):
        with patch.object(editor.kiosk, "enabled", return_value=False), patch.object(editor, "private_server_executable", return_value=Path("/private")), patch.object(editor, "_models", return_value={"approved.gguf": Path("/fake/approved.gguf")}), patch.object(editor, "LlamaServer") as launch, patch.object(editor.requests, "Session") as session:
            worker = launch.return_value
            worker.base_url = "http://127.0.0.1:39249"
            worker.auth_headers = {"Authorization": "Bearer fixture"}
            client = session.return_value.__enter__.return_value
            reply = client.post.return_value
            reply.status_code = 200
            reply.json.return_value = {"choices": [{"finish_reason": "stop", "message": {"content": "Revised."}}]}
            self.assertEqual(self.client.post("/advanced-editor/text", json=self.payload, headers=self.user).json(), {"text": "Revised."})
            self.assertTrue(launch.call_args.kwargs["private"])
            self.assertFalse(client.trust_env)
            self.assertFalse(client.post.call_args.kwargs["allow_redirects"])
            self.assertFalse(client.post.call_args.kwargs["json"]["cache_prompt"])
            self.assertEqual(worker.close.call_count, 1)
            for params in ({"temperature": float("nan")}, {"temperature": 8}, {"max_tokens": 4.5}, {"unknown": 1}, {"max_tokens": True}):
                with self.assertRaises(ValueError):
                    editor._options(params)
            reply.json.return_value = {"choices": [{"finish_reason": "length", "message": {"content": "partial"}}]}
            self.assertEqual(self.client.post("/advanced-editor/text", json=self.payload, headers=self.user).status_code, 422)
            self.assertEqual(worker.close.call_count, 2)
            reply.json.side_effect = ValueError("ORIGINAL DO NOT REPEAT")
            failure = self.client.post("/advanced-editor/text", json=self.payload, headers=self.user)
            self.assertEqual(failure.status_code, 503)
            self.assertNotIn("ORIGINAL", failure.text)
            self.assertEqual(worker.close.call_count, 3)


if __name__ == "__main__":
    unittest.main()
