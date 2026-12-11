"""Exercise the mounted Settings routes and real SQLite storage using isolated accounts."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from easydiffusion import app, server
from test_experimental_inventory import TestClient
import settings_store
import user_store
from easydiffusion.device_profiles import effective


class SettingsPermissions(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="ed-part4-settings-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        environment = patch.dict(os.environ, {"EASY_DIFFUSION_DEV_MODE": "",
            "EASY_DIFFUSION_BEARER_TOKEN_FILE": "", "EASY_DIFFUSION_RUN_HISTORY_TOKEN_FILE": "",
            "EASY_DIFFUSION_BEARER_TOKEN": ""})
        self.addCleanup(environment.stop)
        environment.start()
        for source, field, value in [
            (app, "ROOT_DIR", str(self.root)),
            (app, "UI_PLUGINS_SOURCES", ()),
            (server, "server_api", FastAPI()),
        ]:
            change = patch.object(source, field, value)
            change.start()
            self.addCleanup(change.stop)
        settings_store.save(self.root, {"backend_config": {"platform": "cuda", "COMMANDLINE_ARGS": ["--verbose"]},
            "ui": {"open_browser_on_start": False}, "kiosk_mode": False,
            "net": {"listen_port": 9000, "listen_to_network": False}})
        server.init()
        self.client = TestClient(server.server_api)
        self.dev = self.auth_header(1)
        self.user = self.auth_header(2)

    def auth_header(self, account):
        return {"Authorization": "Bearer " + (self.root / f"user-{account}.token").read_text().strip()}

    def visitor(self, kind):
        response = self.client.post(f"/auth/{kind}", headers={"Host": "127.0.0.1", "Origin": "http://127.0.0.1"}, json={})
        self.assertEqual(response.status_code, 200)
        cookie = next(value.decode().split(";", 1)[0] for key, value in response.raw_headers
                      if key == b"set-cookie" and value.startswith(b"ed-anonymous="))
        return {"Cookie": cookie, "Origin": "http://127.0.0.1"}

    def get(self, route, account):
        return self.client.get(route, headers={"Host": "127.0.0.1", **account})

    def post(self, route, account, payload):
        return self.client.post(route, headers={"Host": "127.0.0.1", "Content-Type": "application/json", **account}, json=payload)

    def current(self):
        return settings_store.load(self.root, {})

    def test_shared_settings_endpoint_and_persistence(self):
        original = self.current()
        self.assertEqual(self.post("/app_config", self.dev, {"ui_open_browser_on_start": True}).status_code, 200)
        self.assertEqual(self.current()["backend_config"], original["backend_config"])
        self.assertEqual(self.post("/app_config", self.dev, {"backend_platform": "auto-cuda"}).status_code, 200)
        reread = self.get("/get/app_config", self.dev)
        self.assertTrue(reread.json()["ui"]["open_browser_on_start"])
        self.assertEqual(reread.json()["backend_config"]["platform"], "auto-cuda")
        self.assertEqual(self.current()["backend_config"]["platform"], "auto-cuda")
        for payload in [{"backend_platform": "made-up"}, {"listen_port": 1111},
                        {"models_dir": "/not-authorized"}, {"backend_commandline_args": ["--verbose"]}]:
            self.assertIn(self.post("/app_config", self.dev, payload).status_code, (400, 403))
        self.assertEqual(self.current()["backend_config"]["platform"], "auto-cuda")
        self.assertEqual(self.current()["net"], original["net"])

    def test_user_anonymous_and_demo_cannot_write_or_read_restricted_settings(self):
        before = self.current()
        for account in (self.user, self.visitor("anonymous"), self.visitor("demo")):
            output = self.get("/get/app_config", account)
            self.assertEqual(output.status_code, 200)
            self.assertNotIn("backend_commandline_args", output.json())
            self.assertNotIn("net", output.json())
            self.assertNotIn("models_dir", output.json())
            for route, payload in [
                ("/app_config", {"backend_platform": "auto"}),
                ("/kiosk", {"enabled": False}),
                ("/device-profiles", {"scope": "image", "model": "*", "assignments": {"diffusion": "cpu"}}),
                ("/clear-vram", {}), ("/package/untrusted-fixture", {}),
            ]:
                with self.subTest(route=route):
                    self.assertIn(self.post(route, account, payload).status_code, (401, 403))
        self.assertEqual(self.current(), before)

    def test_admin_and_developer_share_the_existing_device_profile_hierarchy(self):
        with user_store.connection(self.root) as db:
            db.execute("UPDATE users SET access_level=2 WHERE id=2")
        for account, model, updates in [
            (self.dev, "*", {"diffusion": "cpu", "te": "cpu"}),
            (self.user, "type:sd_v1_base", {"diffusion": "cuda0"}),
            (self.user, "fixture-model", {"te": "cuda0"}),
        ]:
            self.assertEqual(self.post("/device-profiles", account, {
                "scope": "image", "model": model, "assignments": updates,
            }).status_code, 200)
        self.assertEqual(effective(self.root, "image", "fixture-model", "sd_v1_base"),
                         {"diffusion": "cuda0", "te": "cuda0"})
        self.assertEqual(effective(self.root, "image", "other-architecture", "sd_xl_base"),
                         {"diffusion": "cpu", "te": "cpu"})
        self.assertEqual(self.post("/app_config", self.user, {"backend_platform": "metal"}).status_code, 200)

    def test_kiosk_preserves_settings_and_device_profiles(self):
        settings_store.save(self.root, {**self.current(), "kiosk_mode": True})
        before = self.current()
        self.assertTrue(self.get("/get/app_config", self.dev).json()["kiosk_mode"])
        self.assertNotIn("backend_config", self.get("/get/app_config", self.dev).json())
        self.assertEqual(self.get("/device-profiles?scope=image&model=*", self.dev).status_code, 403)
        for route in ("/app_config", "/clear-vram", "/device-profiles", "/package/untrusted-fixture"):
            self.assertEqual(self.post(route, self.dev, {"backend_platform": "auto"}).status_code, 403)
        self.assertEqual(self.current(), before)
        self.assertEqual(self.post("/kiosk", self.user, {"enabled": False}).status_code, 403)
        self.assertEqual(self.post("/kiosk", self.dev, {"enabled": False}).status_code, 200)
        self.assertFalse(self.current()["kiosk_mode"])


if __name__ == "__main__":
    unittest.main()
