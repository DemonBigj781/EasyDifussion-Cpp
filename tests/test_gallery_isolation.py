"""Run with pytest in the patched application's Python environment."""
import os
import time
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
# Isolate inference initialization; exercise real storage, router and auth.
import sys
import types
import tempfile
from pathlib import Path
import easydiffusion
app = types.ModuleType("easydiffusion.app")
app.ROOT_DIR = tempfile.mkdtemp(prefix="ed-gallery-test-")
app.BUCKET_DIR = app.ROOT_DIR
kiosk = types.ModuleType("easydiffusion.kiosk")
kiosk.enabled = lambda: False
history = types.ModuleType("easydiffusion.run_history")
history.is_private_path = lambda path: False
for module in (app, kiosk, history):
    sys.modules[module.__name__] = module
    setattr(easydiffusion, module.__name__.split(".")[-1], module)
from easydiffusion import gallery_storage
from ui.plugins.server.gallery.gallery import router

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv('EASY_DIFFUSION_GALLERY_ROOT', str(tmp_path/'galleries'))
    monkeypatch.setattr(kiosk, 'enabled', lambda: False)
    for uid in (1, 2):
        d=gallery_storage.directory(app.ROOT_DIR, uid)
        f=d/f'private-{uid}.png'
        from PIL import Image
        Image.new('RGB', (8, 8), (uid*100, 0, 0)).save(f)
        os.utime(f,(time.time()-10,)*2)
    api=FastAPI()
    from easydiffusion import access_mode
    monkeypatch.setattr(app, "ROOT_DIR", str(tmp_path))
    monkeypatch.delenv("EASY_DIFFUSION_DEV_MODE", raising=False)
    monkeypatch.setattr(access_mode, "_key", lambda: None)
    access_mode.install(api)
    api.include_router(router)
    class AccountClient(TestClient):
        def request(self, method, url, **kwargs):
            headers = dict(kwargs.pop("headers", {}) or {})
            uid = headers.pop("x-test-user", None)
            if uid:
                headers["Authorization"] = "Bearer " + (tmp_path / f"user-{uid}.token").read_text().strip()
            return super().request(method, url, headers=headers, **kwargs)
    return AccountClient(api, base_url="https://testserver")

@pytest.mark.parametrize('prefix',['/gallery','/gallery-plugin'])
def test_accounts(client,prefix):
    a={'x-test-user':'1'}; b={'x-test-user':'2'}
    for headers,uid in ((a,1),(b,2)):
        r=client.get(prefix+'/images',headers=headers)
        assert r.status_code==200
        assert [x['filename'] for x in r.json()['images']]==[f'private-{uid}.png']
        assert client.get(prefix+f'/file/private-{uid}.png',headers=headers).status_code==200
        thumb = client.get(prefix+f'/thumb/private-{uid}.png',headers=headers)
        assert thumb.status_code == 200 and thumb.headers['content-type'] == 'image/jpeg'
        assert 'no-store' in thumb.headers['cache-control']
        assert client.get(prefix+f'/file/private-{3-uid}.png',headers=headers).status_code==404
        assert client.get(prefix+f'/thumb/private-{3-uid}.png',headers=headers).status_code==404
        assert client.delete(prefix+f'/file/private-{3-uid}.png',headers=headers).status_code==404
        assert client.get(prefix+'/file/%2e%2e/user_'+str(3-uid)+f'/private-{3-uid}.png',headers=headers).status_code==404
        assert client.post(prefix+'/settings',headers=headers,json={'gallery_directory':'/tmp'}).status_code==403
    assert client.delete(prefix+'/file/private-1.png',headers=a).status_code==200
    assert client.get(prefix+'/file/private-2.png',headers=b).status_code==200

@pytest.mark.parametrize('prefix',['/gallery','/gallery-plugin'])
def test_no_account(client,prefix):
    for suffix in ('/images','/settings','/file/private-1.png','/thumb/private-1.png'):
        assert client.get(prefix+suffix).status_code==403
    assert client.delete(prefix+'/file/private-1.png').status_code==403

def test_kiosk(client,monkeypatch):
    monkeypatch.setattr(kiosk,'enabled',lambda:True)
    assert client.get('/gallery/images',headers={'x-test-user':'1'}).status_code==403

def test_links(client):
    a=gallery_storage.directory(app.ROOT_DIR,1); b=gallery_storage.directory(app.ROOT_DIR,2)
    (a/'linked').symlink_to(b,target_is_directory=True)
    os.link(b/'private-2.png',a/'hard.png')
    h={'x-test-user':'1'}
    assert client.get('/gallery/file/linked/private-2.png',headers=h).status_code==404
    assert client.get('/gallery/file/hard.png',headers=h).status_code==404


def test_sessions_and_demo(client):
    token = (Path(app.ROOT_DIR) / "user-2.token").read_text().strip()
    origin = {"Origin": "https://testserver"}
    assert client.post("/auth/login", headers={**origin, "Authorization": "Bearer " + token}).status_code == 200
    assert client.get("/gallery/images", headers=origin).json()["images"][0]["filename"] == "private-2.png"
    assert client.post("/auth/demo", headers=origin).status_code == 200
    assert client.get("/gallery/images", headers=origin).status_code == 403
    assert client.post("/auth/anonymous", headers=origin).status_code == 200
    assert client.get("/gallery-plugin/images", headers=origin).status_code == 403
    assert client.get("/perchance-plugin/file/private-1.png", headers=origin).status_code == 403


def test_autosave_ownership(tmp_path, monkeypatch):
    monkeypatch.setenv("EASY_DIFFUSION_GALLERY_ROOT", str(tmp_path))
    for uid in (1, 2):
        request = {"gallery_owner_id": 3-uid, "save_to_disk_path": "/tmp/other", "session_id": "../other"}
        gallery_storage.assign_output(tmp_path, {"id": uid}, request)
        assert request["gallery_owner_id"] == uid
        assert Path(request["save_to_disk_path"]) == tmp_path / f"user_{uid}"
        assert not request["temporary_output"]
        assert len(request["session_id"]) == 32
    for user, kiosk_mode, temporary in [(None, False, False), ({"id": 1}, True, False), ({"id": 2}, False, True)]:
        request = {"gallery_owner_id": 1, "save_to_disk_path": "/tmp/other", "temporary_output": temporary}
        gallery_storage.assign_output(tmp_path, user, request, kiosk_mode)
        assert request["temporary_output"]
        assert request["gallery_owner_id"] is None
        assert request["save_to_disk_path"] is None


@pytest.mark.parametrize("api_path", [
    "ui/easydiffusion/online_model_browser/api.py",
    "ui/plugins/server/online_model_browser/api.py",
])
def test_imported_image_ready_immediately(client, monkeypatch, api_path):
    import importlib.util
    import logging
    from easydiffusion import gallery

    # Load the real import routes without loading model/download dependencies.
    package_name = "_isolated_gallery_import"
    package = types.ModuleType(package_name)
    package.__path__ = []
    monkeypatch.setitem(sys.modules, package_name, package)
    for dependency in ("huggingface", "service"):
        module_name = f"{package_name}.{dependency}"
        monkeypatch.setitem(sys.modules, module_name, types.ModuleType(module_name))
    utils = types.ModuleType("easydiffusion.utils")
    utils.log = logging.getLogger("gallery-import-test")
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    spec = importlib.util.spec_from_file_location(
        f"{package_name}.api", Path(__file__).resolve().parents[1] / api_path
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    client.app.include_router(module.APP, prefix="/civitai-api")

    own_root = gallery_storage.directory(app.ROOT_DIR, 1)
    fresh = own_root / "civitai-fresh.png"
    expected = (own_root / "private-1.png").read_bytes()
    temporary = own_root / ".civitai-fresh.part"
    temporary.write_bytes(expected)
    os.replace(temporary, fresh)
    monkeypatch.setattr(gallery.time, "time_ns", lambda: fresh.stat().st_mtime_ns)
    headers = {"x-test-user": "1"}

    assert client.get("/gallery/file/civitai-fresh.png", headers=headers).status_code == 409
    response = client.get("/civitai-api/civitai/imported/civitai-fresh.png", headers=headers)
    assert response.status_code == 200
    assert response.content == expected
    assert "no-store" in response.headers["cache-control"]
    assert client.get("/civitai-api/civitai/imported/private-2.png", headers=headers).status_code == 404
    assert client.get(
        "/civitai-api/civitai/imported/%2e%2e/user_2/private-2.png", headers=headers
    ).status_code == 404


def test_shared_image_routes_stay_closed_without_blocking_text(client):
    @client.app.get("/perchance/status")
    def status():
        return {"ok": True}

    @client.app.post("/perchance/text")
    def text():
        return {"text": "available"}

    headers = {"x-test-user": "1"}
    for path in (
        "/perchance/file/private-1.png", "/perchance-plugin/file/private-1.png",
        "/perchance/generated/file/private-1.png", "/perchance/images/recent",
        "/perchance/gallery/cache/private-1.png",
    ):
        assert client.get(path, headers=headers).status_code == 403
    for path in ("/perchance/image", "/perchance-plugin/image"):
        assert client.post(path, headers=headers, json={}).status_code == 403
    assert client.get("/perchance/status", headers=headers).json() == {"ok": True}
    assert client.post("/perchance/text", headers=headers, json={}).json() == {"text": "available"}
