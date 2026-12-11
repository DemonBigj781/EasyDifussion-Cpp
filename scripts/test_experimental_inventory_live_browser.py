#!/usr/bin/env python3
"""Firefox against the actual inventory router and SQLite in an isolated HTTP fixture."""
import json
from pathlib import Path
import socket
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch
import tempfile
from threading import Event, Thread

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response
import uvicorn

from easydiffusion import access_mode
from easydiffusion.experimental_inventory import create_inventory_router

ROOT = Path(__file__).resolve().parents[1]
JS = r"""
(async () => {
    const storage = window.EDExperimentalStorage;
    const same = (a,b) => JSON.stringify(a)===JSON.stringify(b);
    let checks = 0;
    const ok = condition => { if (!condition) throw Error("assertion "+(checks+1)); ++checks; };
    const rejected = async promise => { try { await promise; } catch (_) { return true; } return false; };
    const activate = async id => {
        const response = id === "0" ?
            await fetch("/auth/anonymous",{method:"POST"}) :
            await fetch("/auth/login",{method:"POST",headers:{Authorization:"Bearer "+fixtureTokens[id]}});
        if (!response.ok) throw Error("Fixture login rejected: "+response.status);
        return storage.owner();
    };
    let seen = [];
    document.addEventListener("ed:experimental-owner-changed", event => seen.push(event.detail.owner));
    ok(await activate("1")==="1");
    const saved = {id:"set", name:"test set", kind:"set", role:"edit", entries:["first","second"]};
    await storage.put("text", saved);
    const canvas = document.createElement("canvas");
    canvas.width=2; canvas.height=2;
    const blob = await new Promise(resolve => canvas.toBlob(resolve,"image/png"));
    const image = await storage.put("controlnet", {id:"image", preprocessor:"canny", params:{low_threshold:100}, blob});
    ok(await storage.getBlob("controlnet","image").then(x=>x.size)===blob.size);
    ok(same((await storage.list("text"))[0].entries,["first","second"]));
    ok(await activate("2")==="2");
    ok((await storage.list("text")).length===0);
    ok((await storage.list("controlnet")).length===0);
    ok((await fetch(image.blobUrl)).status===403);
    ok(await rejected(storage.remove("text","set")));
    ok(await activate("0")===null);
    ok(await rejected(storage.list("text")));
    ok(await activate("1")==="1");
    ok((await storage.list("text"))[0].id==="set");
    ok((await storage.list("controlnet"))[0].params.low_threshold===100);
    ok(seen.includes("1")&&seen.includes("2")&&seen.includes(null));
    return {checks};
})().then(data=>fetch("/media/inventory-test-result",{method:"POST",body:JSON.stringify(data)}),
          error=>fetch("/media/inventory-test-result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""


def run(root, firefox="firefox"):
    app = FastAPI()
    complete = Event()
    results = {}
    app.include_router(create_inventory_router(lambda: root, lambda: False))
    fixture = ModuleType("easydiffusion.app")
    fixture.ROOT_DIR = root
    with patch.dict(sys.modules, {"easydiffusion.app": fixture}), patch.object(access_mode, "_key", return_value=None):
        access_mode.install(app)
    tokens = {str(index): (Path(root) / f"user-{index}.token").read_text().strip() for index in (1, 2)}

    @app.get("/kiosk")
    def kiosk():
        return {"enabled": False}

    @app.get("/media/inventory.js")
    def controller():
        return Response((ROOT / "ui/media/js/experimental-storage.js").read_text(), media_type="application/javascript")

    @app.get("/media/inventory-fixture")
    def index():
        return HTMLResponse('<div id="container"></div><script src="/media/inventory.js"></script><script>' +
                            "const fixtureTokens = " + json.dumps(tokens) + ";" + JS + "</script>")

    @app.post("/media/inventory-test-result")
    async def result(request: Request):
        results.update(json.loads(await request.body()))
        complete.set()
        return Response(status_code=204)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/media/inventory-fixture"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
        running = Thread(target=server.run, kwargs={"sockets":[listener]}, daemon=True)
        running.start()
        with tempfile.TemporaryDirectory(prefix="ed-auth-firefox-") as profile:
            browser = subprocess.Popen([firefox, "--headless", "--no-remote", "--profile", profile, url],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                if not complete.wait(30):
                    raise RuntimeError("Browser did not report")
            finally:
                browser.terminate()
                try:
                    browser.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    browser.kill()
                    browser.wait()
                server.should_exit=True
                running.join(timeout=8)
    if "error" in results:
        raise AssertionError(results)
    return results["checks"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ed-private-inventory-") as root:
        print(f"PASS: {run(root)} real HTTP/SQLite browser assertions")
