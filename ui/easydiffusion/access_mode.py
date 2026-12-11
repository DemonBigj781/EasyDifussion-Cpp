"""Secure-by-default gate for the Legacy website and its REST API."""
import hashlib
import hmac
import ipaddress
import os
from pathlib import Path
import re
import secrets
import stat
import time

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse

from easydiffusion.anonymous_result import KEY_HEADER, RESULT_ACTION, RESULT_ROUTE

TOKEN = re.compile(rb"[0-9A-Fa-f]{64}")
SESSION = re.compile(r"[0-9]{1,12}\.[0-9a-f]{32}\.[0-9a-f]{64}")
SESSION_SECONDS = 30 * 24 * 60 * 60
NO_STORE = {"Cache-Control": "private, no-store", "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff"}
AUTH_REQUIRED = {**NO_STORE, "WWW-Authenticate": "Bearer"}


def dev_mode():
    return os.environ.get("EASY_DIFFUSION_DEV_MODE") == "1"


def _key():
    filename = (os.environ.get("EASY_DIFFUSION_BEARER_TOKEN_FILE")
                or os.environ.get("EASY_DIFFUSION_RUN_HISTORY_TOKEN_FILE"))
    if filename:
        path = Path(filename)
        try:
            info = path.lstat()
            if (not path.is_absolute() or not stat.S_ISREG(info.st_mode)
                    or getattr(os, "getuid", lambda: None)() != info.st_uid
                    or info.st_mode & 0o077):
                return None
            with path.open("rb") as stream:
                raw = stream.read(68).rstrip(b"\r\n")
        except OSError:
            return None
    else:
        raw = os.environ.get("EASY_DIFFUSION_BEARER_TOKEN", "").encode("utf-8")
    return raw if TOKEN.fullmatch(raw) else None


def _loopback(host):
    if host is None:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _local(request):
    # Require the actual ASGI peer and the address in the request to be local.
    # Public proxy/Host requests must not enter the unauthenticated developer mode.
    return (request.client is not None and _loopback(request.client.host)
            and _loopback(request.url.hostname)
            and not any(header in request.headers for header in
                        ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "cf-connecting-ip")))


def _bearer(request, key):
    scheme, _, value = request.headers.get("Authorization", "").partition(" ")
    supplied = value.encode("utf-8")
    return (scheme.lower() == "bearer" and TOKEN.fullmatch(supplied) is not None
            and hmac.compare_digest(key, supplied))


def _sign(payload, key):
    return hmac.new(key, b"easy-diffusion-browser-session-v1\0" + payload.encode("ascii"), hashlib.sha256).hexdigest()


def _session_cookie(request):
    return "__Host-ed-session" if request.url.scheme == "https" else "ed-local-session"


def _read_session(request, key):
    value = request.cookies.get(_session_cookie(request), "")
    if value in revoked_sessions or not SESSION.fullmatch(value):
        return False
    expiry, nonce, signature = value.split(".")
    now = int(time.time())
    if not now < int(expiry) <= now + SESSION_SECONDS:
        return False
    return hmac.compare_digest(signature, _sign(f"{expiry}.{nonce}", key))


def _same_origin(request):
    # Login and cookie-authenticated mutations must not be initiated by another site.
    origin = request.headers.get("Origin")
    if request.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
        return False
    if origin is not None:
        return origin == f"{request.url.scheme}://{request.url.netloc}"
    return request.method in ("GET", "HEAD", "OPTIONS")


def _login_page(status=200):
    nonce = secrets.token_urlsafe(24)
    body = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Easy Diffusion C++ — Login</title>
<link rel="stylesheet" href="/media/css/fonts.css">
<link rel="stylesheet" href="/media/css/themes.css">
<link rel="stylesheet" href="/media/css/main.css">
<link rel="stylesheet" href="/media/css/shared.css">
<link rel="stylesheet" href="/media/css/login.css"></head>
<body class="login-page"><main class="login-panel">
<h1>Easy Diffusion C++</h1>
<form id="login" class="ui-flex ui-column ui-gap-10">
<label for="key">Bearer token</label>
<input id="key" type="password" autocomplete="off" placeholder="Enter your bearer token" required>
<button class="primaryButton ui-action-button" type="submit">Login</button>
<button class="button ui-action-button" id="anonymous" type="button">Anonymous Login</button>
<button class="demo-link" id="demo" type="button">View Demo</button>
<small>Anonymous sessions cannot access persistent galleries or history.</small>
<p id="error" role="alert"></p></form></main>
<script nonce="NONCE">
const form = document.getElementById("login");
const key = document.getElementById("key");
async function enter(path, headers) {
  try {
    const response = await fetch(path, {method:"POST", headers, credentials:"same-origin", cache:"no-store"});
    if (response.ok) { location.replace("/"); return; }
    const data = await response.json();
    document.getElementById("error").textContent = data.detail || "Login failed.";
  } catch (_) { document.getElementById("error").textContent = "Connection failed."; }
}
form.addEventListener("submit", event => {
  event.preventDefault();
  const token = key.value.trim(); key.value = "";
  enter("/auth/login", {Authorization:"Bearer " + token});
});
document.getElementById("demo").addEventListener("click", () => enter("/auth/demo", {}));
document.getElementById("anonymous").addEventListener("click", () => enter("/auth/anonymous", {}));
</script></body></html>""".replace("NONCE", nonce)
    return HTMLResponse(body, status_code=status, headers={**NO_STORE,
        "Content-Security-Policy": f"default-src 'none'; style-src 'self'; font-src 'self'; script-src 'nonce-{nonce}'; connect-src 'self'; form-action 'none'; frame-ancestors 'none'; base-uri 'none'"})

def _reject(status, detail, authenticated=False):
    return JSONResponse({"detail": detail}, status_code=status,
                        headers=AUTH_REQUIRED if authenticated else NO_STORE)


anonymous_sessions = set()
demo_sessions = set()
revoked_sessions = {}
task_owners = {}

def install(app):
    from easydiffusion.app import ROOT_DIR
    import user_store
    user_store.initialize(ROOT_DIR)
    configured_key = _key()
    if configured_key:
        user_store.bind_developer(ROOT_DIR, configured_key)
    @app.middleware("http")
    async def access_gate(request: Request, call_next):
        path = request.url.path
        browser_entry = request.method == "GET" and path in ("/", "/legacy")
        if path.startswith("/tunnel/cloudflare/"):
            return _reject(403, "Cloudflare tunnel management is reserved for future admin access.")
        local = _local(request)
        # Shared history and Perchance storage remain closed until separately scoped.
        if path.startswith(("/run-history", "/v1/runs", "/perchance/gallery", "/perchance/file",
                            "/perchance/generated", "/perchance/image",
                            "/perchance-plugin/file", "/perchance-plugin/image")):
            return _reject(403, "Ownership is not yet available.")
        gallery_route = path.startswith(("/gallery/", "/gallery-plugin/"))
        if dev_mode():
            if not local:
                return _reject(403, "Developer mode only accepts direct loopback requests.")
            if (request.headers.get("Origin") is not None or request.headers.get("Sec-Fetch-Site") is not None) and not _same_origin(request):
                return _reject(403, "Developer mode does not accept cross-origin browser requests.")
            if not gallery_route and not path.startswith(("/auth/", "/civitai-api/civitai/import")):
                request.state.render_identity = "developer"
                return await call_next(request)

        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        bearer = user_store.authenticate(ROOT_DIR, token) if scheme.lower() == "bearer" and TOKEN.fullmatch(token.encode()) else None
        if request.headers.get("Authorization") and not bearer:
            return _reject(401, "Invalid bearer key.", authenticated=True)
        if bearer and request.url.scheme != "https" and not local:
            return _reject(403, "Use HTTPS for bearer authentication.")
        # This exact endpoint is authorized by a per-render capability, not by
        # a browser cookie. It does not grant anonymous access to other routes.
        if RESULT_ROUTE.fullmatch(path) and request.method == "GET":
            if request.url.scheme != "https" and not local:
                return _reject(403, "Use HTTPS for render request keys.")
            if not _same_origin(request):
                return _reject(403, "Cross-origin requests are not allowed.")
            response = await call_next(request)
            response.headers.update(NO_STORE)
            return response
        if path in ("/auth/anonymous", "/auth/demo") and request.method == "POST":
            if not _same_origin(request):
                return _reject(403, "Login requires the website origin.")
            anonymous_id = secrets.token_hex(32)
            demo_sessions.discard(request.cookies.get("ed-anonymous", ""))
            anonymous_sessions.add(anonymous_id)
            if path == "/auth/demo":
                demo_sessions.add(anonymous_id)
            response = JSONResponse({"anonymous": True}, headers=NO_STORE)
            response.set_cookie("ed-anonymous", anonymous_id, httponly=True, samesite="strict", secure=request.url.scheme == "https")
            response.delete_cookie(_session_cookie(request), path="/")
            return response

        if path == "/auth/login" and request.method == "POST":
            if not bearer:
                return _reject(401, "Bearer key required.", authenticated=True)
            if not _same_origin(request):
                return _reject(403, "Login requires the website origin.")
            expires = int(time.time()) + SESSION_SECONDS
            payload = user_store.create_session(ROOT_DIR, bearer["id"], expires)
            response = JSONResponse({"signed_in": True}, headers=NO_STORE)
            response.set_cookie(_session_cookie(request), payload,
                                httponly=True, secure=request.url.scheme == "https",
                                samesite="strict", max_age=SESSION_SECONDS, path="/")
            demo_sessions.discard(request.cookies.get("ed-anonymous", ""))
            anonymous_sessions.discard(request.cookies.get("ed-anonymous", ""))
            response.delete_cookie("ed-anonymous", path="/")
            return response

        same_site_browser = (
            request.headers.get("Sec-Fetch-Site") == "same-origin"
            or request.headers.get("Origin") == f"{request.url.scheme}://{request.url.netloc}"
            or browser_entry
        )
        session = user_store.read_session(ROOT_DIR, request.cookies.get(_session_cookie(request), "")) if same_site_browser and _same_origin(request) else None
        user = bearer or session
        request.state.user = user
        if path == "/auth/status" and request.method == "GET":
            return JSONResponse({"authenticated": bool(user), "user": user, "access_level": user["access_level"] if user else -1,
                                 "demo": not user and request.cookies.get("ed-anonymous") in demo_sessions,
                                 "anonymous": request.cookies.get("ed-anonymous") in anonymous_sessions,
                                 "local_developer": bool(dev_mode() and local)}, headers=NO_STORE)
        if path == "/auth/logout" and request.method == "POST":
            if not _same_origin(request):
                return _reject(403, "Logout requires the website origin.")
            demo_sessions.discard(request.cookies.get("ed-anonymous", ""))
            anonymous_sessions.discard(request.cookies.get("ed-anonymous", ""))
            user_store.revoke_session(ROOT_DIR, request.cookies.get(_session_cookie(request), ""))
            response = JSONResponse({"signed_out": True}, headers=NO_STORE)
            response.delete_cookie(_session_cookie(request), path="/", secure=request.url.scheme == "https",
                                   httponly=True, samesite="strict")
            response.delete_cookie("ed-anonymous", path="/", secure=request.url.scheme == "https",
                                   httponly=True, samesite="strict")
            return response
        if browser_entry and not bearer and not session and request.cookies.get("ed-anonymous") not in anonymous_sessions:
            return _login_page()
        if gallery_route and not user:
            return _reject(403, "Gallery account required.")
        if request.headers.get("Origin") is not None and not _same_origin(request):
            return _reject(403, "Cross-origin requests are not allowed.")
        anonymous_id = request.cookies.get("ed-anonymous", "")
        if anonymous_id not in anonymous_sessions:
            if not bearer and not session and not path.startswith("/media/"):
                return _reject(401, "Choose Login or Anonymous Login first.")
            anonymous_id = ""
        identity = f"user:{user['id']}" if user else anonymous_id
        request.state.render_identity = identity
        request.state.encrypted_render_allowed = bool(user or (anonymous_id and anonymous_id not in demo_sessions))
        result_action = request.method == "POST" and RESULT_ACTION.fullmatch(path)
        if result_action:
            if request.url.scheme != "https" and not local:
                return _reject(403, "Use HTTPS for encrypted render actions.")
            if not _same_origin(request):
                return _reject(403, "This action requires the website origin.")
        if (path == "/render" and request.method == "POST" and KEY_HEADER in request.headers
                and request.url.scheme != "https" and not local):
            return _reject(403, "Use HTTPS for render request keys.")
        match = re.fullmatch(r"/image/(?:stream|tmp)/(\d+)(?:/\d+)?", path)
        if match and task_owners.get(int(match.group(1))) != identity:
            return _reject(404, "Task not found.")
        if path == "/image/stop":
            try:
                owned = task_owners.get(int(request.query_params.get("task", ""))) == identity
            except ValueError:
                owned = False
            if not owned:
                return _reject(404, "Task not found.")
        if path.startswith(("/civitai-api", "/huggingface-api")) and (not user or user["access_level"] not in (1, 2)):
            return _reject(403, "Developer or admin access required.")
        if path == "/device-profiles" and (not user or user["access_level"] not in (1, 2)):
            return _reject(403, "Developer or admin access required.")
        if path == "/clear-vram" and (not user or user["access_level"] not in (1, 2)):
            return _reject(403, "Developer or admin access required.")
        if path == "/server/reset" and (not user or user["access_level"] != 1):
            return _reject(403, "Developer access required.")
        if not bearer and not session:
            public = path in ("/", "/legacy", "/ping", "/render", "/filter", "/video", "/image/stop") or match or result_action or path.startswith(("/media/", "/plugins/")) or path in ("/get/model", "/get/lora", "/get/vae", "/get/tipo", "/get/system_info", "/get/app_config", "/get/ui_plugins", "/get/modifiers", "/get/models", "/get/other", "/get/backend_devices", "/get/sampling_optimizations")
            if not public:
                return _reject(401, "Bearer key required.", authenticated=True)
        response = await call_next(request)
        response.headers.update(NO_STORE)
        return response
