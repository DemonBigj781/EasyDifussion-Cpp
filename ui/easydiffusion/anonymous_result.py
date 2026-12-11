"""A short-lived, read-only capability for one anonymous image render."""
import asyncio
import base64
from dataclasses import dataclass
from io import BytesIO
import json
import re
import secrets
from threading import Lock
from time import monotonic as _now
import weakref
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from PIL import Image

RESULT_PATH = "/image/result"
KEY_HEADER = "X-Render-Request-Key"
KEY = re.compile(r"[A-Za-z0-9_-]{43}")
GENERATION = r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
RESULT_ROUTE = re.compile(rf"{RESULT_PATH}/{GENERATION}\.enc")
RESULT_ACTION = re.compile(rf"{RESULT_PATH}/{GENERATION}\.enc/(?:cancel|received)")
AAD_PREFIX = b"EasyDiffusion anonymous PNG v1:"
METADATA_AAD = b"EasyDiffusion account metadata v1:"
DATA_URI = re.compile(r"^data:image/(?:png|jpeg|webp);base64,", re.IGNORECASE)
MAX_BUFFER_BYTES = 128 * 1024 * 1024
NO_STORE = {"Cache-Control": "private, no-store", "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff"}


@dataclass
class _Result:
    expires: float
    cipher: object
    owner: str
    account_target: object = None
    task_ref: object = None
    sealed: bytes = None
    failed: bool = False


class AnonymousResults:
    def __init__(self, get_task, stop_task=None, ttl=5 * 60, capacity=4096):
        self._get_task = get_task
        self._ttl = ttl
        self._stop_task = stop_task
        self._capacity = capacity
        self._entries = {}
        self._lock = Lock()
        self._sweeper = None
        self.router = APIRouter()
        self.router.add_api_route(RESULT_PATH + "/{generation}.enc", self.read, methods=["GET"],
                                  response_class=Response,
                                  responses={200: {"content": {"application/octet-stream": {}}}})
        self.router.add_api_route(RESULT_PATH + "/{generation}.enc/received", self.received, methods=["POST"])
        if stop_task is not None:
            self.router.add_api_route(RESULT_PATH + "/{generation}.enc/cancel", self.cancel, methods=["POST"])

    @staticmethod
    def request_key(request: Request):
        value = request.headers.get(KEY_HEADER)
        if value is None:
            return None
        if not getattr(request.state, "encrypted_render_allowed", False):
            raise HTTPException(403, "Render request keys are unavailable in this session.", headers=NO_STORE)
        if not KEY.fullmatch(value):
            raise HTTPException(400, "Use a 32-byte base64url request key (no padding).", headers=NO_STORE)
        key = base64.urlsafe_b64decode(value + "=")
        if base64.urlsafe_b64encode(key).decode("ascii").rstrip("=") != value:
            raise HTTPException(400, "Use canonical base64url encoding for the request key.", headers=NO_STORE)
        return key

    @staticmethod
    def cipher(key):
        if key is None:
            return None
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError:
            raise HTTPException(503, "Encrypted rendering is unavailable.", headers=NO_STORE) from None
        return AESGCM(key)

    def _prune(self, now):
        for generation, result in list(self._entries.items()):
            if result.task_ref is not None and result.sealed is None and result.cipher is not None:
                task = result.task_ref()
                if task is None or task.error:
                    result.cipher = None
                    result.failed = True
                    result.expires = min(result.expires, now + self._ttl)
            if result.expires <= now:
                del self._entries[generation]

    async def start(self):
        async def sweep():
            while True:
                await asyncio.sleep(15)
                with self._lock:
                    self._prune(_now())

        self._sweeper = asyncio.create_task(sweep())

    async def stop(self):
        if self._sweeper is not None:
            self._sweeper.cancel()
            try:
                await self._sweeper
            except asyncio.CancelledError:
                pass
        with self._lock:
            self._entries.clear()

    def submit(self, cipher, render, owner, account_target=None):
        now = _now()
        with self._lock:
            self._prune(now)
            if len(self._entries) >= self._capacity:
                raise HTTPException(503, "Too many anonymous render results.", headers=NO_STORE)
            while True:
                generation = str(uuid4())
                if generation not in self._entries:
                    break
            entry = self._entries[generation] = _Result(now + 30 * 60, cipher, owner, account_target)
        try:
            payload = json.loads(render(lambda data, metadata=None: self._complete(generation, data, metadata)).body)
            task = self._get_task(payload["task"])
            if task is None:
                raise HTTPException(503, "Render result is unavailable.", headers=NO_STORE)
            with self._lock:
                entry.task_ref = weakref.ref(task)
        except Exception:
            with self._lock:
                self._entries.pop(generation, None)
            raise
        return JSONResponse({"status": "accepted", "generation": generation,
                             "result": f"{RESULT_PATH}/{generation}.enc"},
                            status_code=202, headers=NO_STORE)

    def _complete(self, generation, data, metadata=None):
        with self._lock:
            entry = self._entries.get(generation)
            if entry is None or entry.cipher is None or entry.expires <= _now():
                return
            cipher = entry.cipher
        try:
            sealed = self._seal(cipher, generation, data)
            encrypted_metadata = None
            if entry.account_target is not None:
                nonce = secrets.token_bytes(12)
                plain = json.dumps(metadata, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
                encrypted_metadata = base64.b64encode(nonce + cipher.encrypt(
                    nonce, plain, METADATA_AAD + generation.encode("ascii")
                )).decode("ascii")
        except (KeyError, IndexError, TypeError, OSError, ValueError, Image.DecompressionBombError):
            sealed = None
        with self._lock:
            if self._entries.get(generation) is not entry or entry.cipher is not cipher:
                return
            self._prune(_now())
            if self._entries.get(generation) is not entry or entry.cipher is not cipher:
                return
            used = sum(len(r.sealed) for r in self._entries.values() if r.sealed is not None)
            if sealed is not None and used + len(sealed) > MAX_BUFFER_BYTES:
                sealed = None
            if sealed is not None and entry.account_target is not None:
                try:
                    entry.account_target.save(generation, sealed, encrypted_metadata)
                except OSError:
                    sealed = None
            entry.sealed = sealed
            entry.failed = sealed is None
            entry.cipher = None
            entry.expires = _now() + self._ttl

    def received(self, generation: str, request: Request):
        with self._lock:
            self._prune(_now())
            entry = self._entries.get(generation)
            identity = getattr(request.state, "render_identity", "")
            if not identity or not entry or entry.owner != identity:
                raise HTTPException(404, "Render result not found.", headers=NO_STORE)
            if entry.sealed is None:
                raise HTTPException(409, "No encrypted result to acknowledge.", headers=NO_STORE)
            del self._entries[generation]
        return Response(status_code=204, headers=NO_STORE)

    def cancel(self, generation: str, request: Request):
        with self._lock:
            self._prune(_now())
            entry = self._entries.get(generation)
            identity = getattr(request.state, "render_identity", "")
            task = entry.task_ref() if entry and entry.task_ref is not None else None
            if not identity or not entry or entry.owner != identity or task is None:
                raise HTTPException(404, "Render result not found.", headers=NO_STORE)
            if entry.cipher is None:
                raise HTTPException(409, "Render is already complete.", headers=NO_STORE)
            # Claim cancellation before interrupting the worker, so a late image cannot replace it.
            entry.cipher = None
            entry.failed = True
            entry.expires = _now() + self._ttl
        if self._get_task(task.id) is task:
            self._stop_task(task.id)
        return Response(status_code=204, headers=NO_STORE)

    def read(self, generation: str, request: Request):
        if KEY_HEADER in request.headers:
            raise HTTPException(400, "Send only the generation number when polling.", headers=NO_STORE)
        if not re.fullmatch(GENERATION, generation):
            raise HTTPException(404, "Render result not found.", headers=NO_STORE)
        with self._lock:
            self._prune(_now())
            entry = self._entries.get(generation)
            if entry is None:
                raise HTTPException(404, "Render result not found.", headers=NO_STORE)
            if entry.failed:
                raise HTTPException(409, "Render has no retrievable image.", headers=NO_STORE)
            sealed = entry.sealed
        if sealed is None:
            raise HTTPException(425, "Render result is not ready.",
                                headers={**NO_STORE, "Retry-After": "2"})
        return Response(sealed, media_type="application/octet-stream",
                        headers={**NO_STORE, "Content-Disposition": f'attachment; filename="{generation}.enc"'})

    @staticmethod
    def _seal(cipher, generation, data):
        if not isinstance(data, str):
            raise ValueError("Image data is not a string.")
        encoded = DATA_URI.sub("", data, count=1)
        with Image.open(BytesIO(base64.b64decode(encoded, validate=True)),
                        formats=("PNG", "JPEG", "WEBP")) as original:
            # Copy pixels only so source metadata is not carried into PNG.
            mode = "RGBA" if "A" in original.getbands() or "transparency" in original.info else "RGB"
            converted = original.convert(mode)
            pixels = Image.frombytes(mode, converted.size, converted.tobytes())
        out = BytesIO()
        pixels.save(out, "PNG")
        nonce = secrets.token_bytes(12)
        return nonce + cipher.encrypt(nonce, out.getvalue(), AAD_PREFIX + generation.encode("ascii"))
