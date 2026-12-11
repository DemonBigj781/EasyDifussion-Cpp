"""Private, explicit saves for reusable experimental inputs, never gallery assets."""
import base64
from contextlib import closing, contextmanager
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from PIL import Image
from starlette.concurrency import run_in_threadpool


PREFIX = "/experimental-inventory"
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,100}\Z")
ROLES = {"positive", "negative", "neutral", "edit"}
MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
NO_STORE = {"Cache-Control": "private, no-store", "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff"}
MAX_IMAGE = 16 * 1024 * 1024
MAX_META = {"text": 512 * 1024, "controlnet": 16 * 1024}
QUOTA = {"text": 8 * 1024 * 1024, "controlnet": 512 * 1024 * 1024}


@contextmanager
def database(root):
    path = Path(root) / "experimental-input-inventories.sqlite3"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        os.close(fd)
    with closing(sqlite3.connect(path, timeout=5)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS inventory (
            owner INTEGER NOT NULL, kind TEXT NOT NULL, id TEXT NOT NULL,
            record TEXT NOT NULL, blob BLOB, mime TEXT, touched INTEGER NOT NULL,
            PRIMARY KEY (owner, kind, id))""")
        with db:
            yield db


def check_kind(kind):
    if kind not in MAX_META:
        raise HTTPException(404, "Unknown input inventory")


def check_id(id):
    if not IDENTIFIER.fullmatch(id):
        raise HTTPException(400, "Invalid inventory record identifier")


def list_records(root, owner, kind):
    with database(root) as db:
        return [json.loads(record) for (record,) in db.execute(
            "SELECT record FROM inventory WHERE owner=? AND kind=? ORDER BY touched DESC, id",
            (owner, kind))]


def validate_record(kind, id, payload):
    if not isinstance(payload, dict) or set(payload) - {"record", "blob"}:
        raise HTTPException(400, "Expected one inventory record")
    record = payload.get("record")
    if not isinstance(record, dict) or record.get("id") != id:
        raise HTTPException(400, "Inventory record identifier does not match")
    try:
        meta = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        size = len(meta.encode("utf-8"))
    except (ValueError, UnicodeError, RecursionError) as err:
        raise HTTPException(400, "Invalid inventory metadata") from err
    if size > MAX_META[kind]:
        raise HTTPException(413, "Inventory record too large")
    encoded = payload.get("blob")
    if kind == "text":
        roles = record.get("role")
        typ = record.get("kind")
        entries = record.get("entries")
        name = record.get("name", "")
        if (encoded is not None or not isinstance(roles, str) or roles not in ROLES
                or typ not in ("entry", "set") or not isinstance(entries, list)
                or not all(isinstance(text, str) for text in entries)
                or (typ == "entry" and len(entries) != 1)
                or (typ == "set" and len(entries) < 2)
                or not isinstance(name, str) or len(name) > 120):
            raise HTTPException(400, "Expected a single text entry or an ordered text set")
        return record, meta, None, None
    preprocessor = record.get("preprocessor")
    if not isinstance(preprocessor, str) or not preprocessor.strip() or len(preprocessor) > 160:
        raise HTTPException(400, "ControlNet references need an originating preprocessor")
    if not isinstance(encoded, str) or not encoded:
        raise HTTPException(400, "ControlNet references need an image")
    if len(encoded) > 4 * ((MAX_IMAGE + 2) // 3):
        raise HTTPException(413, "ControlNet image exceeds 16 MiB")
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_IMAGE:
            raise HTTPException(413, "ControlNet image exceeds 16 MiB")
        with Image.open(io.BytesIO(raw)) as image:
            if (image.format not in MIME or image.width * image.height > 40_000_000
                    or getattr(image, "n_frames", 1) != 1):
                raise HTTPException(400, "Expected a single supported PNG, JPEG or WebP image")
            mime = MIME[image.format]
            image.verify()
    except (ValueError, OSError, Image.DecompressionBombError) as err:
        raise HTTPException(400, "Invalid ControlNet image") from err
    return record, meta, raw, mime


def save_record(root, owner, kind, id, payload):
    record, meta, raw, mime = validate_record(kind, id, payload)
    with database(root) as db:
        # Reserve the quota and write atomically against other tabs.
        db.execute("BEGIN IMMEDIATE")
        size, count = db.execute(
            """SELECT COALESCE(SUM(length(CAST(record AS BLOB)) + COALESCE(length(blob),0)),0),COUNT(*)
               FROM inventory WHERE owner=? AND kind=? AND id<>?""", (owner, kind, id)).fetchone()
        if size + len(meta.encode("utf-8")) + len(raw or b"") > QUOTA[kind] or count >= 2048:
            raise HTTPException(413, "Input inventory full; remove unused saved items first")
        db.execute("""INSERT INTO inventory VALUES (?,?,?,?,?,?,?)
                      ON CONFLICT(owner,kind,id) DO UPDATE SET
                      record=excluded.record, blob=excluded.blob, mime=excluded.mime, touched=excluded.touched""",
                   (owner, kind, id, meta, raw, mime, time.time_ns()))
    return record


def get_image(root, owner, id):
    with database(root) as db:
        row = db.execute("SELECT blob,mime FROM inventory WHERE owner=? AND kind='controlnet' AND id=?",
                         (owner, id)).fetchone()
    if not row or not row[0]:
        raise HTTPException(404, "Saved ControlNet image not found")
    return row


def delete_record(root, owner, kind, id):
    with database(root) as db:
        deleted = db.execute("DELETE FROM inventory WHERE owner=? AND kind=? AND id=?",
                             (owner, kind, id)).rowcount
    if not deleted:
        raise HTTPException(404, "Saved input not found")


def create_inventory_router(root, kiosk_enabled):
    router = APIRouter(prefix=PREFIX)

    def owner(request, blob=False):
        user = getattr(request.state, "user", None)
        verified = user.get("id") if isinstance(user, dict) else None
        origin = request.headers.get("origin")
        expected = request.query_params.get("owner") if blob else request.headers.get("x-ed-inventory-owner")
        if (type(verified) is not int or verified < 1 or expected != str(verified) or kiosk_enabled()
                or request.headers.get("sec-fetch-site") in ("cross-site", "same-site")
                or (origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}")):
            raise HTTPException(403, "This input inventory requires the matching signed-in account")
        return verified

    @router.get("/{kind}")
    def items(kind: str, request: Request):
        who = owner(request)
        check_kind(kind)
        return JSONResponse(list_records(root(), who, kind), headers=NO_STORE)

    @router.put("/{kind}/{id}")
    async def save(kind: str, id: str, request: Request):
        who = owner(request)
        check_kind(kind)
        check_id(id)
        limit = MAX_META[kind] * 6 + (4 * ((MAX_IMAGE + 2) // 3) if kind == "controlnet" else 0) + 1024
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > limit:
                raise HTTPException(413, "Input inventory payload too large")
            content.extend(chunk)
        try:
            payload = json.loads(content)
        except (ValueError, UnicodeError, RecursionError) as err:
            raise HTTPException(400, "Invalid inventory payload") from err
        saved = await run_in_threadpool(save_record, root(), who, kind, id, payload)
        return JSONResponse(saved, headers=NO_STORE)

    @router.get("/controlnet/{id}/blob")
    def image(id: str, request: Request):
        who = owner(request, blob=True)
        check_id(id)
        data, mime = get_image(root(), who, id)
        return Response(data, media_type=mime, headers=NO_STORE)

    @router.delete("/{kind}/{id}")
    def remove(kind: str, id: str, request: Request):
        who = owner(request)
        check_kind(kind)
        check_id(id)
        delete_record(root(), who, kind, id)
        return Response(status_code=204, headers=NO_STORE)

    return router
