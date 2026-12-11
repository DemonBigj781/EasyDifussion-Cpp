"""Private account storage for encrypted outputs and their wrapped-key JSON."""
import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from easydiffusion.anonymous_result import GENERATION, NO_STORE
from easydiffusion.gallery_storage import directory

WRAPPED_HEADER = "X-Render-Wrapped-Key"
WRAPPED_KEY = re.compile(r"[A-Za-z0-9_-]{80}")
ADMIN_LABEL = b"EasyDiffusion admin render key v1"
ADMIN_PUBLIC_KEY_FILE = "EASY_DIFFUSION_ADMIN_GALLERY_PUBLIC_KEY_FILE"


def admin_escrow(key):
    filename = os.environ.get(ADMIN_PUBLIC_KEY_FILE)
    if not filename:
        return {}
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    try:
        with open(filename, "rb") as stream:
            pem = stream.read(16385)
        if len(pem) > 16384 or not pem.startswith(b"-----BEGIN PUBLIC KEY-----"):
            raise ValueError("Expected a public SPKI PEM.")
        public = serialization.load_pem_public_key(pem)
        if not isinstance(public, rsa.RSAPublicKey) or not 2048 <= public.key_size <= 4096:
            raise ValueError("Expected a 2048-4096 bit RSA public key.")
        der = public.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        sealed = public.encrypt(key, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),
                                                  algorithm=hashes.SHA256(), label=ADMIN_LABEL))
    except (OSError, TypeError, ValueError):
        raise HTTPException(503, "Admin gallery public key is not usable.", headers=NO_STORE) from None
    return {"admin_key_id": hashlib.sha256(der).hexdigest(),
            "admin_wrapped_key": base64.b64encode(sealed).decode("ascii")}


@dataclass(frozen=True)
class AccountTarget:
    folder: Path
    wrapped_key: str
    escrow: dict

    def save(self, generation, ciphertext, encrypted_metadata):
        assert re.fullmatch(GENERATION, generation)
        with TemporaryDirectory(prefix=".render-", dir=self.folder) as work:
            pair = Path(work) / "pair"
            pair.mkdir(mode=0o700)
            for name, data in (
                (generation + ".enc", ciphertext),
                (generation + ".json", json.dumps({
                    "version": 1, "generation": generation,
                    "wrapped_key": self.wrapped_key, "metadata": encrypted_metadata, **self.escrow,
                }, separators=(",", ":")).encode("ascii")),
            ):
                fd = os.open(pair / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
            pair.rename(self.folder / generation)


class EncryptedAccounts:
    def __init__(self, get_root):
        self._get_root = get_root
        self.router = APIRouter(prefix="/image/account-results")
        self.router.add_api_route("", self.list, methods=["GET"])
        self.router.add_api_route("/{name}", self.fetch, methods=["GET"])
        self.admin_router = APIRouter(prefix="/image/admin-results")
        self.admin_router.add_api_route("", self.admin_list, methods=["GET"])
        self.admin_router.add_api_route("/{owner_id}/{name}", self.admin_fetch, methods=["GET"])

    def folder(self, user):
        target = directory(self._get_root(), user["id"]) / "encrypted-v1"
        target.mkdir(exist_ok=True, mode=0o700)
        if target.is_symlink() or not target.is_dir():
            raise ValueError("Invalid encrypted gallery directory.")
        return target

    def upload_target(self, request, user, request_key):
        wrapped = request.headers.get(WRAPPED_HEADER)
        if wrapped is None:
            return None
        if user is None or request_key is None or not WRAPPED_KEY.fullmatch(wrapped):
            raise HTTPException(400, "Account storage requires a browser-wrapped request key.", headers=NO_STORE)
        return AccountTarget(self.folder(user), wrapped, admin_escrow(request_key))

    def owned_folder(self, request):
        user = getattr(request.state, "user", None)
        if not user:
            raise HTTPException(401, "Sign in to access encrypted account results.", headers=NO_STORE)
        return self.folder(user)

    def list(self, request: Request):
        items = self._entries(self.owned_folder(request))
        return JSONResponse({"generations": [name for _, name in sorted(items, reverse=True)[:100]]}, headers=NO_STORE)

    @staticmethod
    def _entries(folder):
        items = []
        for pair in folder.iterdir():
            if not re.fullmatch(GENERATION, pair.name) or pair.is_symlink() or not pair.is_dir():
                continue
            if any((pair / (pair.name + suffix)).is_symlink()
                   or not (pair / (pair.name + suffix)).is_file() for suffix in (".enc", ".json")):
                continue
            items.append((pair.stat().st_mtime_ns, pair.name))
        return items

    @staticmethod
    def _admin(request):
        user = getattr(request.state, "user", None)
        if not user or user["access_level"] != 2:
            raise HTTPException(403, "Administrator access required.", headers=NO_STORE)

    def admin_list(self, request: Request):
        self._admin(request)
        base = Path(os.environ.get("EASY_DIFFUSION_GALLERY_ROOT") or Path(self._get_root()) / "outputs" / "galleries").expanduser().resolve()
        entries = []
        if base.is_dir():
            for candidate in base.iterdir():
                match = re.fullmatch(r"user_([1-9][0-9]{0,18})", candidate.name)
                folder = candidate / "encrypted-v1"
                if not match or candidate.is_symlink() or folder.is_symlink() or not folder.is_dir():
                    continue
                entries.extend((modified, int(match[1]), generation) for modified, generation in self._entries(folder))
        return JSONResponse({"results": [{"owner": owner, "generation": generation}
                             for _, owner, generation in sorted(entries, reverse=True)[:100]]}, headers=NO_STORE)

    def admin_fetch(self, owner_id: int, name: str, request: Request):
        self._admin(request)
        if owner_id < 1:
            raise HTTPException(404, "Encrypted account result not found.", headers=NO_STORE)
        base = Path(os.environ.get("EASY_DIFFUSION_GALLERY_ROOT") or Path(self._get_root()) / "outputs" / "galleries").expanduser().resolve()
        owner = base / f"user_{owner_id}"
        folder = owner / "encrypted-v1"
        if owner.is_symlink() or folder.is_symlink() or not folder.is_dir():
            raise HTTPException(404, "Encrypted account result not found.", headers=NO_STORE)
        return self._file(folder, name)

    def fetch(self, name: str, request: Request):
        return self._file(self.owned_folder(request), name)

    @staticmethod
    def _file(folder, name):
        match = re.fullmatch(rf"({GENERATION})\.(enc|json)", name)
        if not match:
            raise HTTPException(404, "Encrypted account result not found.", headers=NO_STORE)
        parent = folder / match[1]
        path = parent / name
        if parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise HTTPException(404, "Encrypted account result not found.", headers=NO_STORE)
        return FileResponse(path, media_type="application/octet-stream" if match[2] == "enc" else "application/json",
                            headers=NO_STORE, filename=name)
