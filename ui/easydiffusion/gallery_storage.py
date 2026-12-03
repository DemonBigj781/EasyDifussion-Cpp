"""Operator-controlled gallery storage; never accept client paths."""
import os
from pathlib import Path

def directory(root, user_id=None):
    base = Path(os.environ.get("EASY_DIFFUSION_GALLERY_ROOT") or Path(root) / "outputs" / "galleries").expanduser().resolve()
    if user_id is not None and (type(user_id) is not int or user_id < 1):
        raise ValueError("Invalid user ID")
    target = base / ("anonymous" if user_id is None else f"user_{user_id}")
    if target.is_symlink():
        raise ValueError("Gallery directory must not be a symlink")
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    return target


def is_gallery_path(root, path):
    base = Path(os.environ.get("EASY_DIFFUSION_GALLERY_ROOT") or Path(root) / "outputs" / "galleries").expanduser().resolve()
    return Path(path).resolve().is_relative_to(base)


def assign_output(root, user, request, kiosk=False):
    """Bind persistence to the authenticated account before queueing."""
    import uuid
    persist = bool(user) and not kiosk and request.get("temporary_output") is not True
    owner = user["id"] if persist else None
    request["temporary_output"] = not persist
    request["gallery_owner_id"] = owner
    request["save_to_disk_path"] = str(directory(root, owner)) if persist else None
    request["session_id"] = uuid.uuid4().hex
