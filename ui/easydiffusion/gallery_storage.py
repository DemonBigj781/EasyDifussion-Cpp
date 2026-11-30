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
