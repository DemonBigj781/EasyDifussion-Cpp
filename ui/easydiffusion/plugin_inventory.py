"""Discover installed plugin script paths for the experimental read-only inventory."""
import os
from pathlib import Path
from urllib.parse import quote


def add_nested_ui_plugins(legacy, sources, *, include_user=False):
    """Preserve legacy results and add real nested scripts without following links."""
    output = list(dict.fromkeys(legacy))
    seen = set(output)
    for installed, prefix in sources:
        if prefix not in ("core", "user") or (prefix == "user" and not include_user):
            continue
        root = Path(installed).resolve()
        for directory, subdirs, files in os.walk(root, followlinks=False):
            parent = Path(directory)
            subdirs[:] = sorted(name for name in subdirs if not name.startswith(".") and
                               name != "__pycache__" and not (parent / name).is_symlink())
            if parent == root:
                continue  # Root-level paths retain the exact legacy behavior.
            for name in sorted(files):
                path = parent / name
                if (name.startswith(".") or not name.endswith(".plugin.js")
                        or path.is_symlink() or not path.is_file()):
                    continue
                relative = path.relative_to(root).as_posix()
                virtual = f"/plugins/{prefix}/{quote(relative, safe='/')}"
                if virtual not in seen:
                    output.append(virtual)
                    seen.add(virtual)
    return output
