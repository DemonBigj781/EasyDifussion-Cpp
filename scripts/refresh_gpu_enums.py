#!/usr/bin/env python3
"""Retrieve the upstream GPU catalog; no inference or startup integration."""
import argparse
import json
import os
import re
from pathlib import Path
import tempfile
import time
from urllib.request import Request, urlopen

URL = "https://raw.githubusercontent.com/onepunk/open-gpu-db/main/dist/catalog.json"
DEFAULT = Path(__file__).resolve().parents[1] / "data" / "gpu-catalog" / "gpu-enums.json"
LIMIT = 32 * 1024 * 1024

def validate(data):
    if not isinstance(data, dict) or not re.fullmatch(r"1(?:\.[0-9]+)*", str(data.get("schema_version", ""))):
        raise ValueError("Unsupported GPU catalog schema")
    records = data.get("gpus")
    if not isinstance(records, list) or not records or not isinstance(data.get("sources"), list):
        raise ValueError("Missing GPU records or provenance")
    ids = set()
    for record in records:
        if not isinstance(record, dict) or not all(isinstance(record.get(k), str) and record[k].strip() for k in ("id", "name", "vendor")):
            raise ValueError("Invalid GPU record")
        if record["id"] in ids:
            raise ValueError("Duplicate GPU identifier")
        ids.add(record["id"])
    return len(records)

def refresh(path, max_age=7*86400, force=False):
    if not force and path.exists() and 0 <= time.time()-path.stat().st_mtime < max_age:
        try:
            return validate(json.loads(path.read_bytes())), "cached"
        except (ValueError, OSError):
            pass
    with urlopen(Request(URL, headers={"User-Agent":"EasyDiffusion-CPP GPU catalog updater"}), timeout=30) as response:
        raw = response.read(LIMIT+1)
    if len(raw)>LIMIT:
        raise ValueError("GPU catalog exceeds size limit")
    count = validate(json.loads(raw))
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return count, "updated"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        count, status = refresh(args.output, force=args.force)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"GPU catalog refresh failed; existing file untouched: {exc}\n")
    print(f"GPU catalog {status}: {count} records ({args.output})")

if __name__ == "__main__":
    main()
