"""Refresh public Civitai catalog; retain bundled fallback on failure."""
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("ModelType", "ModelFileType", "BaseModel", "ActiveBaseModel", "BaseModelType")

def refresh():
    target = ROOT / "ui" / "media" / "data" / "civitai-enums.json"
    try:
        with urlopen(Request("https://civitai.com/api/v1/enums", headers={"User-Agent":"EasyDiffusion-Cpp"}), timeout=10) as response:
            data = json.load(response)
        if not all(isinstance(data.get(k), list) and data[k] and all(isinstance(v,str) for v in data[k]) for k in KEYS):
            raise ValueError("Incomplete enum catalog")
        with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as f:
            json.dump(data, f, indent=2)
            name = f.name
        os.replace(name, target)
        print("Civitai enum catalog refreshed")
    except Exception as exc:
        print(f"Civitai enum refresh unavailable; retaining cached catalog ({type(exc).__name__})")

if __name__ == "__main__":
    refresh()
