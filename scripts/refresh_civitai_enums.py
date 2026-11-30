"""Refresh public Civitai catalog; retain bundled fallback on failure."""
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ui"))
from settings_store import get_catalog, set_catalog

KEYS = ("ModelType", "ModelFileType", "BaseModel", "ActiveBaseModel", "BaseModelType")

def refresh():
    if get_catalog(ROOT, "civitai_enums") is None:
        set_catalog(ROOT, "civitai_enums", json.loads((ROOT / "data/civitai-enums.json").read_text()))
    try:
        with urlopen(Request("https://civitai.com/api/v1/enums", headers={"User-Agent":"EasyDiffusion-Cpp"}), timeout=10) as response:
            data = json.load(response)
        if not all(isinstance(data.get(k), list) and data[k] and all(isinstance(v,str) for v in data[k]) for k in KEYS):
            raise ValueError("Incomplete enum catalog")
        set_catalog(ROOT, "civitai_enums", data)
        print("Civitai enum catalog refreshed")
    except Exception as exc:
        print(f"Civitai enum refresh unavailable; retaining cached catalog ({type(exc).__name__})")

if __name__ == "__main__":
    refresh()
