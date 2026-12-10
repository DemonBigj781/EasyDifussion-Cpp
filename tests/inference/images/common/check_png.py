"""Decode the complete output; an automated integrity pass is not a visual review."""
import json
import sys

from PIL import Image


def main():
    path, width, height = sys.argv[1:]
    try:
        with Image.open(path) as png:
            if png.format != "PNG" or png.size != (int(width), int(height)):
                raise ValueError(f"expected PNG {width}x{height}; got {png.format} {png.size}")
            png.verify()
        with Image.open(path) as png:
            png.load()
            if all(lo == hi for lo, hi in png.convert("RGB").getextrema()):
                raise ValueError("uniform image")
    except (OSError, ValueError) as exc:
        print(json.dumps({"integrity": "FAIL", "reason": str(exc)}))
        return 1
    print(json.dumps({"integrity": "PASS", "visual": "UNREVIEWED", "backend": "CHECK_LOG"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
