"""Audit public GGML declarations for the EasyDiffusion middleware.

Header presence is discovery evidence, not proof of link, backend or model support.
Missing behavior is never silently emulated or enabled by this module.
"""
import argparse
import json
import re
from pathlib import Path

MANIFEST = Path(__file__).with_name("ggml_features.json")
_FUNCTION = re.compile(r"\bGGML_API\b[^;{}#]*?\b(ggml_[a-zA-Z0-9_]+)\s*\(", re.S)
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_TYPE_BLOCK = re.compile(r"enum ggml_type\s*\{([^}]+)\}", re.S)


def declarations(root):
    include = Path(root) / "include"
    main = include / "ggml.h"
    if not main.is_file():
        raise ValueError(f"No GGML source include/ggml.h in {root}")
    functions = set()
    for header in include.glob("*.h"):
        functions.update(_FUNCTION.findall(_COMMENT.sub("", header.read_text(encoding="utf-8"))))
    type_block = _TYPE_BLOCK.search(_COMMENT.sub("", main.read_text(encoding="utf-8")))
    if not type_block:
        raise ValueError(f"Unable to locate the GGML tensor type enum in {main}")
    tensor_types = set(re.findall(r"\bGGML_TYPE_[A-Z0-9_]+\b", type_block[1]))
    return functions, tensor_types


def audit(root, features=None):
    if features is None:
        features = json.loads(MANIFEST.read_text(encoding="utf-8"))["features"]
    functions, tensor_types = declarations(root)
    for feature in features:
        required = feature["functions"] + feature["types"]
        missing = sorted((set(feature["functions"]) - functions) | (set(feature["types"]) - tensor_types))
        state = "manual_verification" if not required else "missing_declarations" if missing else "declared_unverified"
        yield {"id": feature["id"], "state": state, "missing": missing,
               "kind": feature["kind"], "plan": feature["plan"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path, help="Root of an untouched GGML source tree")
    args = parser.parse_args()
    try:
        report = list(audit(args.tree))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
