"""Privileged VAE diagnostics; runtime classification uses directory assignment."""
from pathlib import Path
import os
import logging

FAMILIES={"sd15":"v1","sdxl":"xl","sd3":"v3","flux":"fx"}
EXTENSIONS={".safetensors",".sft",".gguf",".ckpt",".pt"}

def assigned_family(path):
    for part in reversed(Path(path).parts[:-1]):
        if part.lower() in FAMILIES:
            return FAMILIES[part.lower()]
    return None

def checked_file(root, relative):
    root=Path(root).resolve(strict=True)
    rel=Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Invalid relative model path")
    p=root/rel
    if p.resolve(strict=True)!=p or not p.is_file() or p.suffix.lower() not in EXTENSIONS:
        raise ValueError("Expected a regular model file inside the configured VAE directory")
    return p

def inspect(root, relative):
    from easydiffusion.utils.model_identifier import read_safetensors_header
    p=checked_file(root,relative)
    result={"path":relative,"assigned_family":assigned_family(p)}
    if p.suffix.lower() in {".safetensors",".sft"}:
        h=read_safetensors_header(p)
        result["metadata"]={k:v for k,v in h.get("__metadata__",{}).items() if k in ("modelspec.architecture","latent_family","scaling_factor","shift_factor")}
        result["decoder_shape"]=next((v.get("shape") for k,v in h.items() if k.endswith("decoder.conv_in.weight") and isinstance(v,dict)),None)
    return result

def relocate_offline(root, relative, family):
    """Caller must stop generation service before invoking this maintenance operation."""
    p=checked_file(root,relative)
    directory=next((k for k,v in FAMILIES.items() if v==family),None)
    if directory is None: raise ValueError("Invalid latent family")
    dest=Path(root).resolve()/directory
    dest.mkdir(exist_ok=True)
    if dest.is_symlink(): raise ValueError("Symlink destination not allowed")
    target=dest/p.name
    if target==p: return str(target)
    # Hard link is atomic and refuses overwrite; cross-device moves fail safely.
    os.link(p,target,follow_symlinks=False)
    try: p.unlink()
    except OSError:
        target.unlink()
        raise
    logging.getLogger(__name__).warning("VAE relocated: %s -> %s",p,target)
    return str(target)
