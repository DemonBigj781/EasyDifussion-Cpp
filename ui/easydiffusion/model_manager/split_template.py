"""Verified companion defaults for a standalone Diffusers-format SD 1.5 UNet GGUF."""

import os
from pathlib import PurePosixPath
import struct

TEMPLATE = "sd15_unet_gguf"
DEFAULT_VAE = "vae-ft-mse-840000-ema-pruned"
DEFAULT_CLIP = "clip_l"
_HEADER_ERRORS = (OSError, KeyError, TypeError, ValueError, OverflowError, struct.error)


def matches_sd15_unet(header):
    def shape(key):
        return tuple(header.get(key, {}).get("shape", ()))

    return (
        shape("conv_in.weight") in ((3, 3, 4, 320), (256, 45))
        and shape("down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight") == (768, 320)
        and not any(
            key.startswith(("first_stage_model.", "cond_stage_model.", "conditioner.", "text_model.", "vae."))
            or key.endswith("token_embedding.weight")
            for key in header
        )
    )


def split_template(path):
    if not path or not os.fspath(path).lower().endswith(".gguf"):
        return None
    from easydiffusion.utils.model_identifier import read_gguf_header

    try:
        return TEMPLATE if matches_sd15_unet(read_gguf_header(path)) else None
    except _HEADER_ERRORS:
        return None


def component_matches(path, kind):
    from easydiffusion.utils.model_identifier import identify_vae_latent_family, read_safetensors_header

    # Offer only the container type tested by this first template.
    if not os.fspath(path).lower().endswith((".safetensors", ".sft")):
        return False
    try:
        if kind == "vae":
            header = read_safetensors_header(path)
            return (
                tuple(header.get("decoder.conv_in.weight", {}).get("shape", ())) == (512, 4, 3, 3)
                and identify_vae_latent_family(path) == "v1"
            )
        header = read_safetensors_header(path)
        return (
            tuple(header.get("text_model.embeddings.token_embedding.weight", {}).get("shape", ())) == (49408, 768)
            and tuple(header.get("text_model.embeddings.position_embedding.weight", {}).get("shape", ())) == (77, 768)
        )
    except _HEADER_ERRORS:
        return False


def model_id(value):
    return (
        isinstance(value, str) and bool(value.strip()) and len(value) <= 512
        and not any(c in value for c in ("\\", ":", "\x00"))
        and not PurePosixPath(value).is_absolute() and ".." not in value.split("/")
    )


def sd15_components(vae, clip, resolve):
    """Resolve each Unspecified slot independently without auto-downloading anything."""
    def select(value, default, kind, label):
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        unspecified = value in (None, "", []) or (isinstance(value, str) and value.lower() == "unspecified")
        name = default if unspecified else value
        if not model_id(name):
            raise ValueError(f"Choose one installed {label} for the split SD 1.5 model.")
        installed = resolve(name, kind)
        if not installed:
            if unspecified:
                raise ValueError(f"No default {label} is installed for split SD 1.5. Install {default} or select a compatible model.")
            raise ValueError(f"The selected {label} is not installed for split SD 1.5.")
        if not component_matches(installed, kind):
            raise ValueError(f"Choose a compatible SD 1.5 {label} in SafeTensors format.")
        return name

    return {"vae": select(vae, DEFAULT_VAE, "vae", "VAE"),
            "text-encoder": [select(clip, DEFAULT_CLIP, "text-encoder", "CLIP-L")]}
