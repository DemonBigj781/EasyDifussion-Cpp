"""Request contract for independent VAE selections."""
def resolve_vae_selection(req):
    encode=req.get("use_vae_model") or None
    mode=req.get("vae_decode_mode","match")
    explicit=req.get("use_vae_decode_model") or None
    if mode not in ("match","native","explicit"):
        raise ValueError("Invalid Decode VAE mode")
    if mode=="explicit" and not isinstance(explicit,str):
        raise ValueError("Select a Decode VAE")
    if mode!="explicit" and explicit is not None:
        raise ValueError("Unexpected explicit Decode VAE")
    decode=encode if mode=="match" else explicit if mode=="explicit" else None
    return encode,decode

def validate_legacy_vae_execution(req):
    encode,decode=resolve_vae_selection(req)
    if encode!=decode:
        raise ValueError("Independent Encode/Decode VAE execution is not yet supported by the native backend")
    return encode,decode
