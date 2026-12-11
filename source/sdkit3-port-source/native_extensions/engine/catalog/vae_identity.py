"""Conservative VAE classification from tensor headers and explicit metadata."""
import re

def classify(header, config=None):
    config = config or {}
    meta = header.get("__metadata__", {})
    def shape(name):
        return next((v.get("shape") for k,v in header.items()
                     if (k == name or k.endswith("."+name)) and isinstance(v,dict)),None)
    d=shape("decoder.conv_in.weight")
    e=shape("encoder.conv_out.weight")
    channels=d[1] if d and len(d)==4 else None
    result={"family":None,"channels":channels,"confidence":"unknown","reason":"Insufficient format evidence"}
    if channels not in (4,16) or not e or len(e)!=4 or e[0]!=2*channels:
        result["reason"]="Unsupported or incomplete VAE topology"
        return result
    candidates=set()
    for value in (meta.get("modelspec.architecture",""),meta.get("latent_family",""),config.get("latent_family","")):
        value=str(value).lower()
        if value in ("v1","xl","v3","fx"): candidates.add(value)
        elif re.search(r"stable-diffusion-xl|sdxl",value): candidates.add("xl")
        elif re.search(r"stable-diffusion-v1|sd1[.5]",value): candidates.add("v1")
        elif re.search(r"stable-diffusion-3|sd3",value): candidates.add("v3")
        elif "flux" in value: candidates.add("fx")
    scale=config.get("scaling_factor",meta.get("scaling_factor"))
    shift=config.get("shift_factor",meta.get("shift_factor"))
    try:
        scale=float(scale)
        for family,expected,expected_shift in (("v1",.18215,0),("xl",.13025,0),("v3",1.5305,.0609),("fx",.3611,.1159)):
            if abs(scale-expected)<.00001 and (shift is not None and abs(float(shift)-expected_shift)<.00001 or shift is None and expected_shift==0):
                candidates.add(family)
    except (ValueError,TypeError): pass
    if len(candidates)==1:
        family=next(iter(candidates))
        if channels==(4 if family in ("v1","xl") else 16):
            result.update(family=family,confidence="declared",reason="Metadata/config agrees with topology")
        else: result["reason"]="Metadata conflicts with topology"
    elif candidates: result["reason"]="Conflicting format declarations"
    return result
