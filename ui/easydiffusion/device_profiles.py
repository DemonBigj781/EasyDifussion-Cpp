import json
import re
from settings_store import connection

MODULES = set("diffusion te llm vae_encode vae_decode controlnet clip_vision ip_adapter photomaker upscaler detector latent_interposer_encode latent_interposer_decode".split())

def profile(root, scope, model, updates=None):
    if scope not in ("image", "image_edit", "animation", "animation_edit", "video", "video_edit") or not isinstance(model, str) or not model or len(model)>1024:
        raise ValueError("Invalid model or scope")
    with connection(root) as db:
        db.execute("CREATE TABLE IF NOT EXISTS device_profiles (scope TEXT, model TEXT, value TEXT NOT NULL, PRIMARY KEY(scope,model))")
        row = db.execute("SELECT value FROM device_profiles WHERE scope=? AND model=?", (scope,model)).fetchone()
        value = json.loads(row[0]) if row else {}
        if updates is not None:
            for module, selector in updates.items():
                if module not in MODULES or not isinstance(selector,str) or not re.fullmatch(r"[A-Za-z0-9_.:/@+ -]{0,128}",selector):
                    raise ValueError("Invalid device assignment")
                if selector: value[module] = selector
                else: value.pop(module,None)
            db.execute("INSERT INTO device_profiles VALUES (?,?,?) ON CONFLICT(scope,model) DO UPDATE SET value=excluded.value",(scope,model,json.dumps(value)))
        return value

def family(tags):
    return next((t for t in tags if t not in ("stable-diffusion","video")), "unknown")

def effective(root, scope, model, kind):
    result = {}
    for key in ("*", "type:"+kind, model):
        result.update(profile(root,scope,key))
    return result

def category_for(scope, req, kind):
    if scope == "video":
        if req.get("motion_module_model"):
            return "animation"
        if kind.startswith("wan_vace"):
            return "video_edit"
        return "video"
    if req.get("init_image") or req.get("mask") or req.get("init_image_mask") or "kontext" in kind or "edit" in kind or kind == "instruct_pix2pix":
        return "image_edit"
    return "image"

def apply(root, scope, req):
    model = req.get("use_stable_diffusion_model")
    req["backend_assignment"] = ""
    if not isinstance(model,str) or not model:
        return
    from easydiffusion.model_manager.list_models import list_models
    metadata = next((m for m in list_models(["stable-diffusion","video"]) if m.get("model")==model), {})
    kind = family(metadata.get("tags",[]))
    scope = category_for(scope, req, kind)
    req["backend_assignment"] = ",".join(f"{k}={v}" for k,v in effective(root,scope,model,kind).items() if v != "automatic")
