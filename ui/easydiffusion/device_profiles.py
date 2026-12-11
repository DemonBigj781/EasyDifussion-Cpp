import json
import re
from settings_store import connection

MODULES = set("diffusion te llm vae_encode vae_decode controlnet clip_vision ip_adapter photomaker upscaler detector latent_interposer_encode latent_interposer_decode".split())

def _tables(db):
    db.execute("CREATE TABLE IF NOT EXISTS device_profiles (scope TEXT, model TEXT, value TEXT NOT NULL, PRIMARY KEY(scope,model))")
    db.execute("CREATE TABLE IF NOT EXISTS device_profile_colocation (scope TEXT, model TEXT, module TEXT, PRIMARY KEY(scope,model,module))")

def _read(db, scope, model):
    row = db.execute("SELECT value FROM device_profiles WHERE scope=? AND model=?", (scope,model)).fetchone()
    colocated = {row[0] for row in db.execute("SELECT module FROM device_profile_colocation WHERE scope=? AND model=?", (scope,model))}
    return (json.loads(row[0]) if row else {}), colocated

def profile(root, scope, model, updates=None, *, co_locate=False):
    if scope not in ("image", "image_edit", "animation", "animation_edit", "video", "video_edit") or not isinstance(model, str) or not model or len(model)>1024:
        raise ValueError("Invalid model or scope")
    if type(co_locate) is not bool:
        raise ValueError("Invalid co_locate flag")
    with connection(root) as db:
        _tables(db)
        value, _ = _read(db, scope, model)
        if updates is not None:
            for module, selector in updates.items():
                if module not in MODULES or not isinstance(selector,str) or not re.fullmatch(r"[A-Za-z0-9_.:/@+ -]{0,128}",selector):
                    raise ValueError("Invalid device assignment")
                if selector: value[module] = selector
                else: value.pop(module,None)
                if co_locate and selector and selector != "automatic":
                    db.execute("INSERT OR IGNORE INTO device_profile_colocation VALUES (?,?,?)", (scope,model,module))
                else:
                    db.execute("DELETE FROM device_profile_colocation WHERE scope=? AND model=? AND module=?", (scope,model,module))
            db.execute("INSERT INTO device_profiles VALUES (?,?,?) ON CONFLICT(scope,model) DO UPDATE SET value=excluded.value",(scope,model,json.dumps(value)))
        return value

def family(tags):
    return next((t for t in tags if t not in ("stable-diffusion","video")), "unknown")

def effective_routes(root, scope, model, kind):
    compute, placement = {}, {}
    with connection(root) as db:
        _tables(db)
        for key in ("*", "type:"+kind, model):
            values, colocated = _read(db, scope, key)
            for module, selector in values.items():
                compute[module] = selector
                # The winning profile controls both the value and whether it
                # applies to weights. Never inherit a stale placement override.
                if selector != "automatic" and module in colocated:
                    placement[module] = selector
                else:
                    placement.pop(module, None)
    return compute, placement

def effective(root, scope, model, kind):
    return effective_routes(root, scope, model, kind)[0]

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
    # Derive both from authorized device profiles, not caller-supplied values.
    req["backend_assignment"] = req["params_backend_assignment"] = ""
    if not isinstance(model,str) or not model:
        return
    from easydiffusion.model_manager.list_models import list_models
    metadata = next((m for m in list_models(["stable-diffusion","video"]) if m.get("model")==model), {})
    kind = family(metadata.get("tags",[]))
    scope = category_for(scope, req, kind)
    compute, placement = effective_routes(root, scope, model, kind)
    req["backend_assignment"] = ",".join(f"{k}={v}" for k,v in compute.items() if v != "automatic")
    req["params_backend_assignment"] = ",".join(f"{k}={v}" for k,v in placement.items())
