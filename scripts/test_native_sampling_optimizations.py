#!/usr/bin/env python3
"""Smoke-test ToMe and NGMS on an isolated, already-running native backend.

Use a full SD 1.5 checkpoint. This configures that backend's active model but
does not persist generated images. Never point it at a shared/production worker.
"""
import argparse
import base64
import hashlib
import json
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def run(base, checkpoint, motion_module):
    def call(route, data=None):
        req = Request(
            base + "/v1" + route,
            data=json.dumps(data).encode() if data is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=180) as response:
            return json.load(response)

    capabilities = call("/internal/sampling-optimizations")
    assert capabilities == {"schema": 1, "tome_ratio": True, "negative_guidance_min_sigma": True}, capabilities
    print("PASS native advertises both sampling optimizations", flush=True)
    for field, value in (("tome_ratio", 0.6), ("negative_guidance_min_sigma", -1)):
        try:
            call("/sdapi/v1/txt2img", {field: value})
        except HTTPError as error:
            assert error.code == 400 and field.encode() in error.read(), (field, error.code)
        else:
            raise AssertionError(f"Invalid {field} was accepted")
    print("PASS native rejects invalid bounds", flush=True)

    call_options = Request(
        base + "/v1/sdapi/v1/options",
        data=json.dumps({"sd_model_checkpoint": checkpoint, "forge_additional_modules": []}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(call_options, timeout=180):
        pass
    defaults = {
        "prompt": "a red ball on a table", "negative_prompt": "blurry", "width": 128, "height": 128,
        "seed": 420, "steps": 4, "sampler_name": "euler", "scheduler": "discrete", "cfg_scale": 7, "batch_size": 1,
    }
    zero = {"tome_ratio": 0, "negative_guidance_min_sigma": 0}
    enabled = {"tome_ratio": 0.2, "negative_guidance_min_sigma": 5}

    def render_image(values):
        image = call("/sdapi/v1/txt2img", {**defaults, **values})["images"][0]
        decoded = base64.b64decode(image.split(",", 1)[-1], validate=True)
        assert len(decoded) > 150
        return hashlib.sha256(decoded).hexdigest()

    baseline = render_image({})
    assert render_image(zero) == baseline
    print(f"PASS omitted and explicitly disabled outputs are byte-identical ({baseline})", flush=True)
    print(f"PASS enabled SD 1.5 render returned an image ({render_image(enabled)})", flush=True)

    if motion_module:
        video = call("/sdapi/v1/txt2video", {
            **defaults, **enabled, "video_frames": 4, "fps": 8,
            "motion_module_path": motion_module, "cache": {"mode": "disabled"},
        })
        frames = video.get("images") or video.get("frames")
        assert len(frames or []) == 4 or (video.get("gif") and video.get("frame_count") == 4), list(video)
        print("PASS AnimateDiff returned four frames with the options enabled", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Isolated loopback sdkit base, e.g. http://127.0.0.1:8188")
    parser.add_argument("--checkpoint", required=True, help="Registered full SD 1.5 checkpoint")
    parser.add_argument("--motion-module", help="Optional path to compatible AnimateDiff-v2 motion weights")
    args = parser.parse_args()
    if urlsplit(args.url).hostname not in ("127.0.0.1", "::1", "localhost"):
        parser.error("Use an isolated loopback worker")
    run(args.url.rstrip("/"), args.checkpoint, args.motion_module)
