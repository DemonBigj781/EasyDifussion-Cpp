"""Simple device choices apply to both execution and model parameters."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))
from easydiffusion.device_profiles import apply, effective_routes, profile


class SimpleDeviceRouting(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = self.temp.name

    def test_profile_overrides_and_removal(self):
        profile(self.root, "image", "*", {"diffusion": "cuda", "te": "cpu"}, co_locate=True)
        profile(self.root, "image", "type:sd15", {"te": "cuda"})
        profile(self.root, "image", "test", {"diffusion": "automatic"}, co_locate=True)
        self.assertEqual(effective_routes(self.root, "image", "test", "sd15"),
                         ({"diffusion": "automatic", "te": "cuda"}, {}))
        profile(self.root, "image", "test", {"diffusion": "", "te": "cpu"}, co_locate=True)
        self.assertEqual(effective_routes(self.root, "image", "test", "sd15"),
                         ({"diffusion": "cuda", "te": "cpu"}, {"diffusion": "cuda", "te": "cpu"}))
        self.assertEqual(profile(self.root, "image", "test"), {"te": "cpu"})

    def test_request_only_receives_authorized_settings(self):
        module = ModuleType("easydiffusion.model_manager.list_models")
        module.list_models = lambda cats: [{"model": "test", "tags": ["stable-diffusion", "sd15"]}]
        profile(self.root, "image", "*", {"te": "cpu"}, co_locate=True)
        profile(self.root, "image", "type:sd15", {"vae_decode": "cuda"})
        profile(self.root, "image_edit", "*", {"te": "cuda"}, co_locate=True)
        profile(self.root, "animation", "*", {"diffusion": "cuda"}, co_locate=True)
        with patch.dict(sys.modules, {module.__name__: module}):
            for scope, extra, expected in [
                ("image", {}, ("te=cpu,vae_decode=cuda", "te=cpu")),
                ("image", {"init_image": "image"}, ("te=cuda", "te=cuda")),
                ("video", {"motion_module_model": "motion"}, ("diffusion=cuda", "diffusion=cuda")),
            ]:
                req = {"use_stable_diffusion_model": "test", "backend_assignment": "injected",
                       "params_backend_assignment": "injected", **extra}
                apply(self.root, scope, req)
                self.assertEqual((req["backend_assignment"], req["params_backend_assignment"]), expected)
        req = {"params_backend_assignment": "injected"}
        apply(self.root, "image", req)
        self.assertEqual(req["params_backend_assignment"], "")

    def test_image_and_video_forward_both_assignments(self):
        common = ModuleType("common")
        common.kill = lambda *_a, **_kw: None
        with patch.dict(sys.modules, {"common": common}):
            from easydiffusion.backends import webui_common
        from easydiffusion.types import GenerateImageRequest, VideoGenerationRequest
        routes = dict(backend_assignment="te=cpu,vae_decode=cuda", params_backend_assignment="te=cpu")
        response = SimpleNamespace(status_code=200, json=lambda: {"images": []})
        with patch.multiple(webui_common, USE_SDKIT3_API=True, webui_opts={}), \
                patch.object(webui_common, "webui_post", return_value=response) as post, \
                patch.object(webui_common, "print_request"):
            for request_type, generate in [(GenerateImageRequest, webui_common.generate_images),
                                            (VideoGenerationRequest, webui_common.generate_video)]:
                request = request_type.construct(**routes)
                args = request.dict(include=set(routes))
                generate(SimpleNamespace(model_paths={}), **args)
                cmd = post.call_args.kwargs["json"]
                self.assertEqual(cmd["backend"], routes["backend_assignment"])
                self.assertEqual(cmd["params_backend"], routes["params_backend_assignment"])

    def test_invalid_updates_roll_back_compute_and_placement(self):
        with self.assertRaises(ValueError):
            profile(self.root, "image", "*", {"te": "cpu", "controlnet_union": "gpu"}, co_locate=True)
        self.assertEqual(effective_routes(self.root, "image", "test", "sd15"), ({}, {}))
        with self.assertRaises(ValueError):
            profile(self.root, "image", "*", {"te": "cpu"}, co_locate="false")


if __name__ == "__main__":
    unittest.main()
