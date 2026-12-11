#!/usr/bin/env python3
"""Exercise the recovered Python filter bridge without launching models."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def get_functions():
    path = ROOT / "ui/easydiffusion/backends/webui_common.py"
    tree = ast.parse(path.read_text())
    targets = {"filter_images", "controlnet_filter", "convert_ED_controlnet_filter_name"}
    methods = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in targets]
    tree = ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[]))
    env = {"Context": object, "base64_buffer_to_base64_img": lambda data: "decoded " + data}
    exec(compile(tree, str(path), "exec"), env)
    return env


class Response:
    def __init__(self, data, status=200):
        self.data = data
        self.status_code = status

    def json(self):
        return self.data


class ImageBridgeTest(unittest.TestCase):
    def setUp(self):
        self.bridge = get_functions()
        self.calls = []

    def execute(self, options, response):
        def post(path, json):
            self.calls.append((path, json))
            return response
        self.bridge["webui_post"] = post
        return self.bridge["filter_images"](None, ["input"], ["controlnet_canny"],
                                           {"controlnet_canny": options}, input_type="base64")

    def test_forwards_strict_settings_and_demands_new_renderer(self):
        args = {"ed_controlnet_strict": True, "low": 0.1, "high": 0.3, "invert": True}
        response = Response({"ed_preprocessor":"canny", "images":["encoded"]})
        self.assertEqual(self.execute(args, response), ["decoded encoded"])
        path, payload = self.calls[0]
        self.assertEqual(path, "/controlnet/detect")
        self.assertEqual((payload["ed_canny_low"], payload["ed_canny_high"], payload["ed_canny_invert"]),
                         (0.1, 0.3, True))
        with self.assertRaisesRegex(RuntimeError, "update the native renderer"):
            self.execute(args, Response({"images":["encoded"]}))

    def test_legacy_request_retains_defaults_and_old_response_shape(self):
        self.assertEqual(self.execute({}, Response({"images":["encoded"]})), ["decoded encoded"])
        self.assertNotIn("ed_controlnet_strict", self.calls[0][1])


if __name__ == "__main__":
    unittest.main()
