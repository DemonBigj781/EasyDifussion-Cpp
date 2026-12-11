"""SD1.5 split GGUF template selection and completion (no real model files)."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

p = Path(__file__).resolve().parents[1] / "ui/easydiffusion/model_manager/split_template.py"
spec = importlib.util.spec_from_file_location("split_template", p)
templates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(templates)


class SplitTemplateTest(unittest.TestCase):
    def test_only_split_sd15_layout_matches(self):
        header = {
            "conv_in.weight": {"shape": (3, 3, 4, 320)},
            "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight": {"shape": (768, 320)},
        }
        self.assertTrue(templates.matches_sd15_unet(header))
        self.assertTrue(templates.matches_sd15_unet({**header, "conv_in.weight": {"shape": (256, 45)}}))
        self.assertFalse(templates.matches_sd15_unet({**header, "first_stage_model.decoder.conv_in.weight": {}}))
        self.assertFalse(templates.matches_sd15_unet({**header, "text_model.token_embedding.weight": {}}))
        self.assertFalse(templates.matches_sd15_unet({"conv_in.weight": {"shape": (3, 3, 4, 320)}}))

    def test_missing_companions_default_independently(self):
        with patch.object(templates, "component_matches", return_value=True):
            resolve = lambda name, kind: f"/models/{kind}/{name}.safetensors"
            result = templates.sd15_components("Unspecified", ["custom_clip"], resolve)
        self.assertEqual(result["vae"], templates.DEFAULT_VAE)
        self.assertEqual(result["text-encoder"], ["custom_clip"])

    def test_missing_and_incompatible_components_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "default VAE"):
            templates.sd15_components(None, None, lambda *_: None)
        with patch.object(templates, "component_matches", return_value=False):
            with self.assertRaisesRegex(ValueError, "compatible SD 1.5"):
                templates.sd15_components("wrong", None, lambda *_: "/models/other.safetensors")
        with self.assertRaisesRegex(ValueError, "installed"):
            templates.sd15_components("../not-a-catalog-item", None, lambda *_: None)


if __name__ == "__main__":
    unittest.main()
