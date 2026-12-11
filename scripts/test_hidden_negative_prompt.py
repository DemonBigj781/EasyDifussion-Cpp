import pathlib
import sys
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "ui"))

from easydiffusion.prompt_utils import combine_negative_prompt_for_clip, combine_positive_prompt_for_clip


class TestHiddenNegativePrompt(unittest.TestCase):
    def test_hidden_positive_embeddings_are_appended_last(self):
        self.assertEqual(
            combine_positive_prompt_for_clip("portrait, studio light", "detail_slider, add_detail,"),
            "portrait, studio light, detail_slider, add_detail,",
        )

    def test_hidden_embeddings_are_appended_last(self):
        self.assertEqual(
            combine_negative_prompt_for_clip("blurry, low quality", "EasyNegative, badhandv4,"),
            "blurry, low quality, EasyNegative, badhandv4,",
        )

    def test_hidden_embeddings_work_without_visible_negative_text(self):
        self.assertEqual(
            combine_negative_prompt_for_clip("", "EasyNegative,"),
            "EasyNegative,",
        )

    def test_empty_hidden_prompt_does_not_change_visible_negative_text(self):
        self.assertEqual(
            combine_negative_prompt_for_clip("blurry, low quality", ""),
            "blurry, low quality",
        )

    def test_existing_visible_trailing_comma_is_not_duplicated(self):
        self.assertEqual(
            combine_negative_prompt_for_clip("blurry,", "EasyNegative,"),
            "blurry, EasyNegative,",
        )

    def test_visible_separators_are_conditioning_breaks_on_both_sides(self):
        self.assertEqual(combine_positive_prompt_for_clip("sky; grass", ""), "sky BREAK grass")
        self.assertEqual(combine_negative_prompt_for_clip("noise;fog", "detail"), "noise BREAK fog, detail")

    def test_escaped_or_protected_semicolon_is_not_a_break(self):
        self.assertEqual(
            combine_positive_prompt_for_clip(r"sky\;grass; <style:ref;name>; lake", ""),
            "sky;grass BREAK <style:ref;name> BREAK lake",
        )

    def test_backend_payload_combines_then_removes_the_private_field(self):
        task_files = (
            REPO_ROOT / "ui" / "easydiffusion" / "tasks" / "render_images.py",
            REPO_ROOT / "ui" / "plugins" / "server" / "tasks" / "render_images.py",
        )
        for task_file in task_files:
            with self.subTest(task_file=task_file):
                source = task_file.read_text(encoding="utf-8")
                positive_at = source.index('backend_req["prompt"] = combine_positive_prompt_for_clip(')
                negative_at = source.index('backend_req["negative_prompt"] = combine_negative_prompt_for_clip(')
                remove_positive_at = source.index('backend_req.pop("hidden_positive_prompt", None)')
                remove_negative_at = source.index('backend_req.pop("hidden_negative_prompt", None)')
                generate_at = source.index("images = backend.generate_images", remove_negative_at)
                self.assertLess(positive_at, remove_positive_at)
                self.assertLess(negative_at, remove_negative_at)
                self.assertLess(remove_positive_at, generate_at)
                self.assertLess(remove_negative_at, generate_at)



if __name__ == "__main__":
    unittest.main()
