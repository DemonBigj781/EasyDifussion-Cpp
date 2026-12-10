from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from check_gif import check


class ClipIntegrityTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.gif = self.out / "case.gif"

    @staticmethod
    def moving():
        frames = []
        for x in (2, 10, 18, 26):
            frame = Image.new("RGB", (40, 32), "navy")
            ImageDraw.Draw(frame).rectangle((x, 8, x + 8, 16), fill="yellow")
            frames.append(frame)
        return frames

    def write(self, frames, delay=100):
        frames[0].save(self.gif, save_all=True, append_images=frames[1:],
                       duration=delay, loop=0, optimize=False)

    def inspect(self, width=40, height=32, frames=4, fps=10):
        return check(self.gif, self.out, width, height, frames, fps)

    def test_valid_moving_clip_never_gets_automatic_visual_pass(self):
        self.write(self.moving())
        report = self.inspect()
        self.assertEqual(report["automated_status"], "PASS")
        self.assertEqual(report["visual_status"], "UNREVIEWED")
        self.assertEqual(report["decoded_frames"], 4)
        self.assertEqual(report["distinct_transitions"], 3)
        with Image.open(self.out / report["contact_sheet"]) as sheet:
            sheet.load()
            self.assertEqual(sheet.size, (704, 192))

    def test_frozen_and_gif_coalescing_are_flagged(self):
        self.moving()[0].save(self.gif, duration=400, loop=0)
        report = self.inspect()
        self.assertEqual(report["playback_ms"], 400)
        self.assertEqual(report["decoded_frames"], 1)
        self.assertTrue(any("count mismatch" in issue for issue in report["issues"]))
        self.assertTrue(any("frozen" in issue for issue in report["issues"]))

    def test_blank_frame_is_flagged_even_when_others_move(self):
        frames = self.moving()
        frames[2] = Image.new("RGB", (40, 32), "black")
        self.write(frames)
        report = self.inspect()
        self.assertEqual(report["automated_status"], "FAIL")
        self.assertEqual(report["near_uniform_frames"], [3])

    def test_wrong_canvas_and_duration_fail(self):
        self.write(self.moving(), delay=200)
        self.assertEqual(self.inspect(width=41)["automated_status"], "FAIL")
        self.assertTrue(any("duration mismatch" in issue for issue in self.inspect()["issues"]))

    def test_invalid_or_truncated_frames_fail(self):
        self.gif.write_bytes(b"not a GIF")
        self.assertEqual(self.inspect()["automated_status"], "FAIL")
        self.write(self.moving())
        data = self.gif.read_bytes()
        self.gif.write_bytes(data[:-20])
        self.assertEqual(self.inspect()["automated_status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
