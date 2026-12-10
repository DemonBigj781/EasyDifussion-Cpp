import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAKE_CLI = """#!/usr/bin/env python3
import json, os, sys
from PIL import Image
args = sys.argv[1:]
def arg(name):
    return args[args.index(name)+1]
print(json.dumps(args), flush=True)
if os.getenv('MOCK_FAIL'):
    raise SystemExit(7)
im = Image.new('RGB', (int(arg('--width')), int(arg('--height'))))
if not os.getenv('MOCK_UNIFORM'):
    im.putpixel((0,0), (255,0,0))
im.save(arg('--output'))
"""


class ImageRunner(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        cli = self.root / "mock sd-cli"
        cli.write_text(FAKE_CLI)
        cli.chmod(0o755)
        model = self.root / "model weights"
        model.touch()
        self.env = dict(os.environ, SD_CLI=str(cli), SD15_MODEL=str(model),
                        SDXL_MODEL=str(model), ANIMA_MODEL=str(model),
                        ANIMA_ENCODER=str(model), ANIMA_VAE=str(model),
                        IMAGE_RESULTS_DIR=str(self.root / "results"),
                        IMAGE_WIDTH="16", IMAGE_HEIGHT="16")

    def run_case(self, case, **env):
        return subprocess.run([str(ROOT / case / "run.sh")],
                              env=dict(self.env, **env), text=True,
                              capture_output=True, check=False)

    def test_model_routes(self):
        for case, options in (("sd15", ("--model",)), ("sdxl", ("--model",)),
                              ("anima", ("--diffusion-model", "--llm", "--vae"))):
            with self.subTest(case=case):
                p = self.run_case(case)
                self.assertEqual(p.returncode, 0, p.stderr)
                report, = (self.root / "results").glob(f"*-{case}.*/integrity.json")
                args = json.loads(report.with_name("inference.log").read_text())
                self.assertTrue(all(option in args for option in options))
                self.assertEqual(json.loads(report.read_text())["visual"], "UNREVIEWED")

    def test_native_failure_retains_log(self):
        p = self.run_case("sd15", MOCK_FAIL="1")
        self.assertEqual(p.returncode, 7)
        log, = (self.root / "results").glob("*/inference.log")
        self.assertFalse(log.with_name("integrity.json").exists())

    def test_uniform_image_fails(self):
        p = self.run_case("sd15", MOCK_UNIFORM="1")
        self.assertNotEqual(p.returncode, 0)
        report, = (self.root / "results").glob("*/integrity.json")
        self.assertEqual(json.loads(report.read_text())["integrity"], "FAIL")


if __name__ == "__main__":
    unittest.main()
