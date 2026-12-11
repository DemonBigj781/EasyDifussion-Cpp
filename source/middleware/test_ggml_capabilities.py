import json
import tempfile
import unittest
from pathlib import Path
from ggml_capabilities import MANIFEST, audit


class CapabilityAuditTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "include").mkdir()

    def write_header(self, source):
        (self.root / "include" / "ggml.h").write_text(
            "enum ggml_type { GGML_TYPE_F32, GGML_TYPE_F8_E5M2 };\n" + source
        )

    def test_manifest_has_distinct_features_and_requirements(self):
        data = json.loads(MANIFEST.read_text())
        self.assertEqual(data["schema"], 1)
        features = data["features"]
        self.assertEqual(len({f["id"] for f in features}), len(features))
        symbols = [symbol for f in features for symbol in f["functions"] + f["types"]]
        self.assertEqual(len(symbols), 28)
        self.assertEqual(len(set(symbols)), len(symbols))

    def test_readiness_states(self):
        self.write_header(
            "// GGML_API void ggml_mul_mat_id_ext();\n"
            "GGML_API struct ggml_tensor * ggml_mul_mat_ext(int arg);\n"
            "/* GGML_API void ggml_flash_attn_ext_set_bias(); */\n"
        )
        found = {row["id"]: row for row in audit(self.root)}
        self.assertEqual(found["extended_matmul"]["missing"], ["ggml_mul_mat_id_ext"])
        self.assertEqual(found["attention_bias_and_sinks"]["state"], "missing_declarations")
        self.assertEqual(len(found["attention_bias_and_sinks"]["missing"]), 2)
        self.assertEqual(found["fp8_e5m2"]["state"], "declared_unverified")
        self.assertEqual(found["diffusion_int8_tensorwise_convrot"]["state"], "manual_verification")

    def test_invalid_tree_fails_closed(self):
        with self.assertRaises(ValueError):
            list(audit(self.root))


if __name__ == "__main__":
    unittest.main()
