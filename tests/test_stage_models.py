import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import stage_models


class CheckpointImportTest(unittest.TestCase):
    def test_import_accepts_only_the_pinned_bytes(self):
        data = b"the expected development checkpoint"
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "browser-download.nemo"
            output = root / "models" / "mbaza"
            spec = root / "spec.json"
            spec.write_text(json.dumps({"asr": {
                "repository": "fixture", "revision": "test",
                "artifact": "expected.nemo", "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }}))
            source.write_bytes(data)
            with patch.object(stage_models, "SPEC", spec), patch("builtins.print"):
                stage_models.import_checkpoint("asr", source, output)
                self.assertEqual(source.read_bytes(), data)
                self.assertEqual((output / "expected.nemo").read_bytes(), data)
                source.write_bytes(b"x" * len(data))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    stage_models.import_checkpoint("asr", source, output)
                self.assertEqual((output / "expected.nemo").read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
