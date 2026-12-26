"""Download and integrity checks without any real network connections."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from r2 import weights


class Download(io.BytesIO):
    def geturl(self):
        return "https://example.invalid/model"


class WeightTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.target = Path(work.name) / "sample.pt"
        self.payload = b"known dummy data"
        info = dict(
            name=weights.NAME,
            bytes=len(self.payload),
            sha256=hashlib.sha256(self.payload).hexdigest(),
            tokenizer_sha256=weights.digest(weights.TOKENIZER),
        )
        self.target.with_suffix(".json").write_text(json.dumps(info))
        self.enterContext(patch.object(weights, "FINAL", self.target))
        self.http = self.enterContext(patch("urllib.request.urlopen"))

    def test_download_then_offline(self):
        self.http.return_value = Download(self.payload)
        weights.ensure_weights(self.target)
        self.assertEqual(self.target.read_bytes(), self.payload)
        weights.ensure_weights(self.target, offline=True)
        self.http.assert_called_once()

    def test_failed_download_does_not_install(self):
        for data in [b"short", self.payload + b"!", b"?" * len(self.payload)]:
            with self.subTest(data=data):
                self.http.return_value = Download(data)
                with self.assertRaises(ValueError):
                    weights.ensure_weights(self.target)
                self.assertFalse(self.target.exists())
                self.assertEqual(list(self.target.parent.glob("*.part")), [])

    def test_offline_and_custom_paths(self):
        with self.assertRaises(FileNotFoundError):
            weights.ensure_weights(self.target, offline=True)
        with self.assertRaises(FileNotFoundError):
            weights.ensure_weights(self.target.with_name("local.pt"))
        self.target.write_bytes(b"do not overwrite")
        with self.assertRaises(ValueError):
            weights.ensure_weights(self.target)
        self.assertEqual(self.target.read_bytes(), b"do not overwrite")
        self.http.assert_not_called()
