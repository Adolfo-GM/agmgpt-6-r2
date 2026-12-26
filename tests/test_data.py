"""Tests of R2 data preparation and sampler recovery, with local fixtures."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from r2 import corpus
from r2.prepare import chats, demo, encode_chat, prose, transcript
from r2.runtime import tokenizer


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.enterContext(patch.object(corpus, "DATA", self.folder))
        self.enterContext(patch.object(corpus, "SFT", self.folder / "sft"))
        self.tok = tokenizer()

    def test_streams_and_resume(self):
        text, sources = demo(self.folder)
        sizes = prose(self.folder, text, self.tok)
        self.assertGreater(sizes["train"], 6144)
        info = chats(self.folder, sources, self.tok)
        self.assertEqual(sum(info["custom"].values()), 512)
        stream = corpus.Mix({"custom": 1}, area=1024)
        for _ in range(5):
            x, y, n, k = stream.sample()
            self.assertTrue(np.all(y[x == 1] == -1))
            self.assertTrue(np.all(y[x == 2] >= 64))
            self.assertTrue(np.all(y[x == 0] == -1))
            self.assertTrue(np.all(x[:, 0] == 1))
            self.assertEqual(int((y == 3).sum()), len(x))
            self.assertEqual(k, int((y >= 0).sum()))
            self.assertGreater(n, k)
        restored = corpus.Mix({"custom": 1}, area=1024, state=stream.state())
        for _ in range(4):
            np.testing.assert_array_equal(stream.sample()[0], restored.sample()[0])
        self.assertEqual(restored.state(), stream.state())
        self.assertTrue(list(corpus.validation()))
        self.assertTrue(list(corpus.validation(test=True)))

    def test_multiturn(self):
        obj = {
            "messages": [
                {"role": "user", "content": "Red <|ai|>."},
                {"role": "assistant", "content": "OK."},
                {"role": "user", "content": "What color?"},
                {"role": "assistant", "content": "Red."},
            ]
        }
        row = encode_chat(self.tok, transcript(obj))
        markers = [int(v) for v in row if int(v) & 8191 < 64]
        self.assertEqual(markers, [1, 2, 32771] * 2)
        obj["messages"].pop()
        with self.assertRaises(ValueError):
            transcript(obj)
        with self.assertRaises(ValueError):
            encode_chat(self.tok, [("go " * 1300, "yes")])

    def test_repeated_prompt_never_crosses_splits(self):
        path = self.folder / "input.jsonl"
        path.write_text(
            "".join(
                json.dumps({"user": q, "reply": "ok"}) + "\n"
                for q in [" First ", "FIRST", "Second", "second"]
            )
        )
        counts = chats(self.folder, {"custom": path}, self.tok)
        self.assertEqual(counts, {"custom": {"train": 2, "val": 2}})
        self.assertEqual(len(list(corpus.validation())), 1)
