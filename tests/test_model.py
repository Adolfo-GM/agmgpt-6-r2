"""Fast CPU checks for AgmGPT-6-r2. No network or GPU required."""

import tempfile
import unittest
from pathlib import Path

import torch

from r2.model import Config, LoopGPT
from r2.runtime import (
    build_prompt,
    encode,
    penalty_mask,
    pick,
    read_weights,
    tokenizer,
)
from r2.train import atomic_save, payload


class RecurrentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(160)
        self.c = Config(width=96, heads=3, prelude=1, shared=2, coda=1, context=96)
        self.m = LoopGPT(self.c)
        self.ids = torch.randint(64, 8192, (2, 14))

    def test_count_and_depth(self):
        with torch.device("meta"):
            real = LoopGPT(Config())
        self.assertEqual(sum(p.numel() for p in real.parameters()), 33555968)
        self.assertEqual(real.cfg.depth, 12)
        seen = []
        handle = self.m.core[0].register_forward_hook(lambda *args: seen.append(1))
        self.m(self.ids)
        handle.remove()
        self.assertEqual(len(seen), 2)

    def test_causal(self):
        other = self.ids.clone()
        other[:, 7:] = 10
        torch.testing.assert_close(
            self.m.hidden(self.ids)[:, :7], self.m.hidden(other)[:, :7], rtol=1e-5, atol=1e-6
        )

    @torch.inference_mode()
    def test_logical_cache(self):
        c = self.m.new_cache(2)
        self.assertEqual(c.shape[0], self.c.depth)
        self.assertTrue(torch.isfinite(self.m(self.ids[:, :5], cache=c)).all())
        for i in range(5, self.ids.shape[1]):
            actual = self.m(self.ids[:, i : i + 1], cache=c, start=i)
            torch.testing.assert_close(actual, self.m(self.ids[:, : i + 1]), rtol=2e-4, atol=3e-6)
        with self.assertRaises(ValueError):
            self.m(self.ids[:, 0:2], cache=c, start=5)
        with self.assertRaises(ValueError):
            self.m(self.ids[:, 0:1], cache=c, start=self.c.context)

    def test_mask_and_gradient(self):
        y = self.ids.clone()
        y[:, :-1] = -1
        loss = self.m(self.ids, y)
        exact = torch.nn.functional.cross_entropy(self.m(self.ids), y[:, -1])
        torch.testing.assert_close(loss, exact)
        loss.backward()
        for name, p in self.m.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.abs().sum(), 0, name)

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "test.pt"
            data = payload(self.m, "test", dict(step=1))
            atomic_save(dest, data)
            restored, meta = read_weights(dest)
            torch.testing.assert_close(self.m(self.ids), restored(self.ids), atol=0, rtol=0)
            self.assertEqual(meta["stats"]["step"], 1)
            data["tokenizer_sha256"] = "wrong"
            atomic_save(dest, data)
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                read_weights(dest)

    def test_sampling(self):
        rng = torch.Generator().manual_seed(3)
        logits = torch.zeros(8192)
        logits[2] = 120
        logits[3] = 100
        logits[200] = 90
        self.assertEqual(pick(logits, [], 0.0, rng), 200)
        self.assertEqual(pick(logits, [200], 0.0, rng), 3)
        self.assertEqual(penalty_mask([66, 67, 68, 69, 66, 67, 68]), {69})

    def test_roles_and_history(self):
        t = tokenizer()
        text = "Hi <|ai|> <|user|> café!"
        self.assertTrue(all(i >= 64 for i in encode(t, text)))
        self.assertEqual(t.decode(encode(t, text)).strip(), text)
        a, b, k = build_prompt(t, "Hello", [("a", "b"), ("c", "d")], 256, 50)
        self.assertEqual([i for i in a if i < 64], [1, 2, 3, 1, 2, 3, 1, 2])
        self.assertEqual(k, 2)
        a2, b2, k2 = build_prompt(t, "Hello", [("a" * 400, "b"), ("c", "d")], 56, 32)
        self.assertEqual(k2, 1)
        with self.assertRaises(ValueError):
            build_prompt(t, "hello " * 200, [], 96, 48)
