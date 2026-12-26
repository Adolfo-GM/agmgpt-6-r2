"""AgmGPT-6-r2. A prelude, shared recurrent transformer, and readout.

Each core pass has its own attention history. The second pass receives a
learned, channel-wise residual injection from the prelude. Full gradients
pass through every application of the shared block.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    width: int = 512
    heads: int = 8
    prelude: int = 2
    shared: int = 4
    coda: int = 2
    passes: int = 2
    vocab: int = 8192
    context: int = 1024

    def __post_init__(self):
        if (
            min(self.width, self.heads, self.shared, self.passes, self.vocab, self.context) <= 0
            or min(self.prelude, self.coda) < 0
        ):
            raise ValueError("Invalid dimensions")
        if self.width % (2 * self.heads):
            raise ValueError("RoPE requires even head size")

    @property
    def depth(self):
        return self.prelude + self.shared * self.passes + self.coda


def norm(x):
    # Fused, affine-free pre-normalization. CUDA layer_norm accumulates in FP32.
    with torch.autocast(x.device.type, enabled=False):
        return F.layer_norm(x, (x.shape[-1],), eps=1e-5)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = c.width
        self.heads = c.heads
        self.qkv = nn.Linear(w, 3 * w, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.up = nn.Linear(w, 4 * w, bias=False)
        self.down = nn.Linear(4 * w, w, bias=False)
        for proj in (self.qkv, self.up):
            nn.init.normal_(proj.weight, std=0.60 / w**0.5)
        for proj in (self.out, self.down):
            nn.init.normal_(proj.weight, std=0.50 / (w * 2 * c.depth) ** 0.5)

    def forward(self, x, rotary, cache=None, slot=0, start=0):
        b, t, w = x.shape
        qkv = self.qkv(norm(x)).view(b, t, 3, self.heads, w // self.heads)
        # Normalize queries and keys per head before rotation.
        qk = norm(qkv[:, :, :2])
        a, d = qk.chunk(2, dim=-1)
        co, si = rotary
        q, k = torch.cat((a * co - d * si, d * co + a * si), dim=-1).unbind(2)
        v = qkv[:, :, 2]
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if cache is not None:
            if start and t != 1:
                raise ValueError("After prefilling, append one token at a time")
            entry = cache[slot]
            entry[0, :, :, start : start + t].copy_(k)
            entry[1, :, :, start : start + t].copy_(v)
            k, v = entry[:, :, :, : start + t].unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=(start == 0 and t > 1))
        x = x + self.out(z.transpose(1, 2).reshape(b, t, w))
        return x + self.down(F.relu(self.up(norm(x))).square())


class LoopGPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.words = nn.Embedding(c.vocab, c.width)
        self.prelude = nn.ModuleList(Layer(c) for _ in range(c.prelude))
        self.core = nn.ModuleList(Layer(c) for _ in range(c.shared))
        self.coda = nn.ModuleList(Layer(c) for _ in range(c.coda))
        self.inject = nn.Parameter(torch.full((c.passes - 1, c.width), 0.20))
        self.pass_bias = nn.Parameter(torch.zeros(c.passes, c.width))
        self.head = nn.Linear(c.width, c.vocab, bias=False)
        nn.init.normal_(self.words.weight, std=0.05)
        nn.init.normal_(self.head.weight, std=0.012)
        dim = c.width // c.heads
        theta = torch.outer(
            torch.arange(c.context, dtype=torch.float32),
            10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim),
        )
        self.register_buffer("co", theta.cos()[None, :, None, None, :], persistent=False)
        self.register_buffer("si", theta.sin()[None, :, None, None, :], persistent=False)

    def new_cache(self, batch=1):
        c = self.cfg
        return self.words.weight.new_empty(
            c.depth, 2, batch, c.heads, c.context, c.width // c.heads
        )

    def hidden(self, tokens, cache=None, start=0):
        t = tokens.shape[1]
        if t < 1 or start < 0 or start + t > self.cfg.context or (start and cache is None):
            raise ValueError("Invalid context or cache offset")
        x = self.words(tokens)
        if torch.is_autocast_enabled("cuda") and x.is_cuda:
            x = x.to(torch.get_autocast_dtype("cuda"))
        rot = (self.co[:, start : start + t].to(x.dtype), self.si[:, start : start + t].to(x.dtype))
        slot = 0
        for block in self.prelude:
            x = block(x, rot, cache, slot, start)
            slot += 1
        pre = x
        for i in range(self.cfg.passes):
            if i:
                x = torch.addcmul(x, pre, self.inject[i - 1].to(x.dtype))
            x = x + self.pass_bias[i].to(x.dtype)
            for block in self.core:
                x = block(x, rot, cache, slot, start)
                slot += 1
        for block in self.coda:
            x = block(x, rot, cache, slot, start)
            slot += 1
        return norm(x)

    def forward(self, tokens, labels=None, cache=None, start=0):
        h = self.hidden(tokens, cache, start)
        if labels is None:
            return self.head(h[:, -1, :]).float()
        logits = self.head(h).flatten(0, 1)
        return F.cross_entropy(logits, labels.reshape(-1), ignore_index=-1)

    def optimizer(self, lr, decay=0.1):
        special = [self.pass_bias, self.inject]
        matrix = [
            p
            for p in self.parameters()
            if p is not self.pass_bias
            and p is not self.inject
            and p is not self.words.weight
            and p is not self.head.weight
        ]
        return torch.optim.AdamW(
            [
                dict(params=matrix, weight_decay=decay, mult=1.0),
                dict(params=[self.words.weight], weight_decay=0.005, mult=2.0),
                dict(params=[self.head.weight], weight_decay=0.01, mult=1.25),
                dict(params=special, weight_decay=0.0, mult=1.0),
            ],
            lr=lr,
            betas=(0.9, 0.95),
            fused=self.words.weight.is_cuda,
        )
