"""R2 assistant-only training records and length-bucketed batching."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data/r2/prepared"
SFT = DATA / "sft"
CUTOFFS = (
    16,
    24,
    32,
    48,
    64,
    80,
    96,
    128,
    160,
    192,
    224,
    256,
    320,
    384,
    448,
    512,
    640,
    768,
    896,
    1024,
)
MASK = 32768


def record_path(name, split):
    if not name.isidentifier() or split not in ("train", "val"):
        raise ValueError("Invalid corpus name or split")
    base = SFT / f"{name}.{split}.bin"
    return base if base.is_file() else DATA / base.name


def all_sets(split):
    return sorted({p.name.split(".")[0] for d in (DATA, SFT) for p in d.glob(f"*.{split}.bin")})


class Records:
    def __init__(self, name, split):
        p = record_path(name, split)
        self.name = name
        self.data = np.memmap(p, dtype="<u2", mode="r")
        self.lengths = np.fromfile(p.with_suffix(".len"), dtype="<u2").astype(np.int32)
        self.edges = np.empty(len(self.lengths) + 1, dtype=np.int64)
        self.edges[0] = 0
        np.cumsum(self.lengths, dtype=np.int64, out=self.edges[1:])
        if self.edges[-1] != len(self.data) or np.min(self.lengths) < 5:
            raise ValueError(f"Invalid record lengths for {name}/{split}")

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, i):
        return self.data[self.edges[i] : self.edges[i + 1]]

    def batch(self, idx, width):
        # Right padding creates no attention to future or unrelated conversations.
        lengths = self.lengths[idx]
        if max(lengths) - 1 > width:
            raise ValueError("Record is too long")
        full = np.arange(width + 1)[None, :]
        pos = self.edges[idx, None] + np.minimum(full, lengths[:, None] - 1)
        raw = self.data[pos].astype(np.int32)
        raw[full >= lengths[:, None]] = 0
        x = raw[:, :-1] & 8191
        y = raw[:, 1:]
        y = np.where(y >= MASK, y & 8191, -1).astype(np.int64)
        return x, y, int(lengths.sum() - len(idx)), int((y >= 0).sum())


class Bucket:
    def __init__(self, bank, width, indices, area, count=0, seed=0):
        self.bank = bank
        self.width = width
        self.size = min(len(indices), max(1, area // width))
        self.indices = indices
        self.count = count
        self.key = bank.name + "." + str(width)
        self.seed = seed + int.from_bytes(
            hashlib.blake2s(self.key.encode(), digest_size=4).digest(), "little"
        )
        self.epoch = None

    def next(self, n):
        pieces = []
        while n:
            epoch, index = divmod(self.count, len(self.indices))
            if self.epoch != epoch:
                self.order = np.random.default_rng(self.seed + epoch).permutation(self.indices)
                self.epoch = epoch
            selected = self.order[index : index + n]
            self.count += len(selected)
            n -= len(selected)
            pieces.append(selected)
        return self.bank.batch(np.concatenate(pieces), self.width)


class Mix:
    def __init__(self, weights, area=6144, state=None, seed=602):
        self.buckets = {w: [] for w in CUTOFFS}
        self.area = area
        counts = {} if not state else state["counts"]
        # Short runs of different stages should cover different examples even
        # when they sample the same length bucket. Save both random streams.
        self.seed = state.get("seed", 0) if state else seed
        self.rng = np.random.default_rng(self.seed)
        self.summary = {}
        self.sources = Counter()
        self.targets = Counter()
        if state:
            self.rng.bit_generator.state = state["rng"]
            self.sources.update(state["sources"])
            self.targets.update(state["targets"])
        for name, weight in weights.items():
            if weight <= 0:
                continue
            bank = Records(name, "train")
            tags = np.searchsorted(CUTOFFS, bank.lengths - 1)
            vs = tags < len(CUTOFFS)
            available = bank.lengths[vs].sum()
            if not available:
                raise ValueError(f"No complete training records for {name}.")
            self.summary[name] = dict(records=int(vs.sum()), tokens=int(available))
            for i, width in enumerate(CUTOFFS):
                ids = np.flatnonzero(tags == i)
                if not len(ids):
                    continue
                b = Bucket(
                    bank, width, ids, area, counts.get(name + "." + str(width), 0), self.seed
                )
                self.buckets[width].append((b, weight * len(ids) / available))
        self.widths = [w for w, groups in self.buckets.items() if groups]
        # Form mixed-source microbatches within a single length bucket. In
        # expectation, source weights determine the shares of real tokens.
        if not self.widths:
            raise ValueError(
                "No usable chat sources. Prepare JSONL records with python -m r2.prepare."
            )
        self.cum = np.cumsum(
            [sum(p for b, p in self.buckets[w]) / max(1, area // w) for w in self.widths]
        )
        self.cum /= self.cum[-1]

    def sample(self):
        slot = int(self.cum.searchsorted(self.rng.random()))
        width = self.widths[slot]
        buckets, w = zip(*self.buckets[width])
        counts = self.rng.multinomial(max(1, self.area // width), np.array(w) / sum(w))
        xs = []
        ys = []
        total = targets = 0
        for bucket, n in zip(buckets, counts):
            if not n:
                continue
            x, y, nt, ns = bucket.next(int(n))
            self.sources[bucket.bank.name] += nt
            self.targets[bucket.bank.name] += ns
            xs.append(x)
            ys.append(y)
            total += nt
            targets += ns
        return np.concatenate(xs), np.concatenate(ys), total, targets

    def state(self):
        return dict(
            seed=self.seed,
            counts={b.key: b.count for groups in self.buckets.values() for b, _ in groups},
            rng=self.rng.bit_generator.state,
            sources=dict(self.sources),
            targets=dict(self.targets),
        )


def validation(samples=48, area=3072, *, test=False):
    ids = json.loads((SFT / "heldout.json").read_bytes())
    for name, selected in sorted(ids.items()):
        if not selected:
            continue
        bank = Records(name, "val")
        ndev = max(1, min(48, len(selected) // 2))
        indices = selected[ndev:] if test else selected[:ndev]
        if not indices:
            continue
        idx = np.array(indices[:samples], dtype=np.int64)
        idx = idx[np.argsort(bank.lengths[idx])]
        begin = 0
        while begin < len(idx):
            stop = begin + 1
            while stop < len(idx) and bank.lengths[idx[stop]] * (stop + 1 - begin) <= area:
                stop += 1
            maxlen = int(bank.lengths[idx[stop - 1]]) - 1
            width = ((maxlen + 7) // 8) * 8
            yield (name, *bank.batch(idx[begin:stop], width))
            begin = stop
