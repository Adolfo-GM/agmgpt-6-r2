"""Pretrain the recurrent R2 transformer with resumable optimizer and data state.

Run python -m r2.prepare first. Then use python -m r2.train --seconds 18000.
Add --resume to continue. A STOP-R2 file requests a clean checkpoint.
"""

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import math
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r2.checkpoint import atomic_save, replace_with_retry, tokenizer_hash
from r2.corpus import DATA
from r2.model import Config, LoopGPT
from r2.weights import TOKENIZER

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "out-r2"
RUN = BASE / "runs-r2"
PLAIN = DATA / "plain"
TOK = tokenizer_hash(TOKENIZER)
TITLE = "AgmGPT-6-r2"
VERSION = "agm-loop-r2-v1"
SEED = 62002
CHUNK = 6144


def resolve_device(choice):
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    if choice == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise SystemExit("CUDA training requires BF16 support. Use --device cpu for a small test.")
    return choice


def iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    replace_with_retry(tmp, path)


def log(name, **stats):
    stats = {"at": iso(), **stats}
    row = json.dumps(stats, allow_nan=False)
    print(row, flush=True)
    with (RUN / f"{name}.jsonl").open("a", encoding="utf-8") as f:
        f.write(row + "\n")
    write(RUN / f"{name}.json", stats)


def power(active):
    # Temporary execution request only. Released when the training process ends.
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if active else 0x80000000)


def training_allowed():
    if os.name != "nt":
        return True
    info = (ctypes.c_ubyte * 12)()
    return (
        not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(info))
        or info[0] != 0
        or info[2] > 40
    )


def payload(model, stage, stats):
    return dict(
        format=VERSION,
        name=TITLE,
        assistant="AGM",
        config=asdict(model.cfg),
        tokenizer_sha256=TOK,
        stage=stage,
        stats=stats,
        model=model.state_dict(),
    )


def load(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["format"] != VERSION or saved["tokenizer_sha256"] != TOK:
        raise ValueError("Model format/tokenizer mismatch")
    model = LoopGPT(Config(**saved["config"]))
    model.load_state_dict(saved["model"])
    model.to(device)
    return model, saved


def path_for(name, split):
    return PLAIN / f"{split}.bin" if name == "plain" else DATA / f"{name}.{split}.bin"


class Stream:
    """A shuffled traversal of contiguous token chunks. Only the next-token edge
    overlaps. Epoch and cursor reconstruct the permutation without a large save."""

    def __init__(self, name, count=0):
        self.name = name
        self.data = np.memmap(path_for(name, "train"), dtype="<u2", mode="r")
        self.n = (len(self.data) - 1) // CHUNK
        if not self.n:
            raise ValueError(f"{name} needs at least {CHUNK + 1} training tokens.")
        self.base = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
        self.count = count
        self.epoch = None

    def next(self):
        epoch, index = divmod(self.count, self.n)
        if epoch != self.epoch:
            self.order = np.random.default_rng(SEED + self.base + epoch).permutation(self.n)
            self.epoch = epoch
        start = int(self.order[index]) * CHUNK
        self.count += 1
        return self.data[start : start + CHUNK + 1]


class Corpus:
    def __init__(self, counts=None, rng=None):
        self.streams = {}
        self.counts = Counter(counts or {})
        self.rng = np.random.default_rng(SEED)
        if rng:
            self.rng.bit_generator.state = rng
        self.available = {
            tag
            for tag in ("plain", "smol", "short", "custom", "dialog")
            if path_for(tag, "train").is_file()
            and path_for(tag, "train").stat().st_size >= 2 * (CHUNK + 1)
        }
        if "plain" not in self.available:
            raise ValueError(
                "Pretraining needs a text stream. Run python -m r2.prepare --text FILE."
            )

    def sample(self, f):
        z = self.rng.random()
        # The original curriculum shifts from prose to conversations.
        # With a smaller corpus, give missing sources' shares to prose.
        mix = min(1.0, max(0.0, (f - 0.15) / 0.80))
        name = (
            "dialog"
            if z < 0.004
            else "custom"
            if z < 0.035
            else "short"
            if z < 0.075
            else "smol"
            if z < 0.465 + 0.33 * mix
            else "plain"
        )
        if name not in self.available:
            name = "plain"
        if name not in self.streams:
            self.streams[name] = Stream(name, self.counts[name])
        row = self.streams[name].next()
        self.counts[name] += 1
        return row

    def batch(self, f, acc, device):
        rows = np.stack([self.sample(f) for _ in range(acc)])
        return torch.from_numpy((rows & 8191).astype(np.int32)).to(device=device, dtype=torch.long)


def validation_data(device):
    result = {}
    for name in ["plain", "smol", "short", "custom", "dialog", "basics"]:
        path = path_for(name, "val")
        if not path.is_file() or path.stat().st_size < 514:
            continue
        data = np.memmap(path, dtype="<u2", mode="r")
        length = min(49152 if device == "cuda" else 2048, len(data) - 1) // 256 * 256
        # Fixed windows for comparable metrics throughout this run.
        idx = np.linspace(0, len(data) - 257, length // 256, dtype=np.int64)
        aa = np.array([data[i : i + 257] for i in idx], dtype=np.int32)
        raw = torch.from_numpy(aa).long().to(device)
        result[name] = (
            raw[:, :-1] & 8191,
            (raw[:, 1:] & 8191)
            if name == "plain"
            else (raw[:, 1:] & 8191).masked_fill(raw[:, 1:] < 32768, -1),
        )
    return result


@torch.inference_mode()
def evaluate(model, val):
    model.eval()
    scores = {}
    for name, (x, y) in val.items():
        total = 0.0
        n = 0
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            for a, b in zip(x.split(12), y.split(12)):
                size = int((b != -1).sum())
                if not size:
                    continue
                total += model(a, b).item() * size
                n += size
        if n:
            scores[name] = round(total / n, 5)
    model.train()
    return scores


def rate(step, frac, peak):
    warm = min((step + 1) / 500, 1.0)
    cosine = 0.13 + 0.87 * (
        0.5 + 0.5 * math.cos(math.pi * max(0.0, min(1.0, (frac - 0.30) / 0.70)))
    )
    return peak * min(warm, cosine)


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = resolve_device(a.device)
    if a.steps is not None and a.steps < 1 or a.accum is not None and a.accum < 1 or a.seconds < 1:
        raise SystemExit("Steps, seconds and accumulation must be positive.")
    OUT.mkdir(exist_ok=True)
    RUN.mkdir(exist_ok=True)
    ckpt = OUT / "pretrain-resume.pt"
    if (BASE / "STOP-R2").exists():
        raise SystemExit("STOP-R2 exists")
    initial = time.time()
    if a.resume:
        model, s = load(ckpt, device)
        step = s["stats"]["step"]
        tokens = s["stats"]["tokens"]
        initial = s["initial"]
        corpus = Corpus(s["counts"], s["rng"])
        opt = model.optimizer(a.lr)
        opt.load_state_dict(s["optimizer"])
        del s
    else:
        if ckpt.exists():
            raise SystemExit("Pretraining checkpoint exists. Use --resume.")
        model = LoopGPT(Config()).to(device)
        step = tokens = 0
        corpus = Corpus()
        opt = model.optimizer(a.lr)
    end = (
        dt.datetime.fromisoformat(a.end.replace("Z", "+00:00")).timestamp()
        if a.end
        else time.time() + a.seconds
    )
    val = validation_data(device)
    params = sum(p.numel() for p in model.parameters())
    print(
        iso(),
        model.cfg,
        params,
        "parameters, end UTC",
        dt.datetime.fromtimestamp(end, dt.timezone.utc),
        flush=True,
    )
    model.train()
    now = time.time()
    last_log = last_save = last_val = now
    last_tokens = tokens
    last_seq = None
    history = []
    scores = {}
    if step == 0:
        scores = evaluate(model, val)
        log("pretrain-validation", step=0, tokens=0, loss=scores)

    def save(reason):
        stat = dict(
            step=step,
            tokens=tokens,
            reason=reason,
            saved=iso(),
            scores=scores,
            samples={k: int(v * CHUNK) for k, v in corpus.counts.items()},
        )
        checkpoint = payload(model, "pretrain", stat)
        atomic_save(
            ckpt,
            {
                **checkpoint,
                "optimizer": opt.state_dict(),
                "counts": dict(corpus.counts),
                "rng": corpus.rng.bit_generator.state,
                "initial": initial,
                "end": end,
            },
        )
        atomic_save(OUT / "pretrain.pt", checkpoint)
        write(RUN / "pretrain-saved.json", stat)
        print(iso(), "saved", step, reason, flush=True)

    stop = "budget"
    while time.time() < end and (a.steps is None or step < a.steps):
        if (BASE / "STOP-R2").exists():
            stop = "STOP-R2"
            break
        if step % 20 == 0 and not training_allowed():
            stop = "battery"
            break
        frac = (
            step / a.steps
            if a.steps
            else max(0.0, min(1.0, (time.time() - initial) / max(1.0, end - initial)))
        )
        t = (
            256
            if frac < 0.26
            else 384
            if frac < 0.58
            else 512
            if frac < 0.90
            else 768
            if frac < 0.975
            else 1024
        )
        if device == "cuda" and last_seq != t:
            torch.cuda.empty_cache()
            last_seq = t
        acc = a.accum or (4 if tokens < 50_000_000 else 6)
        batches = corpus.batch(frac, acc, device)
        lr = rate(step, frac, a.lr)
        for group in opt.param_groups:
            group["lr"] = lr * group["mult"]
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for row in batches:
            for part in range(a.sub):
                size = CHUNK // a.sub
                seq = row[part * size : part * size + size + 1]
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    loss = model(seq[:-1].view(-1, t), seq[1:].view(-1, t)) / (acc * a.sub)
                loss.backward()
                total_loss = total_loss + loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        tokens += acc * CHUNK
        step += 1
        history.append((float(total_loss), float(gn)))
        now = time.time()
        if step in (1, 5, 10, 25, 50, 100, 200) or now - last_log >= 30:
            mean = np.mean(history, axis=0)
            log(
                "pretrain",
                step=step,
                tokens=tokens,
                seq=t,
                lr=round(lr, 8),
                loss=round(float(mean[0]), 5),
                grad_norm=round(float(mean[1]), 4),
                speed=round((tokens - last_tokens) / (now - last_log)),
                gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)
                if device == "cuda"
                else 0,
                progress=round(frac, 5),
                sources={k: int(v * CHUNK) for k, v in corpus.counts.items()},
            )
            history.clear()
            last_log = now
            last_tokens = tokens
        if step in (50, 300, 800) or now - last_val >= 600:
            scores = evaluate(model, val)
            log("pretrain-validation", step=step, tokens=tokens, loss=scores)
            last_val = time.time()
        if step == 50 or now - last_save >= 300:
            save("periodic")
            last_save = time.time()
    scores = evaluate(model, val)
    log("pretrain-validation", step=step, tokens=tokens, loss=scores)
    save(stop)
    print(iso(), "PRETRAIN COMPLETE", stop, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end")
    parser.add_argument("--seconds", type=int, default=18000)
    parser.add_argument(
        "--steps", type=int, help="Optional total update cap, including resumed steps"
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--accum", type=int, help="Chunks per step (default 4, then 6)")
    parser.add_argument("--lr", type=float, default=0.00125)
    parser.add_argument("--sub", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", action="store_true")
    power(True)
    try:
        main(parser.parse_args())
    finally:
        power(False)
