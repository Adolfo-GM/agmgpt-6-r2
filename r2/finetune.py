"""Full-parameter assistant-only fine-tuning of AgmGPT-6-r2, with resumable batches."""

import argparse
import datetime as dt
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from r2.corpus import Mix, all_sets, validation
from r2.model import Config, LoopGPT
from r2.train import (
    BASE,
    OUT,
    RUN,
    atomic_save,
    iso,
    load,
    log,
    payload,
    power,
    resolve_device,
    training_allowed,
    write,
)

# Approximate shares of non-padding positions. All examples are complete
# conversations in separate attention rows. Loss covers only replies and EOT.
INSTRUCT = dict(
    smol=39,
    topics=26,
    custom=11,
    short=7,
    casual=4,
    dialog=2.4,
    everyday=1.5,
    basics=0.34,
    oasst=0.06,
    voice=0.075,
    play=0.065,
    guess=0.34,
    adventure=0.23,
    banter=0.6,
    reactions=0.44,
    code=1.4,
    identity=0.24,
    learn=0.35,
    names=0.21,
    creative=0.72,
    memory=2.6,
    follow=1.7,
    numbers=2.6,
    reading=4.8,
    details=3.2,
    arithmetic=4.5,
    practical=1.35,
)
# Optional intermediate stage. Retain conversation examples while increasing
# the variety and density of tasks with short, verifiable answers.
LESSONS = dict(
    smol=12,
    topics=9,
    custom=7,
    short=4,
    casual=4,
    dialog=3,
    everyday=1,
    basics=0.65,
    voice=0.08,
    play=0.08,
    guess=0.42,
    adventure=0.35,
    banter=0.85,
    reactions=0.65,
    code=3,
    identity=0.45,
    learn=1.0,
    names=0.55,
    creative=1.1,
    memory=5.5,
    follow=5,
    numbers=6,
    reading=7,
    details=12,
    arithmetic=16,
    practical=5,
)
CHAT = dict(
    smol=16,
    topics=13,
    custom=14,
    short=4,
    casual=13,
    dialog=10,
    everyday=6,
    basics=1.4,
    oasst=0.18,
    voice=0.55,
    play=0.45,
    guess=0.95,
    adventure=0.65,
    banter=1.7,
    reactions=1.3,
    code=1.3,
    identity=1.1,
    learn=1.5,
    names=1.05,
    creative=3.4,
    memory=5,
    follow=3.6,
    numbers=5.5,
    reading=2.5,
    details=2.8,
    arithmetic=3.5,
    practical=1.2,
)
TRANSFER = dict(
    smol=18,
    topics=15,
    custom=8,
    short=6,
    casual=4.2,
    dialog=3.6,
    everyday=2.2,
    basics=0.4,
    voice=0.13,
    play=0.16,
    guess=0.82,
    adventure=0.7,
    banter=1.4,
    reactions=0.85,
    code=1.6,
    identity=0.5,
    learn=0.7,
    names=0.45,
    creative=1.5,
    memory=2,
    follow=1.8,
    numbers=2,
    reading=3.5,
    details=2.5,
    arithmetic=2.8,
    practical=1.5,
    curiosity=6.5,
    preferences=5.8,
    persona=2.5,
    tracking=5.7,
    chainmath=6.6,
    games=1.5,
    rename=0.7,
    drawagain=1.25,
)
SOCIAL = dict(
    TRANSFER,
    smol=20,
    topics=16,
    custom=9,
    short=7,
    casual=6,
    dialog=4,
    everyday=2.4,
    basics=0.55,
    curiosity=2.75,
    preferences=2.6,
    persona=1.1,
    tracking=2.4,
    chainmath=3.2,
    games=1.3,
    humor=5.5,
    minis=6.4,
    wordmath=5.5,
    meet=5.75,
)
BOOST = dict(
    SOCIAL,
    smol=25,
    topics=17,
    short=8,
    casual=5,
    humor=2.5,
    minis=2.4,
    wordmath=2.7,
    meet=2.6,
    details=1.8,
    tracking=1.5,
    curiosity=3.5,
    activities=6.3,
    binding=18,
    comparisons=4.8,
)
BRIDGE = dict(
    BOOST,
    smol=22,
    topics=17,
    custom=9,
    short=7.5,
    casual=5.8,
    everyday=2.1,
    basics=0.58,
    identity=0.50,
    voice=0.16,
    activities=2.9,
    binding=6.4,
    comparisons=2.6,
    tracking=1.1,
    preferences=2,
    reading=2,
    learn=0.65,
    scripted=0.88,
    either=2.4,
    cues=5.4,
    changes=20,
    interrupted=8,
)
WORKSHOP = dict(
    BRIDGE,
    smol=34,
    topics=22,
    custom=8,
    short=9,
    casual=6.4,
    dialog=3.1,
    scripted=0.38,
    either=1.1,
    cues=2.6,
    changes=6.5,
    interrupted=5,
    about=5.1,
    interests=3.7,
    joker=3,
    pitch=4.7,
    related=7.8,
    capitals=5.1,
    ties=22,
    binding=7,
    pronouns=9.5,
    explanations=7.8,
)
FINISH = dict(
    WORKSHOP,
    smol=17,
    topics=11,
    custom=11,
    casual=7.5,
    everyday=3,
    voice=0.35,
    banter=2.5,
    adventure=1.5,
    identity=1.1,
    learn=1.2,
    interests=4.5,
    scripted=0.8,
    either=2.3,
    cues=3,
    ties=11,
    binding=8,
    pronouns=6,
    explanations=6,
    access=21,
    checkins=11,
)
POLISH = dict(
    smol=10,
    topics=7,
    custom=12,
    short=3,
    casual=12,
    dialog=10,
    everyday=5,
    basics=4,
    voice=2.4,
    play=2,
    guess=1.6,
    adventure=1.15,
    banter=2.9,
    reactions=1.8,
    code=1.1,
    identity=3,
    learn=3,
    names=3,
    creative=6,
    memory=6,
    follow=5,
    numbers=6.6,
    details=3,
    arithmetic=2.5,
    practical=1.2,
    curiosity=6.5,
    preferences=3.6,
    persona=2.8,
    tracking=3.7,
    chainmath=4.1,
    games=3.2,
    rename=1.4,
    drawagain=2,
    humor=4.5,
    minis=4.3,
    wordmath=3.2,
    meet=5.4,
    activities=5,
    binding=6,
    comparisons=2.5,
    scripted=2.2,
    either=3.2,
    cues=4.0,
    changes=10,
    interrupted=5,
    about=3.8,
    interests=3,
    joker=2,
    pitch=2.5,
    related=3.4,
    capitals=3,
    ties=7,
    pronouns=4,
    explanations=4,
)
PLANS = {
    "instruct": (INSTRUCT, 92_000_000, 0.00023),
    "lessons": (LESSONS, 26_000_000, 0.000165),
    "chat": (CHAT, 15_000_000, 0.000115),
    "transfer": (TRANSFER, 46_000_000, 0.000145),
    "social": (SOCIAL, 36_000_000, 0.000115),
    "boost": (BOOST, 44_000_000, 0.000113),
    "bridge": (BRIDGE, 36_000_000, 0.000088),
    "workshop": (WORKSHOP, 42_000_000, 0.000098),
    "finish": (FINISH, 7_600_000, 0.000057),
    "polish": (POLISH, 3_500_000, 0.000072),
}
STAGE_SEED = dict(
    instruct=62002,
    lessons=62005,
    chat=62003,
    transfer=62006,
    social=62007,
    boost=62008,
    bridge=62009,
    workshop=62010,
    finish=62011,
    polish=62004,
)
# Fixed macro objective for development checkpoint selection. The independent
# comparison uses untouched test records reserved inside corpus.validation().
DEV = dict(
    smol=1.0,
    topics=0.8,
    custom=1.0,
    short=0.5,
    casual=1.4,
    dialog=1.4,
    everyday=1.0,
    basics=1.0,
    memory=0.6,
    follow=0.55,
    numbers=0.55,
)


def tensor_pair(x, y, device):
    return (
        torch.as_tensor(x, dtype=torch.long, device=device),
        torch.as_tensor(y, dtype=torch.long, device=device),
    )


@torch.inference_mode()
def measure(model, batches, amp=True):
    device = model.words.weight.device
    model.eval()
    losses = defaultdict(float)
    records = defaultdict(int)
    targets = defaultdict(int)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        for tag, x, y, nt, ns in batches:
            if ns < 1:
                continue
            loss = model(*tensor_pair(x, y, device))
            targets[tag] += ns
            records[tag] += len(x)
            losses[tag] += float(loss) * ns
    results = {key: round(v / targets[key], 6) for key, v in losses.items()}
    if not targets:
        raise ValueError("No validation examples. Prepare a chat data file first.")
    denom = sum(DEV.get(k, 0) for k in results)
    score = (
        sum(DEV.get(k, 0) * v for k, v in results.items()) / denom
        if denom
        else sum(losses.values()) / sum(targets.values())
    )
    return dict(
        score=round(score, 6),
        loss=results,
        samples=dict(records),
        targets=dict(targets),
        nll=round(sum(losses.values()) / sum(targets.values()), 6),
    )


def one_step(model, opt, batches, lr):
    device = model.words.weight.device
    model.train()
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = lr * min(1.25, group["mult"])
    nt = sum(item[2] for item in batches)
    ns = sum(item[3] for item in batches)
    total = 0.0
    if not ns:
        raise ValueError("Empty target batch")
    for x, y, _, weight in batches:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(*tensor_pair(x, y, device)) * (weight / ns)
        loss.backward()
        total = total + loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return float(total), float(norm), nt, ns


def lr_at(lr, frac):
    warm = min(1.0, 0.1 + 0.9 * frac / 0.045)
    decay = 0.12 + 0.88 * (0.5 + 0.5 * math.cos(math.pi * max(0.0, min(1.0, (frac - 0.15) / 0.85))))
    return lr * min(warm, decay)


def available_plan(weights):
    sources = set(all_sets("train"))
    active = {k: v for k, v in weights.items() if k in sources}
    if not active:
        raise SystemExit(
            "No matching chat sources. Run python -m r2.prepare --chats FILE or use --weights."
        )
    return active


def smoke():
    torch.manual_seed(42)
    model = LoopGPT(Config(width=64, heads=2, prelude=1, shared=1, coda=1))
    opt = model.optimizer(0.0003)
    for tag, (weights, _, _) in PLANS.items():
        weights = available_plan(weights)
        mix = Mix(weights, area=1024)
        for _ in range(12):
            examples = [mix.sample() for _ in range(3)]
            for x, y, nt, ns in examples:
                assert np.all(y[x == 2] >= 0)
                assert np.all(y[x == 1] == -1)
                assert np.all(y[x == 3] == -1)
                assert 0 < ns < nt <= x.size
                assert (y == 3).sum() == (x == 2).sum()
        previous = Mix(weights, area=1024, state=mix.state())
        for _ in range(4):
            a = mix.sample()
            b = previous.sample()
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
        print(tag, "loss, gradient, tokens, supervised", one_step(model, opt, examples, 0.00025))
    scores = measure(model, validation(2))
    print("CPU trial passed.", scores["nll"])


def main(a):
    torch.set_num_threads(2)
    if a.smoke:
        smoke()
        return
    device = resolve_device(a.device)
    OUT.mkdir(exist_ok=True)
    RUN.mkdir(exist_ok=True)
    if a.seed is None:
        a.seed = STAGE_SEED[a.plan]
    torch.manual_seed(a.seed)
    plan, goal, lr = PLANS[a.plan]
    plan = json.loads(a.weights.read_bytes()) if a.weights else available_plan(plan)
    goal = a.tokens or goal
    lr = a.lr or lr
    tag = a.tag or a.plan
    if not re.fullmatch("[a-z0-9-]+", tag):
        raise ValueError("Invalid stage name")
    resume = OUT / f"{tag}-resume.pt"
    if (BASE / "STOP-R2").exists():
        raise SystemExit("STOP-R2 exists")
    if resume.exists() and not a.resume:
        raise SystemExit("Use --resume or choose a new --tag")
    if a.resume:
        model, saved = load(resume, device)
        p = saved["stats"]
        if saved["plan"] != plan or p["goal"] != goal:
            raise ValueError("Training plan changed")
        origin = saved["origin"]
        opt = model.optimizer(lr, 0.05)
        opt.load_state_dict(saved["optimizer"])
        mix = Mix(plan, a.area, saved["sampler"], seed=a.seed)
        step = p["step"]
        nt = p["tokens"]
        ns = p["supervised"]
        best = saved["best"]
        del saved
    else:
        path = a.input or OUT / "pretrain.pt"
        model, saved = load(path, device)
        origin = dict(
            checkpoint=path.name,
            stage=saved["stage"],
            step=saved["stats"]["step"],
            tokens=saved["stats"]["tokens"],
            supervised=saved["stats"].get("supervised"),
            ancestry=saved["stats"].get("origin"),
        )
        for field in ("pairs", "rejected_targets", "objective"):
            if field in saved["stats"]:
                origin[field] = saved["stats"][field]
        del saved
        opt = model.optimizer(lr, 0.05)
        mix = Mix(plan, a.area, seed=a.seed)
        step = nt = ns = 0
        best = math.inf
    end = dt.datetime.fromisoformat(a.end.replace("Z", "+00:00")).timestamp() if a.end else math.inf
    print(iso(), tag, origin, "lr", lr, "target", goal, "available", mix.summary, flush=True)
    dev = list(validation())
    at = time.time()
    print_at = save_at = at
    prev = nt
    saved_n = nt
    score = measure(model, dev)
    log(tag + "-dev", step=step, tokens=nt, **score)
    history = []

    def save(reason, score):
        nonlocal best
        stats = dict(
            origin=origin,
            step=step,
            tokens=nt,
            supervised=ns,
            saved=iso(),
            reason=reason,
            goal=goal,
            lr=lr,
            seed=mix.seed,
            dev=score["score"],
            dev_loss=score["loss"],
            sources=dict(mix.sources),
            source_targets=dict(mix.targets),
        )
        artifact = payload(model, tag, stats)
        if score["score"] < best:
            best = score["score"]
            atomic_save(OUT / f"{tag}-best.pt", artifact)
        atomic_save(OUT / f"{tag}.pt", artifact)
        atomic_save(
            resume,
            {
                **artifact,
                "sampler": mix.state(),
                "plan": plan,
                "origin": origin,
                "best": best,
                "optimizer": opt.state_dict(),
            },
        )
        write(RUN / f"{tag}-saved.json", stats)
        print(iso(), tag, "saved", step, reason, "best development score", best, flush=True)

    reason = "target reached"
    while nt < goal:
        if (BASE / "STOP-R2").exists():
            reason = "STOP-R2"
            break
        if time.time() >= end:
            reason = "budget"
            break
        if step % 25 == 0 and not training_allowed():
            reason = "battery"
            break
        batches = [mix.sample() for _ in range(a.accum)]
        rate = lr_at(lr, (nt + sum(b[2] for b in batches)) / goal)
        loss, gn, count, n = one_step(model, opt, batches, rate)
        history.append((loss, gn))
        step += 1
        nt += count
        ns += n
        now = time.time()
        if now - print_at >= 30 or step in (1, 5, 25, 50, 100) or nt >= goal:
            av = np.mean(history, axis=0)
            log(
                tag,
                step=step,
                tokens=nt,
                supervised=ns,
                loss=round(float(av[0]), 6),
                grad_norm=round(float(av[1]), 5),
                lr=round(rate, 9),
                gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)
                if device == "cuda"
                else 0,
                progress=round(nt / goal, 5),
                speed=round((nt - prev) / max(0.001, now - print_at)),
            )
            prev = nt
            print_at = now
            history = []
        if nt < goal and (now - save_at > 300 or nt - saved_n >= goal / a.intervals):
            score = measure(model, dev)
            log(tag + "-dev", step=step, tokens=nt, **score)
            save("periodic", score)
            saved_n = nt
            save_at = time.time()
    score = measure(model, dev)
    log(tag + "-dev", step=step, tokens=nt, **score)
    save(reason, score)
    print(iso(), tag, "COMPLETE", reason, flush=True)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", choices=tuple(PLANS), default="instruct")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--tag")
    p.add_argument("--weights", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--tokens", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--end")
    p.add_argument("--seed", type=int)
    p.add_argument("--area", type=int, default=6144)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--intervals", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.area < 1024 or a.accum < 1 or a.intervals < 1 or (a.tokens is not None and a.tokens < 1):
        p.error("Invalid batch options")
    if a.plan != "instruct" and not (a.input or a.resume or a.smoke):
        p.error("Specify --input for continued fine-tuning")
    return a


if __name__ == "__main__":
    power(True)
    try:
        main(parse())
    finally:
        power(False)
