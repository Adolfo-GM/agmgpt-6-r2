"""Shared, entirely local inference for the terminal, browser, and experiments."""

from __future__ import annotations

import hashlib
import math
import secrets
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from r2.model import Config, LoopGPT
from r2.weights import FINAL, NAME
from r2.weights import TOKENIZER as TOK_PATH

FORMAT = "agm-loop-r2-v1"
USER, AI, END = 1, 2, 3


def read_weights(path, device="cpu"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {path.name}. Run python -m r2.weights.")
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if saved.get("format") != FORMAT or saved.get("name") != NAME:
        raise ValueError("This is not an AgmGPT-6-r2 checkpoint.")
    if saved.get("tokenizer_sha256") != hashlib.sha256(TOK_PATH.read_bytes()).hexdigest():
        raise ValueError("The r2 checkpoint and tokenizer do not match.")
    config = Config(**saved["config"])
    if config.vocab != 8192:
        raise ValueError("Incorrect r2 vocabulary.")
    model = LoopGPT(config)
    model.load_state_dict(saved["model"], strict=True)
    if str(device).startswith("cuda"):
        model = model.to(
            device=device, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
    else:
        model = model.to(device)
    return model.eval(), {k: saved[k] for k in ("stage", "stats")}


def tokenizer():
    tok = Tokenizer.from_file(str(TOK_PATH))
    if [tok.token_to_id(x) for x in ["<|user|>", "<|ai|>", "<|eos|>"]] != [USER, AI, END]:
        raise ValueError("Invalid chat boundary IDs")
    # Literal control text in user messages is ordinary text, never a role change.
    tok.encode_special_tokens = True
    return tok


def encode(tok, s):
    return tok.encode(" " + s.strip(), add_special_tokens=False).ids


def build_prompt(tok, user, history, max_context, requested):
    if not isinstance(user, str) or not user.strip():
        raise ValueError("Enter a message.")
    if len(user) > 6000:
        raise ValueError("Please send a shorter message.")
    prompt = [USER] + encode(tok, user) + [AI]
    budget = min(requested, max_context - len(prompt))
    if budget < min(requested, 32):
        raise ValueError(
            f"This message uses {len(prompt)} tokens. Leave at least 32 of {max_context} for a reply."
        )
    used = 0
    for prev, reply in reversed(history):
        pair = [USER] + encode(tok, prev) + [AI] + encode(tok, reply) + [END]
        if len(pair) + len(prompt) + budget > max_context:
            break
        prompt = pair + prompt
        used += 1
    return prompt, budget, used


def penalty_mask(ids, n=4):
    if len(ids) < n:
        return set()
    prefix = ids[-(n - 1) :]
    return {ids[i + n - 1] for i in range(len(ids) - n + 1) if ids[i : i + n - 1] == prefix}


def pick(scores, ids, temperature, rng, top_p=0.90, repeat=0.14):
    scores = scores.detach().float().cpu().clone()
    eos = scores[END].item()
    scores[:64] = -torch.inf
    if ids:
        scores[END] = eos
    if repeat > 0 and ids:
        recent = set(ids[-56:])
        scores[list(recent)] -= repeat
        banned = penalty_mask(ids)
        if banned:
            scores[list(banned)] = -torch.inf
    if temperature == 0:
        return int(scores.argmax())
    values, indices = torch.topk(scores, 60)
    probs = (values / temperature).softmax(-1)
    probs.masked_fill_(probs.cumsum(-1) - probs >= top_p, 0.0)
    return int(indices[torch.multinomial(probs, 1, generator=rng).item()])


class Chat:
    def __init__(self, path=FINAL, device="auto", threads=4):
        torch.set_num_threads(threads)
        self.path = Path(path)
        self.tok = tokenizer()
        if device == "auto":
            try:
                device = (
                    "cuda"
                    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > (768 << 20)
                    else "cpu"
                )
            except (RuntimeError, OSError):
                device = "cpu"
            try:
                self.model, self.info = read_weights(path, device)
            except (torch.OutOfMemoryError, torch.cuda.CudaError):
                device = "cpu"
                torch.cuda.empty_cache()
                self.model, self.info = read_weights(path, device)
        else:
            self.model, self.info = read_weights(path, device)
        self.device = device
        self.context = self.model.cfg.context
        self.parameters = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def stream(
        self, user, history=(), *, limit=176, temperature=0.68, seed=None, repeat=0.14, top_p=0.90
    ):
        if not isinstance(limit, int) or not 1 <= limit <= 512:
            raise ValueError("Choose 1 to 512 tokens.")
        if not math.isfinite(temperature) or not 0 <= temperature <= 1.4:
            raise ValueError("Invalid temperature.")
        prompt, budget, used = build_prompt(self.tok, user, history, self.context, limit)
        seed = secrets.randbits(62) if seed is None else int(seed)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        yield dict(
            type="start",
            model=NAME,
            device=self.device,
            history_used=used,
            prompt_tokens=len(prompt),
            budget=budget,
            seed=str(seed),
        )
        started = time.perf_counter()
        cache = self.model.new_cache()
        x = torch.tensor([prompt], device=self.device)
        offset = 0
        ids = []
        previous = ""
        reason = "length"
        for _ in range(budget):
            logits = self.model(x, cache=cache, start=offset)[0]
            new = pick(logits, ids, temperature, rng, top_p, repeat)
            if new == END:
                reason = "end"
                break
            ids.append(new)
            offset += x.size(1)
            x = torch.tensor([[new]], device=self.device)
            text = self.tok.decode(ids).lstrip()
            if not text.endswith("\ufffd") and text != previous:
                yield dict(type="token", text=text)
                previous = text
        seconds = time.perf_counter() - started
        yield dict(
            type="done",
            text=previous.rstrip(),
            reason=reason,
            tokens=len(ids),
            seconds=round(seconds, 3),
            tokens_per_second=round(len(ids) / max(0.001, seconds), 1),
        )
