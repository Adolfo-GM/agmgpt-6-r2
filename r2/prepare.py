"""Turn UTF-8 prose and JSONL chats into R2's little-endian uint16 training files."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from r2.corpus import DATA, MASK
from r2.runtime import AI, END, USER, encode, tokenizer
from r2.train import CHUNK, TOK


def transcript(obj):
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    if "messages" in obj:
        messages = obj["messages"]
        if not isinstance(messages, list) or not messages or len(messages) % 2:
            raise ValueError("Expected one or more full user/assistant pairs")
        parts = []
        for i, message in enumerate(messages):
            expected = "assistant" if i % 2 else "user"
            if not isinstance(message, dict) or message.get("role") != expected:
                raise ValueError(f"Expected role {expected} at message {i + 1}")
            parts.append(message.get("content"))
    else:
        parts = [obj.get("user"), obj.get("reply")]
    if not all(isinstance(s, str) and s.strip() for s in parts):
        raise ValueError("Each user and assistant message must be nonempty text")
    return list(zip(parts[::2], parts[1::2]))


def encode_chat(tok, pairs):
    row = []
    for question, response in pairs:
        row += [USER, *encode(tok, question), AI]
        row.extend(MASK | i for i in encode(tok, response))
        row.append(MASK | END)
    if not 5 <= len(row) <= 1025:
        raise ValueError("A conversation must fit 1,024 input tokens plus its last target")
    return np.asarray(row, dtype="<u2")


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield i, transcript(json.loads(line))
            except ValueError as e:
                raise ValueError(f"{path.name} line {i}: {e}") from e


def key(pairs):
    # Assign the same first question to exactly one split across all files.
    prompt = " ".join(pairs[0][0].casefold().split())
    return hashlib.blake2b(prompt.encode(), digest_size=16).digest()


def chats(dest, sources, tok):
    groups = {key(pairs) for path in sources.values() for _, pairs in rows(path)}
    if len(groups) < 2:
        raise ValueError("Use at least two distinct opening questions for a train/validation split")
    held = set(sorted(groups)[: max(1, len(groups) // 32)])
    info, indices = {}, {}
    for name, path in sources.items():
        counts = {"train": 0, "val": 0}
        with ExitStack() as stack:
            streams = {
                (split, ext): stack.enter_context((dest / f"{name}.{split}.{ext}").open("wb"))
                for split in counts
                for ext in ("bin", "len")
            }
            for i, pairs in rows(path):
                split = "val" if key(pairs) in held else "train"
                try:
                    record = encode_chat(tok, pairs)
                except ValueError as e:
                    raise ValueError(f"{path.name} line {i}: {e}") from e
                streams[split, "bin"].write(record.tobytes())
                streams[split, "len"].write(len(record).to_bytes(2, "little"))
                counts[split] += 1
        if not counts["train"]:
            raise ValueError(f"{name} has no training examples. Add more distinct questions.")
        info[name] = counts
        indices[name] = list(range(counts["val"]))
    (dest / "sft").mkdir()
    (dest / "sft/heldout.json").write_text(json.dumps(indices))
    return info


def prose(dest, path, tok):
    plain = dest / "plain"
    plain.mkdir()
    count = 0
    with (plain / "train.bin").open("w+b") as f, path.open(encoding="utf-8-sig") as src:
        for line in src:
            if line.strip():
                ids = [*encode(tok, line), END]
                f.write(np.asarray(ids, dtype="<u2").tobytes())
                count += len(ids)
        nval = max(257, count // 100)
        if count - nval < CHUNK + 1:
            raise ValueError(f"Provide at least {CHUNK + 258} encoded prose tokens")
        boundary = 2 * (count - nval)
        f.seek(boundary)
        with (plain / "val.bin").open("wb") as val:
            shutil.copyfileobj(f, val)
        f.truncate(boundary)
    return {"train": count - nval, "val": nval}


def demo(work):
    """Tiny test fixtures generated locally. They are unrelated to the published weights."""
    text, chat = work / "text.txt", work / "chat.jsonl"
    with text.open("w", encoding="utf-8") as f, chat.open("w", encoding="utf-8") as g:
        for i in range(512):
            f.write(
                f"On day {i}, Pip found a silver key and started looking for the matching door.\n"
            )
            g.write(json.dumps({"user": f"What follows {i}?", "reply": str(i + 1)}) + "\n")
    return text, {"custom": chat}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", type=Path, help="One document per line")
    p.add_argument("--chats", action="append", default=[], metavar="[NAME=]FILE")
    p.add_argument("--demo", action="store_true", help="Generate small test inputs")
    a = p.parse_args()
    if not (a.text or a.chats or a.demo) or (a.demo and (a.text or a.chats)):
        p.error("Provide --text and/or --chats, or use --demo alone")
    if DATA.exists():
        p.error(f"{DATA} already exists. Move it aside or use a clean checkout for a new corpus.")
    sources = {}
    for item in a.chats:
        name, sep, file = item.partition("=")
        if not sep:
            name, file = "custom", item
        if not name.isidentifier() or name == "plain" or name in sources:
            p.error(f"Invalid or repeated chat source {name!r}")
        sources[name] = Path(file)
    tok = tokenizer()
    # Only expose a new corpus once every input has been validated.
    with tempfile.TemporaryDirectory(dir=DATA.parent) as tmp:
        work = Path(tmp)
        dest = work / "prepared"
        dest.mkdir()
        if a.demo:
            a.text, sources = demo(work)
        info = dict(tokenizer_sha256=TOK)
        if a.text:
            info["prose_tokens"] = prose(dest, a.text, tok)
        if sources:
            info["chat_records"] = chats(dest, sources, tok)
        raw = json.dumps(info, indent=2)
        (dest / "manifest.json").write_text(raw)
        os.rename(dest, DATA)
        print(raw)


if __name__ == "__main__":
    main()
