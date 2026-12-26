"""Atomic saves. Adapted from Adolfo-GM's checkpoint writer, see licenses/checkpoint-MIT.txt."""

import hashlib
import os
import time
import uuid
from pathlib import Path

import torch


class ChunkedWriter:
    """Keep each write below 8 MiB even for large tensor storages."""

    def __init__(self, file):
        self.file = file

    def write(self, data):
        view = memoryview(data)
        size = len(view)
        while view:
            written = self.file.write(view[: 8 * 1024 * 1024])
            if not written:
                raise OSError("Short checkpoint write")
            view = view[written:]
        return size

    def flush(self):
        self.file.flush()

    def tell(self):
        return self.file.tell()


def replace_with_retry(source, destination):
    for attempt in range(20):
        try:
            Path(source).replace(destination)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(min(0.02 * 2**attempt, 0.5))


def tokenizer_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("wb", buffering=0) as output:
            torch.save(payload, ChunkedWriter(output))
            os.fsync(output.fileno())
        replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
