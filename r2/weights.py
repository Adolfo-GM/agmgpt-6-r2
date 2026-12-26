"""Fetch the published checkpoint once. Only the standard library is needed."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "AgmGPT-6-r2"
FINAL = ROOT / "out-r2" / f"{NAME}.pt"
TOKENIZER = ROOT / "data/r2/tokenizer.json"
URL = f"https://github.com/Adolfo-GM/agmgpt-6-r2/releases/download/v1.0.0/{FINAL.name}"
CHUNK = 1024 * 1024


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, meta):
    if path.stat().st_size != meta["bytes"] or digest(path) != meta["sha256"]:
        raise ValueError(f"Checkpoint integrity check failed for {path.name}.")


def ensure_weights(path=FINAL, *, offline=False):
    """Verify the bundled release. Never download over a user-supplied file."""
    path = Path(path)
    if path.resolve() != FINAL.resolve():
        if not path.is_file():
            raise FileNotFoundError(f"Custom checkpoint not found: {path}")
        return path
    meta = json.loads(FINAL.with_suffix(".json").read_bytes())
    if meta["name"] != NAME or digest(TOKENIZER) != meta["tokenizer_sha256"]:
        raise ValueError("The release metadata and tokenizer do not match.")
    if path.exists():
        verify(path, meta)
        return path
    if offline:
        raise FileNotFoundError(f"Offline mode needs {path}. Extract the complete release ZIP.")
    print(f"Downloading {NAME} from GitHub ({meta['bytes'] / 2**20:.0f} MiB)…", file=sys.stderr)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as dest:
            tmp = Path(dest.name)
            request = urllib.request.Request(URL, headers={"User-Agent": "agmgpt-6-r2/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("The release download requires HTTPS.")
                while chunk := response.read(CHUNK):
                    if dest.tell() + len(chunk) > meta["bytes"]:
                        raise ValueError("The download is larger than the release manifest.")
                    dest.write(chunk)
        verify(tmp, meta)
        if path.exists():
            verify(path, meta)
        else:
            os.replace(tmp, path)
    except urllib.error.URLError as exc:
        raise OSError(f"Download failed ({exc.reason}). Save {URL} to {path}.") from exc
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def prepare(path=FINAL, *, offline=False):
    try:
        return ensure_weights(path, offline=offline)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"AGM: {exc}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify without downloading")
    args = parser.parse_args()
    print("Verified", prepare(offline=args.offline))
