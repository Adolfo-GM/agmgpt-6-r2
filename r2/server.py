"""AGM loopback-only chat. All generation, assets, and conversation state stay local."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from r2.weights import FINAL as DEFAULT
from r2.weights import NAME as MODEL_NAME
from r2.weights import ROOT, prepare

ASSETS = ROOT / "r2/ui"
ASSET_MAP = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/ui.css": ("ui.css", "text/css; charset=utf-8"),
    "/ui.js": ("ui.js", "text/javascript; charset=utf-8"),
    "/badge.svg": ("badge.svg", "image/svg+xml"),
    "/dm.woff2": ("dm.woff2", "font/woff2"),
}
STYLES = {
    "focused": (0.28, 0.82, 0.10),
    "balanced": (0.68, 0.90, 0.14),
    "playful": (0.83, 0.93, 0.19),
}


def request_options(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a chat request.")
    message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Enter a message first.")
    if len(message) > 6000:
        raise ValueError("Please send a shorter message.")
    style = data.get("style", "balanced")
    if not isinstance(style, str) or style not in STYLES:
        raise ValueError("Pick an available style.")
    limit = data.get("limit", 176)
    if type(limit) is not int or not 1 <= limit <= 512:
        raise ValueError("The reply limit must be between 1 and 512 tokens.")
    history = data.get("history", [])
    if not isinstance(history, list) or len(history) > 32:
        raise ValueError("Invalid chat history.")
    parsed = []
    for obj in history:
        if not isinstance(obj, dict):
            raise ValueError("Invalid turn.")
        u, a = obj.get("user"), obj.get("reply")
        if not all(isinstance(v, str) and 1 <= len(v) <= 12000 and v.strip() for v in (u, a)):
            raise ValueError("Invalid conversation text.")
        parsed.append((u, a))
    temp, top_p, repeat = STYLES[style]
    return dict(
        user=message, history=parsed, limit=limit, temperature=temp, top_p=top_p, repeat=repeat
    )


class App(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port=8792, checkpoint=DEFAULT, device="auto"):
        super().__init__(("127.0.0.1", port), Handler)
        self.path = Path(checkpoint).resolve()
        self.lock = threading.Lock()
        self.device = device
        self.bot = None
        self.stamp = None

    def load(self):
        stamp = self.path.stat().st_mtime_ns
        if self.bot is None or stamp != self.stamp:
            from r2.runtime import Chat

            self.bot = Chat(self.path, self.device)
            self.stamp = stamp
        return self.bot

    def status(self):
        data = dict(
            app="AGM",
            model=MODEL_NAME,
            available=self.path.is_file(),
            preview=self.path != DEFAULT.resolve(),
            parameters=33555968,
            context=1024,
            loops=2,
            layers=12,
            device=self.bot.device if self.bot else self.device,
        )
        if self.bot:
            data["stage"] = self.bot.info["stage"]
        if not data["preview"]:
            try:
                meta = json.loads(self.path.with_suffix(".json").read_bytes())
                if meta["name"] == MODEL_NAME:
                    for k in (
                        "stage",
                        "pretrain_tokens",
                        "fine_tune_tokens",
                        "parameters",
                        "context",
                    ):
                        if k in meta:
                            data[k] = meta[k]
            except (OSError, KeyError, ValueError):
                pass
        return data


class Handler(BaseHTTPRequestHandler):
    server_version = "AGM"
    sys_version = ""

    def log_message(self, *args):
        pass  # Never log request bodies, paths or prompts.

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def allowed(self):
        host = self.headers.get("Host", "").lower()
        if host not in {f"{h}:{self.server.server_port}" for h in ["localhost", "127.0.0.1"]}:
            return False
        origin = self.headers.get("Origin")
        return (origin is None or origin.lower() == f"http://{host}") and self.headers.get(
            "Sec-Fetch-Site"
        ) not in ("cross-site", "same-site")

    def headers_for(self, status, mime="application/json; charset=utf-8", size=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; connect-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.send_header("Connection", "close")
        self.close_connection = True
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def send_json(self, status, obj):
        blob = json.dumps(obj, allow_nan=False).encode()
        self.headers_for(status, size=len(blob))
        self.wfile.write(blob)

    def do_GET(self):
        if not self.allowed():
            return self.send_json(403, {"error": "Local requests only."})
        path = self.path.split("?", 1)[0]
        if path == "/api/status":
            return self.send_json(200, self.server.status())
        if path not in ASSET_MAP:
            return self.send_json(404, {"error": "Unknown path."})
        name, kind = ASSET_MAP[path]
        body = (ASSETS / name).read_bytes()
        self.headers_for(200, kind, len(body))
        self.wfile.write(body)

    def event(self, obj):
        self.wfile.write((json.dumps(obj, allow_nan=False) + "\n").encode())
        self.wfile.flush()

    def do_POST(self):
        if not self.allowed():
            return self.send_json(403, {"error": "Local requests only."})
        if self.path == "/api/stop":
            # Explicit launcher control for a background process. No browser
            # requests or implicit shutdown on a tab close.
            if (
                self.headers.get("Origin") is not None
                or self.headers.get("Sec-Fetch-Site") is not None
                or self.headers.get("X-AGM-Stop") != MODEL_NAME
            ):
                return self.send_json(403, {"error": "Use the local AGM launcher."})
            if not self.server.lock.acquire(blocking=False):
                return self.send_json(409, {"error": "Finish or stop the current reply first."})
            try:
                self.send_json(200, {"stopping": True})
                self.server.shutdown()
            finally:
                self.server.lock.release()
            return
        if self.path != "/api/chat":
            return self.send_json(404, {"error": "Unknown path."})
        if self.headers.get_content_type() != "application/json":
            return self.send_json(415, {"error": "Send JSON."})
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if not 0 < size <= 196608:
                raise ValueError("Message is too large or empty.")
            params = request_options(json.loads(self.rfile.read(size)))
        except (ValueError, TypeError, RecursionError) as e:
            return self.send_json(400, {"error": str(e)})
        if not self.server.path.is_file():
            return self.send_json(
                503, {"error": "The AGM checkpoint is unavailable. Check the local model folder."}
            )
        if not self.server.lock.acquire(timeout=1.0):
            return self.send_json(
                409, {"error": "AGM is finishing another reply. Try again in a moment."}
            )
        try:
            self.headers_for(200, "application/x-ndjson; charset=utf-8")
            if self.server.bot is None:
                self.event(dict(type="loading"))
            bot = self.server.load()
            for item in bot.stream(**params):
                self.event(item)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            pass
        except ValueError as exc:
            self.event(dict(type="error", error=str(exc)))
        except Exception as exc:
            print("Generation failed:", type(exc).__name__, file=sys.stderr, flush=True)
            self.event(
                dict(
                    type="error",
                    error="AGM could not finish. Try a shorter message or restart AGM in CPU mode.",
                )
            )
        finally:
            self.server.lock.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8792)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--open", action="store_true")
    p.add_argument("--warmup", action="store_true")
    p.add_argument("--offline", action="store_true", help="Never download missing weights")
    a = p.parse_args()
    prepare(a.checkpoint, offline=a.offline)
    try:
        server = App(a.port, a.checkpoint, a.device)
    except OSError as exc:
        p.error(f"Cannot listen on port {a.port} ({exc}). Try --port 8793.")
    with server as app:
        url = f"http://127.0.0.1:{app.server_port}/"
        if a.warmup:
            with app.lock:
                app.load()
        print("AGM  /  " + MODEL_NAME + "  /  " + url, flush=True)
        if a.open:
            webbrowser.open(url)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
