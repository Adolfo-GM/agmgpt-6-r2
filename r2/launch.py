"""One-click local AGM launcher. Reuse the matching loopback service if available."""

import argparse
import json
import sys
import urllib.error
import urllib.request
import webbrowser

from r2.server import DEFAULT, MODEL_NAME, App
from r2.weights import prepare


def matching_server(port):
    try:
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct.open(f"http://127.0.0.1:{port}/api/status", timeout=1.5) as r:
            data = json.loads(r.read(4096))
            return (
                data.get("model") == MODEL_NAME
                and data.get("app") == "AGM"
                and data.get("available")
                and data.get("preview") is False
            )
    except (OSError, ValueError, AttributeError):
        return False


def stop_server(port):
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/stop", method="POST", headers={"X-AGM-Stop": MODEL_NAME}
    )
    try:
        with direct.open(req, timeout=3) as response:
            if not json.loads(response.read(4096)).get("stopping"):
                sys.exit("AGM did not confirm the shutdown.")
    except urllib.error.HTTPError as exc:
        if exc.code == 409:
            sys.exit("AGM is busy. Finish or stop the current reply first.")
        sys.exit(f"AGM could not stop (HTTP {exc.code}).")
    except (ValueError, AttributeError, OSError):
        sys.exit("Could not contact AGM.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default=8792, type=int)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--no-open", action="store_true")
    p.add_argument("--offline", action="store_true")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--stop", action="store_true", help="Stop the AGM chat server")
    actions.add_argument(
        "--check", action="store_true", help="Check the running server without opening a browser"
    )
    args = p.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    if matching_server(args.port):
        if args.stop:
            stop_server(args.port)
            print("AGM is stopping.")
            return
        print("AGM is ready at", url, flush=True)
        if not args.no_open and not args.check:
            webbrowser.open(url)
        return
    if args.stop:
        print("No active AGM chat server on this port.")
        return
    if args.check:
        sys.exit("AGM is not running on this port.")
    prepare(offline=args.offline)
    try:
        server = App(args.port, DEFAULT, args.device)
    except OSError:
        sys.exit("The local port is busy. Try running AGM.cmd --port 8793")
    with server:
        print(
            f"AGM   /   {MODEL_NAME}\n\nOpen {url} in your browser.\nKeep this window open while you chat. Press Ctrl+C to quit.",
            flush=True,
        )
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
