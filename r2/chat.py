"""AGM terminal chat. Run python chat.py --help from the project folder."""

import argparse
import sys
from pathlib import Path

from r2.runtime import Chat
from r2.weights import FINAL, NAME, prepare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=FINAL)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--prompt")
    p.add_argument("--tokens", type=int, default=176)
    p.add_argument("--temperature", type=float, default=0.68)
    p.add_argument("--seed", type=int)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--offline", action="store_true", help="Never download missing weights")
    a = p.parse_args()
    prepare(a.checkpoint, offline=a.offline)
    bot = Chat(a.checkpoint, a.device)
    if a.prompt is None:
        print(f"AGM  /  {NAME}  /  {bot.device.upper()}  /  {bot.info['stage']}")
        print("Type /new to clear the conversation or /exit to quit.")
    history = []
    while True:
        try:
            user = a.prompt if a.prompt is not None else input("\nYou > ")
        except (EOFError, KeyboardInterrupt):
            break
        if user.strip().lower() in ("/quit", "/exit"):
            break
        if user.strip().lower() == "/new" and a.prompt is None:
            history.clear()
            print("New conversation.")
            continue
        if not user.strip():
            if a.prompt is not None:
                p.error("Empty prompt")
            continue
        print("AGM > ", end="", flush=True)
        prev = ""
        try:
            for event in bot.stream(
                user, history, limit=a.tokens, temperature=a.temperature, seed=a.seed
            ):
                if event["type"] == "token":
                    reply = event["text"]
                    print(reply[len(prev) :], end="", flush=True)
                    prev = reply
                elif event["type"] == "done":
                    history.append((user, event["text"]))
                    history = history[-32:]
                    print()
                    if a.verbose:
                        print({k: v for k, v in event.items() if k != "text"}, file=sys.stderr)
        except ValueError as e:
            if a.prompt is not None:
                p.error(str(e))
            print(str(e))
        except KeyboardInterrupt:
            print("\nStopped.")
        if a.prompt is not None:
            break


if __name__ == "__main__":
    main()
