"""
Telegram alerts for the live trader (no extra dependency: one HTTPS call to the Bot API per message).

Setup, once:
  1. In Telegram, message @BotFather, send /newbot, and copy the token it gives you.
  2. Put it in .env:  TELEGRAM_BOT_TOKEN=123456:ABC...
  3. Send any message to your new bot (so it may write to you), then run
       uv run python -m pipeline.alerts chat-id
     and put the number it prints in .env:  TELEGRAM_CHAT_ID=...
  4. uv run python -m pipeline.alerts test     # sends a test message

Sending happens on a background thread, so a slow or failing Telegram never delays or stops trading;
failures are printed. Repeated alerts with the same key are throttled (e.g. one per error type per 5 min).
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path

API = "https://api.telegram.org/bot{token}/{method}"


# --------------------------------------------------------------------------- #
# Pure pieces
# --------------------------------------------------------------------------- #
class Throttle:
    """Allow a key at most once per `every` seconds."""

    def __init__(self, every: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.every, self.clock, self.last = every, clock, {}

    def allow(self, key: str) -> bool:
        now = self.clock()
        if key in self.last and now - self.last[key] < self.every:
            return False
        self.last[key] = now
        return True


def chat_ids(updates: Mapping) -> list[tuple[int, str]]:
    """(chat id, name) of every chat in a getUpdates response, first seen first."""
    seen: dict[int, str] = {}
    for u in updates.get("result", []):
        msg = u.get("message") or u.get("channel_post") or u.get("my_chat_member") or {}
        chat = msg.get("chat") or {}
        if "id" in chat and chat["id"] not in seen:
            seen[chat["id"]] = (
                chat.get("username") or chat.get("title") or chat.get("first_name", "")
            )
    return list(seen.items())


def error_key(err: str) -> str:
    """Group errors by type, so one flapping connection sends one alert, not hundreds."""
    return err.split("(", 1)[0][:60]


# --------------------------------------------------------------------------- #
# Sending
# --------------------------------------------------------------------------- #
class Notifier:
    """Base: prints nothing, sends nothing (used when Telegram is not configured)."""

    enabled = False

    def send(self, text: str, key: str | None = None) -> None:
        return None

    def close(self, timeout: float = 10.0) -> None:
        return None


class Telegram(Notifier):
    enabled = True

    def __init__(self, token: str, chat_id: str, throttle_s: float = 300.0) -> None:
        self.token, self.chat_id = token, chat_id
        self.throttle = Throttle(throttle_s)
        self.q: queue.Queue[str | None] = queue.Queue()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def send(self, text: str, key: str | None = None) -> None:
        if key is None or self.throttle.allow(key):
            self.q.put(text)

    def close(self, timeout: float = 10.0) -> None:
        self.q.put(None)
        self.worker.join(timeout)

    def _run(self) -> None:
        while (text := self.q.get()) is not None:
            try:
                post(self.token, "sendMessage", {"chat_id": self.chat_id, "text": text[:4000]})
            except Exception as exc:  # noqa: BLE001  never let alerts hurt trading
                print(f"  telegram send failed: {type(exc).__name__}", file=sys.stderr)


def post(token: str, method: str, params: Mapping[str, str] | None = None) -> dict:
    data = urllib.parse.urlencode(params or {}).encode()
    req = urllib.request.Request(API.format(token=token, method=method), data=data)
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def from_env(env: Mapping[str, str]) -> Notifier:
    token, chat = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
    return Telegram(token, chat) if token and chat else Notifier()


# --------------------------------------------------------------------------- #
# CLI: find the chat id, send a test
# --------------------------------------------------------------------------- #
def main() -> None:
    from pipeline.live_trader import load_env

    env = load_env(Path(".env").read_text()) if Path(".env").exists() else {}
    token = env.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("put TELEGRAM_BOT_TOKEN in .env first (see this module's docstring)")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "chat-id":
        ids = chat_ids(post(token, "getUpdates"))
        if not ids:
            raise SystemExit(
                "no chats yet: send your bot a message in Telegram, then run this again"
            )
        for cid, name in ids:
            print(f"TELEGRAM_CHAT_ID={cid}    ({name})")
    elif cmd == "test":
        if not env.get("TELEGRAM_CHAT_ID"):
            raise SystemExit(
                "put TELEGRAM_CHAT_ID in .env first (run: python -m pipeline.alerts chat-id)"
            )
        post(
            token,
            "sendMessage",
            {"chat_id": env["TELEGRAM_CHAT_ID"], "text": "WCC trader: test alert"},
        )
        print("sent")
    else:
        raise SystemExit("usage: python -m pipeline.alerts chat-id | test")


if __name__ == "__main__":
    main()
