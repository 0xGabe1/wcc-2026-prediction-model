from pipeline.alerts import Notifier, Telegram, Throttle, chat_ids, error_key, from_env


def test_throttle_allows_once_per_window() -> None:
    now = [0.0]
    t = Throttle(300, clock=lambda: now[0])
    assert t.allow("a") and not t.allow("a") and t.allow("b")
    now[0] = 299
    assert not t.allow("a")
    now[0] = 301
    assert t.allow("a")


def test_chat_ids_from_updates() -> None:
    updates = {
        "result": [
            {"message": {"chat": {"id": 42, "first_name": "G"}}},
            {"message": {"chat": {"id": 42, "first_name": "G"}}},
            {"channel_post": {"chat": {"id": -100, "title": "alerts"}}},
            {"edited_message": {}},
        ]
    }
    assert chat_ids(updates) == [(42, "G"), (-100, "alerts")]
    assert chat_ids({"result": []}) == []


def test_error_key_groups_by_type() -> None:
    assert error_key("URLError(timed out)") == error_key("URLError(connection reset)") == "URLError"


def test_from_env_needs_both_values() -> None:
    assert not from_env({}).enabled
    assert not from_env({"TELEGRAM_BOT_TOKEN": "t"}).enabled
    n = from_env({"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "1"})
    assert isinstance(n, Telegram) and n.enabled
    n.throttle = Throttle(300)
    n.close()  # worker exits cleanly without sending anything
    Notifier().send("x")  # the no-op notifier accepts anything


def test_telegram_throttles_keyed_messages(monkeypatch) -> None:
    sent = []
    monkeypatch.setattr(
        "pipeline.alerts.post", lambda token, method, params: sent.append(params["text"])
    )
    n = Telegram("t", "1")
    n.send("err 1", key="URLError")
    n.send("err 2", key="URLError")
    n.send("order")
    n.close()
    assert sent == ["err 1", "order"]
