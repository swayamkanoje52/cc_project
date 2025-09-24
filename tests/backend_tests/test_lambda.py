import json
import importlib
import sys
import pathlib

# Add backend/ to path so we can import handler.py from repo root
sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / "backend"))
handler = importlib.import_module("handler")


def make_event(body: dict):
    return {"body": json.dumps(body)}


def test_health_ok():
    resp = handler.health({}, {})
    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["ok"] is True
    assert body["service"] == "ai-model-hosting"


def test_sentiment_rule_fallback(monkeypatch):
    # Force backend error so we exercise fallback path
    def boom(_):
        raise RuntimeError("backend down")

    monkeypatch.setattr(handler, "_get_probs", lambda text: boom(text))

    event = make_event({"text": "this is awful and buggy", "explain": True})
    resp = handler.sentiment(event, {})
    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["source"] == "fallback"
    assert body["label"] in {"NEGATIVE", "NEUTRAL", "POSITIVE"}
    assert "latency_ms" in body
