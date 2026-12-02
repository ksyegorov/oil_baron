"""Списки доменов решают без модели. Кэш пишется только во временный файл."""

import json
from datetime import date, timedelta

from backend import reliability
from tests.llm_imitator import Imitator


def test_rules_trust_a_saved_source_and_block_a_social_network():
    """Списки доверяют источнику и блокируют соцсеть"""
    verdicts = reliability.judge_rules_only(
        ["twitter.com", "news.reuters.com", "example.com", "minfin.gov.ru"],
        {"reuters.com"},
    )
    assert verdicts["twitter.com"].reliable is False
    assert verdicts["news.reuters.com"].reliable is True
    assert "сохранённый" in verdicts["news.reuters.com"].reason
    assert verdicts["example.com"].reliable is False
    assert verdicts["minfin.gov.ru"].reliable is True


def test_judge_uses_a_fresh_cache_and_does_not_call_the_model(tmp_path, monkeypatch):
    """Свежий кэш не вызывает модель"""
    cache_path = tmp_path / "ratings.json"
    monkeypatch.setattr(reliability, "RATINGS_PATH", cache_path)
    today = date.today().isoformat()
    cache_path.write_text(
        json.dumps({"example.com": {"reliable": True, "reason": "из кэша", "rated": today}}),
        encoding="utf-8",
    )

    def fail(_domains):
        raise AssertionError("модель не должна вызываться")

    monkeypatch.setattr(reliability, "_ask_model", fail)
    verdicts = reliability.judge(["example.com", "reuters.com"], set())
    assert verdicts["example.com"].reason == "из кэша"
    assert verdicts["reuters.com"].reliable is True


def test_stale_cache_asks_the_model_and_stores_only_the_answer(tmp_path, monkeypatch):
    """Протухший кэш спрашивает модель и пишет только ответ"""
    cache_path = tmp_path / "ratings.json"
    monkeypatch.setattr(reliability, "RATINGS_PATH", cache_path)
    old = (date.today() - reliability.RATING_TTL - timedelta(days=1)).isoformat()
    cache_path.write_text(
        json.dumps({"example.com": {"reliable": True, "reason": "старое", "rated": old}}),
        encoding="utf-8",
    )

    def answer(domains):
        assert domains == ["example.com"]
        return {"example.com": reliability.Verdict(False, "однодневка", date.today().isoformat())}

    monkeypatch.setattr(reliability, "_ask_model", answer)
    verdicts = reliability.judge(["example.com"], set())
    assert verdicts["example.com"].reliable is False
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert saved["example.com"]["reason"] == "однодневка"


def test_rater_keeps_a_boolean_true_and_truncates_the_reason(tmp_path, monkeypatch):
    """Оценщик верит только булеву true и обрезает причину"""
    cache_path = tmp_path / "ratings.json"
    monkeypatch.setattr(reliability, "RATINGS_PATH", cache_path)
    monkeypatch.setenv(reliability.RATER_KEY_ENV, "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example")
    monkeypatch.setenv("LLMS", "оценка|rater-model|")
    monkeypatch.delenv("DEFAULT_LLM", raising=False)
    reason = "я" * 120
    prepared = json.dumps(
        {
            "ratings": [
                {"domain": "good.example", "reliable": True, "reason": reason},
                {"domain": "string.example", "reliable": "true", "reason": "строка"},
            ]
        },
        ensure_ascii=False,
    )
    imitator = Imitator([prepared])
    imitator.install(monkeypatch, reliability)
    verdicts = reliability.judge(
        ["good.example", "string.example", "missing.example"],
        set(),
    )
    assert verdicts["good.example"].reliable is True
    assert verdicts["good.example"].reason == "я" * 100
    assert verdicts["string.example"].reliable is False
    assert verdicts["string.example"].rated
    assert verdicts["missing.example"].reliable is False
    assert verdicts["missing.example"].rated == ""
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert saved["good.example"]["reliable"] is True
    assert saved["string.example"]["reliable"] is False
    assert "missing.example" not in saved
    exchange = imitator.exchanges[0]
    assert exchange.answer == prepared
    assert exchange.request["model"] == "rater-model"
    sent = {row["domain"] for row in json.loads(exchange.request["messages"][1]["content"])}
    assert sent == {"good.example", "string.example", "missing.example"}


def test_model_failure_does_not_mark_a_domain_as_rated(monkeypatch):
    """Сбой оценки не помечает домен как проверенный"""
    monkeypatch.delenv(reliability.RATER_KEY_ENV, raising=False)
    verdicts = reliability._ask_model(["example.com"])
    assert verdicts["example.com"].reliable is False
    assert verdicts["example.com"].rated == ""
