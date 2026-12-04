"""В проверочный контекст не попадает ничего новее отсечки."""

import json
from datetime import date

import pandas as pd

from backend import cutoff_gate

CUTOFF = date(2024, 6, 15)


def test_month_cutoff_is_the_last_day_not_the_first():
    """Месяц без дня читается как его последний день"""
    assert cutoff_gate.parse_cutoff("2024-06") == date(2024, 6, 1)
    assert cutoff_gate.knowledge_end("2024-06") == date(2024, 6, 30)
    assert cutoff_gate.knowledge_end("2024-06-15") == date(2024, 6, 15)
    assert cutoff_gate.parse_cutoff("") is None
    assert cutoff_gate.parse_cutoff("не дата") is None


def test_model_without_cutoff_is_rejected():
    """Модель без cut-off или с более поздним не вызывается"""
    ok, reason = cutoff_gate.check_llm(None, CUTOFF)
    assert not ok
    assert "cut-off" in reason
    ok, reason = cutoff_gate.check_llm(date(2024, 7, 1), CUTOFF)
    assert not ok
    assert "позже" in reason
    ok, reason = cutoff_gate.check_llm(date(2024, 6, 15), CUTOFF)
    assert ok and reason == ""


def test_month_is_allowed_only_when_it_has_ended():
    """Месяц доступен, только если он уже закончился"""
    assert cutoff_gate.month_allowed(date(2024, 5, 1), CUTOFF)
    assert not cutoff_gate.month_allowed(date(2024, 6, 1), CUTOFF)


def test_series_index_drops_an_open_month():
    """Незакрытый месяц выпадает из окна пересчёта"""
    index = pd.to_datetime(["2024-05-01", "2024-06-01"])
    series = pd.Series([80.0, 90.0], index=index)
    clipped = cutoff_gate.clip_series_index(series, CUTOFF)
    assert list(clipped.index) == [index[0]]


def test_news_payload_keeps_an_item_by_its_own_date():
    """Новость закрывается по published, дата в тексте её не закрывает"""
    data = {
        "items": [
            {"title": "старая", "published": "2024-06-01 12:00 UTC", "summary": "сделка 2024-07-01"},
            {"title": "без даты", "published": "", "summary": ""},
            {"title": "новая", "published": "2024-06-16 00:00 UTC", "summary": ""},
            {"title": "в день отсечки", "published": "2024-06-15 23:00 UTC", "summary": ""},
        ]
    }
    kept, dropped = cutoff_gate.filter_news_payload(data, CUTOFF)
    assert [item["title"] for item in kept["items"]] == ["старая", "в день отсечки"]
    assert len(dropped) == 2


def test_documents_need_a_publication_date():
    """Фрагмент отчёта закрывается по своей published"""
    data = {
        "fragments": [
            {"title": "свежий", "published": "2024-07", "text": "запас"},
            {"title": "годный", "published": "2024-05-01", "text": "план на 2024-08-01"},
            {"title": "без даты", "text": "добыча"},
        ]
    }
    kept, dropped = cutoff_gate.filter_documents_payload(data, CUTOFF)
    assert [item["title"] for item in kept["fragments"]] == ["годный"]
    assert len(dropped) == 2


def test_forecast_payload_rejects_a_model_that_knows_the_future():
    """Прогноз закрывается по knowledge_date модели"""
    fresh = {"model_id": "brent-arima", "knowledge_date": "2024-07", "last": {"date": "2024-05"}}
    payload, dropped = cutoff_gate.filter_forecast_payload(fresh, CUTOFF)
    assert "error" in payload
    assert "раньше" in payload["error"]
    assert dropped

    ready = {
        "model_id": "brent-arima",
        "knowledge_date": "2024-05",
        "last": {"date": "2024-06"},
    }
    payload, dropped = cutoff_gate.filter_forecast_payload(ready, CUTOFF)
    assert payload == ready
    assert dropped == []

    broken, _ = cutoff_gate.filter_forecast_payload({"error": "нет модели"}, CUTOFF)
    assert broken["error"] == "нет модели"


def test_admit_passes_through_without_a_cutoff_and_rejects_plain_text():
    """Без отсечки ответ проходит, текст без JSON — нет"""
    open_gate = cutoff_gate.admit("search_news", "не json", None)
    assert open_gate.content == "не json"
    assert open_gate.trace == {}

    closed = cutoff_gate.admit("search_news", "не json", CUTOFF)
    body = json.loads(closed.content)
    assert "error" in body
    assert closed.trace["kind"] == "gate"
    assert closed.trace["count"] == 1


def test_admit_blocks_a_later_series_and_keeps_a_resource_request():
    """Ряд новее отсечки закрыт целиком, запрос ресурса остаётся"""
    raw = json.dumps(
        {
            "series": [
                {
                    "title": "Brent",
                    "as_of": "2024-06-01",
                    "points": [{"date": "2024-05", "value": 1}, {"date": "2024-06", "value": 2}],
                },
                {
                    "title": "Поздний",
                    "as_of": "2026-12-01",
                    "points": [{"date": "2024-05", "value": 1}],
                },
            ]
        }
    )
    admitted = cutoff_gate.admit("read_series", raw, CUTOFF)
    series = json.loads(admitted.content)["series"]
    assert [item["title"] for item in series] == ["Brent"]
    assert series[0]["points"] == [{"date": "2024-05", "value": 1}, {"date": "2024-06", "value": 2}]
    assert admitted.trace["kind"] == "gate"

    request = json.dumps({"recorded": True, "kind": "data"})
    kept = cutoff_gate.admit("request_resource", request, CUTOFF)
    assert json.loads(kept.content)["recorded"] is True
    assert kept.dropped == []


def test_chart_blocks_a_snapshot_after_the_cutoff():
    """График со снимком новее отсечки закрыт, более ранний снимок проходит целиком"""
    raw = json.dumps(
        {
            "shown": True,
            "title": "Brent",
            "datasets": [
                {
                    "title": "Brent",
                    "as_of": "2026-12-01",
                    "points": [{"x": "2024-05", "y": 80}, {"x": "2024-06", "y": 90}],
                }
            ],
        },
        ensure_ascii=False,
    )
    admitted = cutoff_gate.admit("draw_chart", raw, CUTOFF)
    data = json.loads(admitted.content)
    assert data["datasets"] == []
    assert "раньше" in data["error"]
    assert "snapshot_after_cutoff" not in admitted.content
    assert admitted.trace["kind"] == "gate"

    early = json.dumps(
        {
            "shown": True,
            "datasets": [
                {"title": "Brent", "as_of": "2024-05-01", "points": [{"x": "2024-06", "y": 1}]}
            ],
        }
    )
    kept = cutoff_gate.admit("draw_chart", early, CUTOFF)
    body = json.loads(kept.content)
    assert body["datasets"][0]["points"] == [{"x": "2024-06", "y": 1}]
    assert kept.dropped == []


def test_fetch_without_a_date_or_after_the_cutoff_is_rejected():
    """Скачанный ряд без даты или новее отсечки закрыт целиком"""
    no_date = json.dumps({"title": "Ряд", "points": [{"date": "2024-05", "value": 1}]})
    rejected = cutoff_gate.admit("fetch_dataset", no_date, CUTOFF)
    assert "нет даты" in json.loads(rejected.content)["error"]
    assert rejected.trace["kind"] == "gate"

    future = json.dumps(
        {"title": "Ряд", "as_of": "2024-06-16", "points": [{"date": "2024-05", "value": 1}]}
    )
    rejected = cutoff_gate.admit("fetch_dataset", future, CUTOFF)
    assert "раньше" in json.loads(rejected.content)["error"]
    assert "points" not in json.loads(rejected.content)

    ready = json.dumps(
        {
            "title": "Ряд",
            "as_of": "2024-06-15",
            "points": [{"date": "2024-05", "value": 1}, {"date": "2024-06", "value": 2}],
        }
    )
    kept = cutoff_gate.admit("fetch_dataset", ready, CUTOFF)
    data = json.loads(kept.content)
    assert data["points"] == [{"date": "2024-05", "value": 1}, {"date": "2024-06", "value": 2}]
    assert kept.dropped == []


def test_rejection_message_lists_models_that_still_fit():
    """Отказ модели перечисляет те, что ещё подходят"""
    text = cutoff_gate.llm_rejection_message(
        CUTOFF,
        "новая",
        date(2025, 1, 1),
        [("старая", date(2024, 1, 1)), ("пустая", None)],
    )
    assert "2024-06-15" in text
    assert "старая" in text
    assert "пустая" not in text
