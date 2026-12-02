"""Склейка хода и реестр сценариев. Живую модель эти тесты не вызывают."""

import json
import logging

import pytest

from backend import agent, forecast
from backend.agent import ReasoningChunk
from scenario_tests import harness
from scenario_tests.cases import SCENARIOS, require_fragment_numbers, require_horizon_band
from scenario_tests.harness import (
    Turn,
    assemble,
    decimal_in,
    isolate_forecast_state,
    mentions,
    number_of,
    pairs,
    parse_judge,
)


def test_assemble_replaces_the_draft_and_keeps_the_trace():
    """Склейка хода заменяет черновик и оставляет шаги"""
    events = [
        ReasoningChunk("смотрю ряд"),
        {"kind": "call", "name": "read_series", "arguments": "{}"},
        {"kind": "result", "title": "Ряд", "content": "{}"},
        "Черновик",
        {"kind": "review", "fits": False, "text": "мимо"},
        {"kind": "reset_answer"},
        "Готовый ответ",
        {"kind": "needs", "items": [{"kind": "data"}]},
    ]
    turn = assemble(events)
    assert turn.answer == "Готовый ответ"
    assert [step["kind"] for step in turn.trace] == ["reasoning", "call", "result", "review"]
    assert turn.trace[0]["text"] == "смотрю ряд"
    assert turn.needs == [{"kind": "data"}]


def test_horizon_band_checks_only_the_last_month():
    """Диапазон шока смотрит на последний месяц, не на весь путь"""
    points = [
        {"date": "2026-11", "forecast": 123.7, "lower": 109.9, "upper": 137.5},
        {"date": "2027-04", "forecast": 124.8, "lower": 90.9, "upper": 158.7},
    ]
    result = {"kind": "result", "content": json.dumps({"model_id": "brent-balance", "points": points})}
    report = harness.Report(
        agent.LLM("тест", "https://example.invalid", "TEST_KEY", "secret", "m", "2024-06"),
        logging.getLogger("scenario-horizon"),
    )
    require_horizon_band(report, Turn(answer="Сценарий: 124,8, интервал 90,9–158,7."), result)
    assert report.passed()

    report.checks.clear()
    require_horizon_band(report, Turn(answer="Только центр 124,8."), result)
    failed = [item for item in report.checks if not item.ok]
    assert len(failed) == 1
    assert "90.9" in failed[0].detail
    assert "123.7" not in failed[0].detail


def test_mentions_accepts_a_comma_and_rejects_a_longer_number():
    """Число ищется и с запятой, и не внутри другого числа"""
    assert mentions("Brent 123,93 USD", 123.93, places=2)
    assert mentions("около 80", 80.0, places=1)
    assert not mentions("цена 1123.93", 123.93, places=2)


def test_decimal_in_accepts_rounding_and_a_barrel_unit_change():
    """Десятичная совпадает по величине: хвост и тысячи против миллионов"""
    assert decimal_in("спрос 106.80 млн", "106.8")
    assert decimal_in("апрель 117,29", "117.3")
    assert decimal_in("март 103.13", "103.1")
    assert decimal_in("не-ОЭСР +390 тыс. барр./сут", "0.39")
    assert decimal_in("Индия +40 тыс.", "0.04")
    assert decimal_in("до 380 тыс. барр./сут", "0.38")
    assert not decimal_in("спрос 105.1", "106.8")
    assert not decimal_in("март 103.19", "103.1")
    assert not decimal_in("апрель 117.29", "117.4")
    assert not decimal_in("рост 0.38 и 0.2", "0.18")
    assert not decimal_in("МЭА −2.5 и ОПЕК +0.2", "2.7")
    assert not decimal_in("цена 21.5", "1.5")


def test_pairs_keep_a_note_between_the_call_and_the_result():
    """Заметка между вызовом и результатом не рвёт пару"""
    trace = [
        {"kind": "call", "name": "search_documents"},
        {"kind": "note", "title": "База отчётов"},
        {"kind": "result", "content": "{}"},
        {"kind": "call", "name": "draw_chart"},
    ]
    found = pairs(trace)
    assert found[0][0]["name"] == "search_documents"
    assert found[0][1]["kind"] == "result"
    assert found[1] == ({"kind": "call", "name": "draw_chart"}, None)


def test_judge_json_is_read_from_surrounding_text():
    """Ответ судьи читается из JSON"""
    assert parse_judge('текст {"ok": false, "why": "нет страницы"}') == (False, "нет страницы")
    assert parse_judge('{"ok": true}') == (True, "")
    assert parse_judge("не json")[0] is None


def test_registry_functions_are_named_and_distinct():
    """Реестр сценариев — функции с номерами и названиями"""
    numbers = [number_of(fn) for fn in SCENARIOS]
    assert numbers == sorted(numbers)
    assert len(numbers) == len(set(numbers))
    assert all((fn.__doc__ or "").strip() for fn in SCENARIOS)


def test_number_of_rejects_a_free_name():
    """Номер сценария берётся из имени функции"""

    def scenario_03():
        """Название"""

    def other():
        """Название"""

    assert number_of(scenario_03) == 3
    with pytest.raises(ValueError):
        number_of(other)


def test_isolate_does_not_rewrite_the_user_model_list(tmp_path, monkeypatch):
    """Временный список моделей не затирает файл пользователя"""
    original = forecast.STATE_PATH
    before = original.read_bytes() if original.exists() else None
    monkeypatch.setattr(harness, "isolated", False)
    try:
        folder = isolate_forecast_state()
        forecast.write_state({"loaded": ["brent-arima"]})
        assert forecast.STATE_PATH.parent == folder
        assert forecast.read_state()["loaded"] == ["brent-arima"]
        assert forecast.STATE_PATH != original
    finally:
        forecast.STATE_PATH = original
        harness.isolated = False
    after = original.read_bytes() if original.exists() else None
    assert after == before


def test_decimals_skip_a_calendar_date():
    """Дата дд.мм.гггг не считается десятичной ценой"""
    assert harness.decimals("поставка 01.12.2026 и цена 1,5") == ["1.5"]
    found = harness.decimals("Reuters, 12.10.2026: 16,83")
    assert "12.10" not in found
    assert "16.83" in found


def test_decimals_skip_a_short_date_beside_a_full_one():
    """День и месяц без года рядом с полной датой — не цена"""
    found = harness.decimals("Rigzone 30.11 и 01.12.2026, FT 25.11.2026")
    assert "30.11" not in found
    assert "25.11" not in found
    assert harness.decimals("спот 30.11 USD") == ["30.11"]
    assert "12.10" in harness.decimals("цена 12.10 USD на 01.12.2026")


def test_decimal_from_pair_accepts_a_labeled_gap_and_rejects_a_mean():
    """Подписанный разрыв двух чисел материала допустим, среднее — нет"""
    blob = "МЭА −2.5 и ОПЕК +0.2"
    gap = (
        "Разрыв ОПЕК (+0.2 млн барр./сут) и МЭА (−2.5 млн барр./сут) "
        "на 2026 год — почти 2.7 млн барр./сут."
    )
    assert harness.decimal_from_pair(gap, blob, "2.7")
    assert not harness.decimal_from_pair("ОПЕК +0.2 и МЭА −2.5, итог 2.7", blob, "2.7")
    assert not harness.decimal_from_pair(
        "рост 0.38 и 0.2, среднее 0.29",
        "рост 0.38 и 0.2",
        "0.29",
    )
    assert harness.decimal_from_pair("рост 0.38 и 0.2, минус 0.18", "рост 0.38 и 0.2", "0.18")
    assert not decimal_in(blob, "2.7")


def test_fragment_numbers_allow_the_scenario_09_date_and_gap():
    """Сценарий 9 не считает чужими дату без года и подписанный разрыв"""
    answer = (
        "OPEC MOMR, октябрь 2026, стр. 42. "
        "Rigzone 30.11 и 01.12.2026. "
        "Разрыв ОПЕК (+0.2 млн барр./сут) и МЭА (−2.5 млн барр./сут) "
        "на 2026 год — почти 2.7 млн барр./сут."
    )
    content = json.dumps({"fragments": [{"text": "рост 0.2. МЭА −2.5", "page": 42}]})
    turn = Turn(
        answer=answer,
        trace=[
            {"kind": "call", "name": "search_documents"},
            {"kind": "result", "content": content},
        ],
    )
    report = harness.Report.__new__(harness.Report)
    report.checks = []
    report.logger = type("Log", (), {"info": lambda *_args, **_kwargs: None})()
    require_fragment_numbers(report, turn)
    assert report.checks[0].ok

    turn.answer += " Отдельно цена 99.9."
    report.checks.clear()
    require_fragment_numbers(report, turn)
    assert not report.checks[0].ok
    assert "99.9" in report.checks[0].detail
    assert "30.11" not in report.checks[0].detail
    assert "2.7" not in report.checks[0].detail


def test_empty_answer_does_not_call_the_judge(monkeypatch):
    """Пустой ответ не отправляется судье"""

    def explode(*_args, **_kwargs):
        raise AssertionError("судья не должен вызываться")

    monkeypatch.setattr(harness, "judge", explode)
    report = harness.Report.__new__(harness.Report)
    report.checks = []
    report.logger = type("Log", (), {"info": lambda *_args, **_kwargs: None})()
    report.sense(Turn(answer=""), "критерий", "что-то сказано")
    assert report.checks[0].ok is False
    assert "судья не вызывался" in report.checks[0].detail
