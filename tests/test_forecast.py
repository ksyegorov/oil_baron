"""Ряды и прогноз. Снимки EIA читаются с диска, свои файлы пишутся во временный каталог."""

import json
import socket
from datetime import date

import pytest

from backend import forecast


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Каталоги, куда прогноз пишет. Готовые снимки EIA остаются на месте."""
    monkeypatch.setattr(forecast, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(forecast, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(forecast, "TRAINED_DIR", tmp_path / "trained")
    monkeypatch.setattr(forecast, "CACHE_DIR", tmp_path / "cache")
    for folder in (forecast.UPLOADS_DIR, forecast.TRAINED_DIR, forecast.CACHE_DIR):
        folder.mkdir()
    return tmp_path


def csv_months(count=40, start_year=2018):
    lines = ["date,price"]
    year, month = start_year, 1
    for index in range(count):
        lines.append(f"{year:04d}-{month:02d}-01,{50 + index}")
        month += 1
        if month == 13:
            month = 1
            year += 1
    return ("\n".join(lines) + "\n").encode()


def test_builtin_series_are_readable_and_not_deletable():
    """Готовые ряды читаются и не удаляются"""
    listing = forecast.dataset_listing()
    assert "brent-spot" in listing
    assert "wti-spot" in listing
    window = forecast.read_series(["brent-spot", "wti-spot"], 12)
    assert window["last_months"] == 12
    assert len(window["series"]) == 2
    assert len(window["series"][0]["points"]) == 12
    assert "error" in forecast.read_series([], 12)
    assert "error" in forecast.read_series(["нет-такого"], 12)
    with pytest.raises(ValueError, match="не удаляется"):
        forecast.delete_datasets(["brent-spot"])


def test_csv_row_is_the_editor_line_of_the_month():
    """Номер строки CSV — строка файла, заголовок считается"""
    filename, first = forecast.csv_row("brent-spot", "1987-05")
    assert filename == "brent-spot.csv"
    assert first == 2
    same, later = forecast.csv_row("brent-spot", "2026-10")
    assert same == filename
    assert later is not None and later > first
    missing_name, missing = forecast.csv_row("brent-spot", "1900-01")
    assert missing_name == filename
    assert missing is None


def test_chart_can_take_points_from_the_saved_csv():
    """График берёт точки из сохранённого CSV"""
    arguments = {
        "title": "Спот",
        "series": [{"name": "Brent", "dataset_id": "brent-spot", "last_months": 6}],
    }
    filled, windows = forecast.attach_chart_series(arguments)
    assert filled["unit"]
    assert len(filled["series"][0]["points"]) == 6
    assert windows[0]["id"] == "brent-spot"
    same, none = forecast.attach_chart_series({"series": [{"name": "A", "points": [{"x": "a", "y": 1}]}]})
    assert none == []
    assert same["series"][0]["points"][0]["y"] == 1


def test_preview_guesses_date_and_value_columns():
    """В CSV угадываются колонки даты и числа"""
    preview = forecast.preview_csv(b"day,close\n2024-01-01,80\n2024-02-01,81\n")
    assert preview["columns"] == ["day", "close"]
    assert preview["date_index"] == 0
    assert preview["value_index"] == 1


def _load_request_ids() -> list[str]:
    tool = forecast.request_model_load_tool(forecast.unloaded_models())
    return tool["function"]["parameters"]["properties"]["model_id"]["enum"]


def test_tool_lists_loaded_models_apart_from_waiting_ones(sandbox):
    """Описание прогноза разделяет загруженные и выключенные модели"""
    forecast.write_state({"loaded": []})
    text = forecast.forecast_tool()["function"]["description"]
    assert "Загруженных моделей нет" in text
    assert "brent-arima" in text
    assert "brent-balance" in text
    assert "request_model_load" in text
    assert "всё равно вызови" not in text
    enum = _load_request_ids()
    assert "brent-arima" in enum
    assert "brent-balance" in enum

    forecast.write_state({"loaded": ["brent-arima"]})
    text = forecast.forecast_tool()["function"]["description"]
    loaded_part, _, waiting_part = text.partition("Не загружены")
    assert "brent-arima" in loaded_part
    assert "brent-arima" not in waiting_part
    enum = _load_request_ids()
    assert "brent-arima" not in enum
    assert "brent-balance" in enum

    forecast.write_state({"loaded": [card.id for card in forecast.list_models()]})
    assert forecast.unloaded_models() == []
    assert "Незагруженных моделей нет" in forecast.forecast_tool()["function"]["description"]


def test_unloaded_model_does_not_return_a_price(sandbox):
    """Незагруженная модель не отдаёт цену"""
    assert "не загружена" in forecast.forecast_price("brent-arima", 3)["error"]
    assert "нет в списке" in forecast.forecast_price("missing", 3)["error"]
    cards = forecast.list_models()
    assert any(card.id == "brent-chronos-2" and card.remote and not card.loaded for card in cards)
    assert "не загружена" in forecast.forecast_price("brent-chronos-2", 3)["error"]


def test_pretrained_models_forecast_from_saved_coefficients(sandbox):
    """Готовые модели считают прогноз по сохранённым коэффициентам"""
    forecast.load("brent-arima")
    result = forecast.forecast_price("brent-arima", 3)
    assert len(result["points"]) == 3
    for point in result["points"]:
        assert point["lower"] <= point["forecast"] <= point["upper"]
    shock = forecast.forecast_price("brent-arima", 3, 1)
    assert "не принимает изменение добычи" in shock["error"]

    forecast.load("brent-ets")
    ets = forecast.forecast_price("brent-ets", 2)
    assert len(ets["points"]) == 2

    forecast.load("brent-balance")
    balance = forecast.forecast_price("brent-balance", 3, -1)
    assert balance["points"]
    assert "error" not in balance
    forecast.unload("brent-arima")
    assert "не загружена" in forecast.forecast_price("brent-arima", 3)["error"]


def test_uploaded_series_can_be_trained_and_checked_at_a_cutoff(sandbox):
    """Свой ряд обучается и проверяется на дату отсечки"""
    saved = forecast.save_upload(csv_months(40, 2016), "Учебный ряд", "date", "price")
    card = forecast.train(saved["id"], "ets", "Сглаживание учебное")
    assert card.loaded is False
    forecast.load(card.id)
    result = forecast.forecast_price(card.id, 2, until=date(2019, 6, 15))
    assert "error" not in result
    assert result["points"]
    assert result["knowledge_date"] <= "2019-06-15"
    with pytest.raises(ValueError, match="Предобученную"):
        forecast.delete_trained(["brent-arima"])
    forecast.delete_trained([card.id])
    assert "нет в списке" in forecast.forecast_price(card.id, 2)["error"]


def test_private_urls_are_refused_and_a_csv_link_is_clipped(sandbox, monkeypatch):
    """Внутренний адрес запрещён, CSV по ссылке обрезается по отсечке"""
    with pytest.raises(ValueError, match="http"):
        forecast._fetch_url_allowed("file:///etc/passwd")

    def local(*_args, **_kwargs):
        return [(2, 1, 6, "", ("127.0.0.1", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", local)
    with pytest.raises(ValueError, match="внутренн"):
        forecast._fetch_url_allowed("https://example.com/oil.csv")

    def public(*_args, **_kwargs):
        return [(2, 1, 6, "", ("8.8.8.8", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", public)
    forecast._fetch_url_allowed("https://example.com/oil.csv")

    monkeypatch.setattr(forecast, "_download_limited", lambda url: csv_months(48, 2020))
    fetched = forecast.agent_fetch_dataset(
        "csv_url",
        "https://example.com/oil.csv",
        "Ряд агента",
        "USD/барр",
        date(2023, 1, 15),
    )
    assert fetched["end"].startswith("2022-12")
    assert fetched["dataset_id"].startswith("agent-")
    assert "не поддерживается" in forecast.agent_fetch_dataset("telegram", "x", "", "", date(2024, 1, 1))["error"]
    assert forecast.agent_fetch_dataset("eia", "", "", "", date(2024, 1, 1))["error"]


def test_series_window_stops_at_the_cutoff(sandbox):
    """Снимок новее отсечки закрывает ряд, более ранний обрезается по закрытому месяцу"""
    blocked = forecast.read_series(["brent-spot"], 3, until=date(2016, 6, 15))
    assert "закрыт" in blocked["error"]
    assert "2026-12-01" in blocked["error"]
    assert "дважды" in forecast.read_series(["brent-spot", "brent-spot"], 3)["error"]
    assert "не больше" in forecast.read_series(["brent-spot"] * 5, 3)["error"]
    assert "целым числом" in forecast.read_series(["brent-spot"], True)["error"]

    saved = forecast.save_upload(csv_months(12, 2018), "Учебный", "date", "price")
    meta_path = forecast.UPLOADS_DIR / f"{saved['id']}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["as_of"] = "2018-07-31"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    window = forecast.read_series([saved["id"]], 3, until=date(2018, 8, 15))
    assert window["series"][0]["end"] == "2018-07"
    assert [point["x"] for point in window["series"][0]["points"]] == ["2018-05", "2018-06", "2018-07"]

    filled, windows = forecast.attach_chart_series(
        {
            "title": "Спот",
            "series": [{"name": "Учебный", "dataset_id": saved["id"], "last_months": 6}],
        },
        until=date(2018, 8, 15),
    )
    assert windows[0]["end"] == "2018-07"
    assert all(point["x"] <= "2018-07" for point in filled["series"][0]["points"])

    chart = forecast.attach_chart_series(
        {
            "title": "Спот",
            "series": [{"name": "Brent", "dataset_id": "brent-spot", "last_months": 6}],
        },
        until=date(2016, 6, 15),
    )[0]
    assert "закрыт" in chart["error"]

    meta.pop("as_of")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert "as_of" in forecast.read_series([saved["id"]], 3, until=date(2019, 1, 15))["error"]
    meta["as_of"] = "2018-01-01"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert "пуст" in forecast.read_series([saved["id"]], 3, until=date(2018, 1, 15))["error"]


def test_loaded_models_are_refit_before_the_cutoff(sandbox):
    """Загруженная модель на отсечке считается заново, по обрезанному ряду"""
    forecast.load("brent-arima")
    assert "Горизонт" in forecast.forecast_price("brent-arima", 0)["error"]
    assert "Горизонт" in forecast.forecast_price("brent-arima", 19)["error"]
    result = forecast.forecast_price("brent-arima", 3, until=date(2016, 6, 15))
    assert "error" not in result
    assert result["knowledge_date"] <= "2016-06-15"
    assert result["knowledge_date"] != "2026-10-31"
    assert result["last"]["date"] <= "2016-05"
    assert len(result["points"]) == 3
    for point in result["points"]:
        assert point["lower"] <= point["forecast"] <= point["upper"]

    forecast.load("brent-balance")
    omitted = forecast.forecast_price("brent-balance", 2)
    assert "не передано" in omitted["interpretation"]
    assert omitted["supply_change_mbd"] is None
    assert "больше" in forecast.forecast_price("brent-balance", 2, 16)["error"]
    shocked = forecast.forecast_price("brent-balance", 2, -1, until=date(2016, 6, 15))
    assert "error" not in shocked
    assert shocked["knowledge_date"] <= "2016-06-15"
    assert shocked["last"]["date"] <= "2016-05"
    assert "Задан шок" in shocked["interpretation"]


def test_short_series_cannot_be_trained_and_a_used_series_stays(sandbox):
    """Короткий ряд не обучается, занятый ряд не удаляется"""
    short = forecast.save_upload(csv_months(10, 2018), "Короткий", "date", "price")
    with pytest.raises(ValueError, match="36"):
        forecast.train(short["id"], "ets", "Короткий")
    with pytest.raises(ValueError, match="ARIMA"):
        forecast.train(short["id"], "regression", "Чужой метод")

    saved = forecast.save_upload(csv_months(40, 2016), "Занятый ряд", "date", "price")
    card = forecast.train(saved["id"], "ets", "На занятом ряде")
    with pytest.raises(ValueError, match="Сначала удалите"):
        forecast.delete_datasets([saved["id"]])
    forecast.delete_trained([card.id])
    forecast.delete_datasets([saved["id"]])
    assert "нет" in forecast.read_series([saved["id"]], 3)["error"]


def test_uploaded_series_can_be_trained_as_arima(sandbox):
    """Свой ряд обучается как ARIMA"""
    saved = forecast.save_upload(csv_months(40, 2016), "Ряд ARIMA", "date", "price")
    card = forecast.train(saved["id"], "arima", "ARIMA учебная")
    assert card.method == "arima"
    assert card.loaded is False
    forecast.load(card.id)
    result = forecast.forecast_price(card.id, 2)
    assert "error" not in result
    assert len(result["points"]) == 2
