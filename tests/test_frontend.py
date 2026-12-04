"""Функции экрана, которые готовят текст до виджета Streamlit."""

import pandas as pd

from backend import documents, news


def test_trace_label_and_json(ui):
    """Подпись хода работы и JSON готовятся до виджета"""
    assert ui.trace_label([]) == "Ход работы"
    assert "вызовов: 1" in ui.trace_label([{"kind": "call"}])
    assert "рассуждение" in ui.trace_label([{"kind": "reasoning", "text": "думаю"}])
    failed = [{"kind": "note", "title": "Ошибка", "text": "нет сети"}]
    assert ui.trace_label(failed) == "Ход работы · ошибка"
    assert ui.trace_opened(failed)
    assert not ui.trace_opened([{"kind": "call"}])
    assert ui.trace_opened([{"kind": "call"}], debug=True)
    assert "а" in ui.pretty_json('{"а": 1}')
    assert ui.pretty_json("не json") == "не json"
    assert ui.arguments_broken("{")
    assert not ui.arguments_broken("{}")
    assert "`brent`" == ui.inline_code("brent")
    stopped = [{"kind": "note", "title": "Остановлено", "text": "Ход остановлен."}]
    assert ui.trace_opened(stopped)
    assert ui.trace_label(stopped) == "Ход работы · остановлен"
    clarified = [{"kind": "note", "title": "Уточнение", "text": "только Brent"}]
    assert "уточнение" in ui.trace_label(clarified)


def test_fold_events_keeps_a_partial_answer(ui):
    """Живой ход склеивает токены, а пустой обрыв получает короткую реплику"""
    folded = ui.fold_events(
        [
            ui.ReasoningChunk("дум"),
            ui.ReasoningChunk("аю"),
            "Цена ",
            {"kind": "reset_answer"},
            {"kind": "note", "title": "Остановлено", "text": "Ход остановлен."},
        ]
    )
    assert folded.revising
    assert folded.answer == ""
    assert folded.trace[0] == {"kind": "reasoning", "text": "думаю"}
    assert folded.trace[-1]["title"] == "Остановлено"
    saved = ui.saved_reply(folded, "")
    assert saved is not None
    assert saved["content"] == "Остановлено."
    assert saved["trace"][-1]["title"] == "Остановлено"

    kept = ui.fold_events(["42", ui.ReasoningChunk("хвост")])
    assert kept.answer == "42"
    assert kept.trace[-1]["text"] == "хвост"
    assert ui.saved_reply(kept, "только Brent")["content"] == "42"

    paused = ui.saved_reply(ui.fold_events([]), "только Brent")
    assert paused is not None
    assert paused["content"] == "Ход прерван, чтобы учесть уточнение."
    failed = ui.fold_events(["кусок"], error="нет сети")
    assert failed.answer == "кусок"
    assert failed.trace[-1] == {"kind": "note", "title": "Ошибка", "text": "нет сети"}


def test_legacy_search_lines_move_into_the_trace(ui):
    """Старые строки поиска переезжают в ход работы"""
    content = "_Поиск в источниках за 7 дн.: ОПЕК_\n\nСама цена."
    steps, rest = ui.legacy_trace(content)
    assert steps[0]["query"] == "ОПЕК"
    assert steps[0]["days"] == 7
    assert rest == "Сама цена."
    assert ui.parse_legacy_search("обычная строка") is None
    assert ui.legacy_trace("без поиска") == ([], "без поиска")


def test_message_charts_and_links(ui):
    """График и ссылка собираются из сообщения"""
    steps = [{"kind": "result", "chart": {"title": "Brent"}}, {"kind": "note"}]
    assert ui.message_charts(steps) == [{"title": "Brent"}]
    assert ui.md_link("a [b]", "https://example.com") == "[a 〔b〕](https://example.com)"
    assert ui.message_avatar("user").endswith("person:")
    assert "oil_barrel" in ui.message_avatar("assistant")


def test_model_need_names_the_load_button(ui):
    """Просьба загрузить модель называет вкладку и кнопку"""
    title, expanded, lines = ui.need_block(
        [{"kind": "model", "what": "brent-arima — Brent, ARIMA", "why": "путь на 3 месяца"}]
    )
    assert title == "Нужно загрузить модель"
    assert expanded is True
    assert "Загрузить" in lines[0]
    assert "brent-arima" in lines[0]
    other, folded, _lines = ui.need_block([{"kind": "data", "what": "ряд", "why": "нет файла"}])
    assert other == "Агенту не хватает"
    assert folded is False


def test_forecast_chip_counts_loaded_models(ui):
    """Метка прогноза считает загруженные модели"""
    assert ui.forecast_chip([])[0] == "Прогноз выключен"
    assert ui.forecast_chip(["Brent, ARIMA"])[0] == "Прогноз: Brent, ARIMA"
    label, hint = ui.forecast_chip(["Brent, ARIMA", "WTI, ARIMA"])
    assert "ещё 1" in label
    assert "WTI" in hint


def test_sources_from_table_reports_a_url_without_a_scheme(ui):
    """Строка без схемы попадает в ошибки, остальные сохраняются"""
    origin = news.Source("EIA", "https://www.eia.gov", "https://www.eia.gov/rss", True)
    table = pd.concat(
        [
            ui.sources_table([origin]),
            pd.DataFrame(
                [
                    {"name": " ", "url": "", "feed_url": "", "enabled": True},
                    {"name": "Без схемы", "url": "oilprice.com", "feed_url": "", "enabled": True},
                ]
            ),
        ],
        ignore_index=True,
    )
    sources, errors = ui.sources_from_table(table, [origin])
    assert errors and "http://" in errors[0]
    assert len(errors) == 1
    assert [item.url for item in sources] == [origin.url]


def test_tables_roundtrip_sources_and_documents(ui):
    """Таблицы источников и отчётов собираются из записей"""
    origin = news.Source("EIA", "https://www.eia.gov", "https://www.eia.gov/rss", True)
    table = ui.sources_table([origin])
    sources, errors = ui.sources_from_table(table, [origin])
    assert errors == []
    assert sources[0].url == origin.url
    assert sources[0].feed_url == origin.feed_url

    document = documents.Document("id", "MOMR", "momr.pdf", True, 3, "2024-01-01", "", "2024-10-01")
    frame = ui.documents_table([document])
    assert list(frame.columns) == ["title", "filename", "pages", "published", "enabled"]
    assert frame.iloc[0]["filename"] == "momr.pdf"
    assert isinstance(table, pd.DataFrame)
