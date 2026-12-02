"""Служебные теги вызова не должны попадать в текст ответа."""

from backend import tool_markup

INVOKE = (
    '<｜DSML｜invoke name="search_news">'
    '<｜DSML｜parameter name="query" string="true">ОПЕК квоты</｜DSML｜parameter>'
    '<｜DSML｜parameter name="days" string="false">7</｜DSML｜parameter>'
    "</｜DSML｜invoke>"
)
BLOCK = f"<｜DSML｜tool_calls>{INVOKE}</｜DSML｜tool_calls>"


def test_parse_calls_keeps_strings_and_numbers():
    """Разбор тега сохраняет строку и число"""
    calls = tool_markup.parse_calls(BLOCK)
    assert len(calls) == 1
    assert calls[0]["name"] == "search_news"
    assert calls[0]["arguments"] == '{"query": "ОПЕК квоты", "days": 7}'
    assert calls[0]["id"].startswith("dsml_")


def test_strip_markup_leaves_ordinary_brackets():
    """Обычные угловые скобки в тексте не трогаются"""
    text = f"До вызова. {BLOCK} После. Цена < 90."
    assert tool_markup.strip_markup(text) == "До вызова.  После. Цена < 90."


def test_answer_text_keeps_prose_and_explains_a_bare_call():
    """Проза остаётся, голый вызов заменяется пояснением"""
    assert tool_markup.answer_text("Обычный ответ") == "Обычный ответ"
    cleaned = tool_markup.answer_text(f"Сначала вывод.\n{BLOCK}")
    assert cleaned == "Сначала вывод."
    assert "DSML" not in cleaned
    assert tool_markup.answer_text(BLOCK) == tool_markup.LEAKED_NOTE


def test_stream_hides_a_tag_until_it_closes():
    """Незакрытый тег не показывается, пока не дописан"""
    stream = tool_markup.Stream()
    assert stream.feed("Нефть ") == "Нефть "
    # Хвост ещё может оказаться началом тега, его рано показывать.
    assert stream.feed("<｜") == ""
    assert stream.feed("DSML｜tool_calls>") == ""
    assert stream.feed(INVOKE + "</｜DSML｜tool_calls> Готово") == " Готово"
    assert stream.calls[0]["name"] == "search_news"
    assert stream.finish() == ""


def test_stream_finish_collects_a_call_without_wrapper():
    """Вызов без обёртки забирается в конце потока"""
    stream = tool_markup.Stream()
    assert stream.feed("Отчёт. " + INVOKE) == "Отчёт. "
    assert stream.finish() == ""
    assert stream.calls[0]["name"] == "search_news"
