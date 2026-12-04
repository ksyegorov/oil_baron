"""Проверка чисел по тегам. Живую модель эти тесты не вызывают."""

import json

from backend import claims


def _doc(text: str, page: int = 12, doc_id: str = "opec-momr-2026-10") -> dict:
    return {
        "kind": "result",
        "content": json.dumps(
            {
                "fragments": [
                    {
                        "document_id": doc_id,
                        "title": "OPEC MOMR — октябрь 2026",
                        "filename": "OPEC_MOMR.pdf",
                        "page": page,
                        "source_url": "https://www.opec.org/momr",
                        "text": text,
                    }
                ]
            }
        ),
    }


def _news(summary: str, link: str = "https://www.reuters.com/brent") -> dict:
    return {
        "kind": "result",
        "content": json.dumps(
            {
                "items": [
                    {
                        "source": "Reuters",
                        "title": "Brent",
                        "link": link,
                        "published": "2026-12-01 12:00 UTC",
                        "summary": summary,
                    }
                ]
            }
        ),
    }


def test_date_tag_is_a_calendar_value_and_not_a_price():
    """Год, месяц и день принимаются, кривая дата и голое число — нет"""
    ok = claims.audit("Спрос на <date>2026</date> и <date>2026-10</date>, поставка <date>2026-10-15</date>.")
    assert ok.ok
    bad = claims.audit("<date>2026-13</date> и <date>01.12.2026</date>")
    assert [issue.reason for issue in bad.issues] == ["это не дата", "это не дата"]
    bare = claims.audit("Rigzone <date>2026-12-01</date> и цена 30.11")
    assert bare.issues[0].token == "30.11"
    assert bare.issues[0].reason == "число вне тега"


def test_fact_must_cite_the_fragment_that_holds_the_number():
    """Факт сходится с текстом своей страницы, чужая страница и хвост тысяч — отдельно"""
    trace = [_doc("не-ОЭСР +390 тыс. барр./сут, спрос 106.80")]
    answer = '<fact ref="doc:opec-momr-2026-10:12">0.39</fact> и <fact ref="doc:opec-momr-2026-10:12">106.8</fact>'
    assert claims.audit(answer, trace=trace).ok
    other_page = '<fact ref="doc:opec-momr-2026-10:9">106.8</fact>'
    checked = claims.audit(other_page, trace=trace)
    assert checked.issues[0].reason == "нет такого фрагмента"
    missing = '<fact ref="doc:opec-momr-2026-10:12">99.9</fact>'
    assert "нет" in claims.audit(missing, trace=trace).issues[0].reason


def test_news_link_is_exact_and_series_month_is_the_point():
    """Новость сходится только со своей ссылкой, ряд — только со своим месяцем"""
    link = "https://www.reuters.com/brent"
    news = claims.audit(
        f'<fact ref="news:{link}">82.4</fact>',
        trace=[_news("Brent 82.4")],
    )
    assert news.ok
    wrong = claims.audit(
        '<fact ref="news:https://www.reuters.com/other">82.4</fact>',
        trace=[_news("Brent 82.4")],
    )
    assert wrong.issues[0].reason == "нет новости с этой ссылкой"
    series = {
        "kind": "result",
        "content": json.dumps(
            {
                "series": [
                    {
                        "id": "brent-spot",
                        "title": "Brent",
                        "source": "EIA",
                        "points": [
                            {"x": "2026-09", "y": 70.0},
                            {"x": "2026-10", "y": 80.1},
                        ],
                    }
                ]
            }
        ),
    }
    assert claims.audit('<fact ref="series:brent-spot:2026-10">80.1</fact>', trace=[series]).ok
    september = claims.audit('<fact ref="series:brent-spot:2026-09">80.1</fact>', trace=[series])
    assert september.issues[0].reason == "в этой точке ряда другого числа"


def test_forecast_accepts_a_band_and_the_interval_percent():
    """Прогноз отдаёт точку, границы и процент интервала только своей модели"""
    payload = {
        "kind": "result",
        "content": json.dumps(
            {
                "model_id": "brent-arima",
                "title": "Brent, ARIMA",
                "source": "EIA",
                "interval": "95%",
                "last": {"date": "2026-10", "price": 80.1},
                "points": [
                    {"date": "2026-11", "forecast": 81.0, "lower": 70.0, "upper": 90.0}
                ],
            }
        ),
    }
    answer = (
        '<fact ref="forecast:brent-arima">81.0</fact> '
        '<fact ref="forecast:brent-arima">70</fact> '
        '<fact ref="forecast:brent-arima">95</fact>'
    )
    assert claims.audit(answer, trace=[payload]).ok
    other = claims.audit('<fact ref="forecast:brent-ets">81.0</fact>', trace=[payload])
    assert other.issues[0].reason == "нет такого прогноза"


def test_user_fact_and_calc_need_the_question_and_prior_facts():
    """Расчёт собирается из фактов вопроса и материала, свободное число не проходит"""
    trace = [_doc("ОПЕК 106.8, МЭА 105.6")]
    answer = (
        '<fact ref="doc:opec-momr-2026-10:12">106.8</fact> и '
        '<fact ref="doc:opec-momr-2026-10:12">105.6</fact>. '
        '<calc expr="106.8 - 105.6">1.2</calc> '
        '<calc expr="(106.8 + 105.6) / 2">106.2</calc>'
    )
    assert claims.audit(answer, trace=trace).ok
    free = '<fact ref="user">3</fact> <calc expr="106.8 - 1000">-893.2</calc>'
    checked = claims.audit(free, trace=trace, user_text="сокращение на 3 млн")
    assert checked.issues[0].reason == "в формуле есть число, которого нет среди фактов"
    assert claims.audit('<fact ref="user">3</fact>', user_text="на 3 месяца").ok
    mismatch = (
        '<fact ref="doc:opec-momr-2026-10:12">106.8</fact> '
        '<fact ref="doc:opec-momr-2026-10:12">105.6</fact> '
        '<calc expr="106.8 - 105.6">9</calc>'
    )
    assert claims.audit(mismatch, trace=trace).issues[0].reason == "формула не сходится"


def test_render_shows_the_date_the_source_and_the_formula():
    """На экране дата словами, у факта источник, у расчёта формула и входы"""
    trace = [_doc("спрос 106.8 и 105.6"), _news("Brent 82.4")]
    text = (
        "В <date>2026-10</date> "
        '<fact ref="doc:opec-momr-2026-10:12">106.8</fact> и '
        '<fact ref="doc:opec-momr-2026-10:12">105.6</fact>. '
        '<fact ref="news:https://www.reuters.com/brent">82.4</fact> '
        '<calc expr="106.8 - 105.6">1.2</calc>'
    )
    shown = claims.visible(text, trace=trace)
    assert "<fact" not in shown
    assert "<date" not in shown
    assert "октябрь 2026" in shown
    file_mark = '<span class="src-file" title="OPEC_MOMR.pdf, стр. 12">&#42;</span>'
    assert file_mark in shown
    assert "https://www.opec.org/momr" not in shown
    news_mark = (
        '<a class="src-link" href="https://www.reuters.com/brent" '
        'title="https://www.reuters.com/brent">&#42;</a>'
    )
    assert f"82.4 ({news_mark})" in shown
    assert "Reuters" not in shown
    assert "декабря" not in shown
    assert "**1.2** = 106.8 - 105.6" in shown
    assert f"106.8 — {file_mark}" in shown
    assert f"105.6 — {file_mark}" in shown


def test_news_tag_is_a_link_to_the_item_and_hides_digits_in_the_address():
    """Адрес новости становится знаком «*», цифры в пути не проверяются как данные"""
    link = "https://oilprice.com/news/2026-11-13/item-37"
    trace = [_news("квота 37.72", link=link)]
    text = f"Материал <news>{link}</news>."
    assert claims.audit(text, trace=trace).ok
    assert claims.visible(text, trace=trace) == (
        "Материал "
        '<a class="src-link" href="https://oilprice.com/news/2026-11-13/item-37" '
        'title="https://oilprice.com/news/2026-11-13/item-37">&#42;</a>.'
    )
    foreign = claims.audit("<news>https://example.com/other</news>", trace=trace)
    assert foreign.issues[0].reason == "нет новости с этой ссылкой"
    empty = claims.audit("<news> </news>", trace=trace)
    assert empty.issues[0].reason == "в теге нет адреса"
    assert claims.hold_partial("смотри <news>https://x")[0] == "смотри "
    paren = "https://en.wikipedia.org/wiki/Brent_(crude)"
    titled = [_news("Brent 82.4", link=paren)]
    shown = claims.visible(f"<news>{paren}</news>", trace=titled)
    assert shown == (
        '<a class="src-link" href="https://en.wikipedia.org/wiki/Brent_(crude)" '
        'title="https://en.wikipedia.org/wiki/Brent_(crude)">&#42;</a>'
    )
    quoted = "https://example.com/a?b=1&c=2"
    marked = claims.visible(f"<news>{quoted}</news>", trace=[_news("Brent 82.4", link=quoted)])
    assert 'href="https://example.com/a?b=1&amp;c=2"' in marked
    assert 'title="https://example.com/a?b=1&amp;c=2"' in marked


def test_item_tag_numbers_a_list_and_does_not_carry_a_price():
    """Пункты 1, 2, 3 проходят, цена и сбой порядка — нет, в формулу номер не входит"""
    text = (
        "<item>1</item>. Rigzone, <date>2026-12-03</date>\n\n"
        "<item>2</item>. Hellenic, <date>2026-12-01</date>\n\n"
        "<item>3</item>. Financial Times, <date>2026-11-25</date>"
    )
    assert claims.audit(text).ok
    shown = claims.visible(text)
    assert "<item" not in shown
    assert shown.startswith("1. Rigzone, 3 декабря 2026")
    assert "\n\n2. Hellenic, 1 декабря 2026" in shown
    assert "\n\n3. Financial Times, 25 ноября 2026" in shown
    restarted = "<item>1</item>. А\n<item>2</item>. Б\n\n<item>1</item>. В"
    assert claims.audit(restarted).ok
    skipped = claims.audit("<item>1</item>\n<item>3</item>")
    assert skipped.issues[0].reason == "номер пункта не по порядку"
    price = claims.audit("<item>82.4</item>")
    assert price.issues[0].reason == "это не номер пункта"
    lone = claims.audit("<item>80</item>")
    assert lone.issues[0].reason == "номер пункта не по порядку"
    bare = claims.audit("1. Rigzone")
    assert bare.issues[0].token == "1"
    assert bare.issues[0].reason == "число вне тега"
    formula = claims.audit('<item>1</item> <calc expr="1">1</calc>')
    assert formula.issues[0].reason == "в формуле есть число, которого нет среди фактов"
    assert claims.hold_partial("список <item>2")[0] == "список "


def test_streaming_hides_an_unclosed_tag_and_a_bare_number_is_marked():
    """Незакрытый тег не мелькает, голое число красится и остаётся в шаге"""
    assert claims.hold_partial("цена <fact ref=\"user\">80")[0] == "цена "
    assert claims.visible("готово <date>2026</date>", partial=True) == "готово 2026"
    checked = claims.audit("Цена 80.")
    assert checked.issues[0].token == "80"
    shown = claims.visible("Цена 80 и ещё 12.")
    assert shown == (
        'Цена <span class="unconfirmed">80</span> и ещё <span class="unconfirmed">12</span>.'
    )
    assert "не подтверждено" not in shown
    kept = claims.visible('<fact ref="user">30</fact> дней', user_text="за 30 дней")
    assert "unconfirmed" not in kept
    assert "30" in kept
    step = claims.as_step(checked, "Цена 80.")
    assert step["kind"] == "audit"
    assert step["ok"] is False
    assert step["issues"][0]["token"] == "80"
    clean = claims.as_step(claims.audit("Без цифр."), "Без цифр.")
    assert clean["ok"] is True
    assert "нет чисел" in clean["text"]


def test_file_mark_names_the_page_or_the_csv_line_and_does_not_link(monkeypatch):
    """Знак файла показывает страницу или строку CSV и не открывается"""
    doc = claims.visible(
        '<fact ref="doc:opec-momr-2026-10:12">106.8</fact>',
        trace=[_doc("спрос 106.8")],
    )
    assert 'title="OPEC_MOMR.pdf, стр. 12"' in doc
    assert "<a " not in doc
    monkeypatch.setattr(claims, "_csv_row", lambda dataset_id, month: ("brent-spot.csv", 475))
    series = {
        "kind": "result",
        "content": json.dumps(
            {
                "series": [
                    {
                        "id": "brent-spot",
                        "title": "Brent",
                        "source": "EIA",
                        "points": [{"x": "2026-10", "y": 80.1}],
                    }
                ]
            }
        ),
    }
    row = claims.visible('<fact ref="series:brent-spot:2026-10">80.1</fact>', trace=[series])
    assert '<span class="src-file" title="brent-spot.csv, строка 475">&#42;</span>' in row
    assert "<a " not in row
    monkeypatch.setattr(claims, "_csv_row", lambda dataset_id, month: ("", None))
    fallback = claims.visible('<fact ref="series:brent-spot:2026-10">80.1</fact>', trace=[series])
    assert 'title="Brent"' in fallback
    bare = claims.visible('смотри <img src=x onerror="alert(1)"> и <date>2026</date>')
    assert "<img" not in bare
    assert "&lt;img" in bare
    assert "2026" in bare


def test_question_of_skips_the_graph_prompt():
    """Служебная просьба переписать не считается репликой с числом"""
    messages = [
        {"role": "user", "content": "на 3 месяца"},
        {"role": "user", "content": "Проверка цифр:\n- 80: число вне тега"},
    ]
    assert claims.question_of(messages) == "на 3 месяца"
