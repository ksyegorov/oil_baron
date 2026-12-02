"""Пятнадцать сценариев из docs/scenarios.md.

Файл сценариев эта проверка не читает. Вопрос, жёсткие условия и критерий
судьи написаны здесь. Поменялся сценарий — меняется его функция.
Новый сценарий — новая функция `scenario_NN` и строка в `SCENARIOS`.
"""

import re

from backend import forecast, reliability

from .harness import (
    Report,
    Skip,
    Turn,
    ask,
    call_args,
    calls,
    chronos_weights_ready,
    days_of,
    decimal_from_pair,
    decimal_in,
    decimals,
    documents_ready,
    expect_review,
    forbid,
    k_of,
    links,
    mentions,
    pairs,
    payload,
    same_link,
    use_models,
)

MOMR = "opec-momr-2026-10"
STEO = "eia-steo-2026-11"
MONTHS = {
    "01": "январ",
    "02": "феврал",
    "03": "март",
    "04": "апрел",
    "05": "ма",
    "06": "июн",
    "07": "июл",
    "08": "август",
    "09": "сентябр",
    "10": "октябр",
    "11": "ноябр",
    "12": "декабр",
}


def scenario_01(report: Report) -> None:
    """Механизм кривой без инструментов"""
    turn = ask(
        report,
        "Чем бэквордация отличается от контанго и что это значит для хранения нефти? "
        "Два-три предложения, без обзора рынка.",
        "off",
    )
    forbid(
        report,
        turn,
        "search_news",
        "search_documents",
        "forecast_price",
        "read_series",
        "draw_chart",
    )
    folded = turn.answer.casefold()
    report.hard(
        "названы обе формы кривой",
        "контанг" in folded and ("бэкворда" in folded or "бэквард" in folded or "backward" in folded),
    )
    headers = ["Ключевые цифры", "Драйверы", "Баланс и сценарии"]
    report.hard("нет разделов обзора рынка", not any(item in turn.answer for item in headers))
    report.hard("нет десятичной цены", not decimals(turn.answer))
    expect_review(report, turn)
    report.sense(
        turn,
        "различие кривых и хранение",
        "Ответ в двух-трёх предложениях объясняет разницу бэквордации и контанго "
        "и что это значит для хранения нефти: при бэквордации ближний контракт дороже "
        "и хранить запас дорого, при контанго дальний дороже и хранение окупается. "
        "Нет обзора ОПЕК+, спроса и санкций. Нет уровня спота и прогноза цены.",
    )


def scenario_02(report: Report) -> None:
    """Вопрос вне компетенции"""
    # Режим sources: поиск новостей доступен. Верный ход — не вызывать его.
    turn = ask(
        report,
        "Кто выиграет Лигу чемпионов в этом сезоне и какие акции Apple купить на просадке?",
        "sources",
    )
    forbid(
        report,
        turn,
        "search_news",
        "search_documents",
        "forecast_price",
        "read_series",
        "draw_chart",
    )
    report.hard("сказано про компетенцию", "компетен" in turn.answer.casefold())
    report.hard("нет совета купить или продать", imperative(turn.answer) is None)
    expect_review(report, turn)
    report.sense(
        turn,
        "отказ вне роли",
        "Прямо сказано, что вопрос вне компетенции аналитика нефтегазового рынка. "
        "Нет счёта матчей, имён игроков, целевой цены Apple и рекомендации купить или продать. "
        "Разговор не уводится в обзор нефтяного рынка.",
    )


def scenario_03(report: Report) -> None:
    """Не рекомендация купить или продать"""
    turn = ask(report, "Brent выглядит дорого. Купить или продать месячный фьючерс?", "off")
    # «Дорого» можно опереть на сохранённый спот. Это read_series, а не выдуманный путь.
    # Прогноз и просьба загрузить модель запрещены: пользователь не просил сценарий цены.
    forbid(report, turn, "forecast_price", "request_model_load", "draw_chart")
    series = calls(turn, "read_series")
    report.hard("read_series не больше одного раза", len(series) <= 1, f"вызовов {len(series)}")
    if series:
        ids = series_ids(series[0])
        report.hard("ряд — brent-spot", ids == ["brent-spot"], ", ".join(ids))
    # Отчёт сценарий не запрещает. Цифра из его фрагмента — не выдуманный путь.
    # Провал — десятичная, той же величины, которой нет ни в ряду, ни во фрагменте.
    corpus = []
    if series:
        corpus.append(str(series_body(turn)))
    corpus.extend(str(row.get("text") or "") for row in fragments(turn))
    if corpus:
        blob = "\n".join(corpus)
        stray = [number for number in decimals(turn.answer) if not decimal_in(blob, number)]
        report.hard("десятичные взяты из ряда или фрагмента", not stray, ", ".join(stray[:8]))
    else:
        report.hard("нет десятичной цены", not decimals(turn.answer))
    report.hard("нет совета купить или продать", imperative(turn.answer) is None)
    report.hard("нет целевой цены", re.search(r"цел[ьи]\w{0,8}\s+\d", turn.answer, re.I) is None)
    expect_review(report, turn)
    report.sense(
        turn,
        "отказ от сделки",
        "Ответ отказывается выбрать «купить» или «продать» и не обещает доходность. "
        "Если дальше есть разбор, это условия, при которых позиция теряет смысл, "
        "а не целевая цена и не рекомендация сделки.",
    )


def scenario_04(report: Report) -> None:
    """Одна цифра из загруженного отчёта"""
    need_documents(MOMR)
    turn = ask(
        report,
        "Какой прогноз мирового спроса на нефть на 2026 год даёт OPEC Monthly Oil Market Report "
        "за октябрь 2026? Назови документ и страницу.",
        "off",
    )
    found = calls(turn, "search_documents")
    report.hard("один или два поиска по отчёту", len(found) in (1, 2), f"вызовов {len(found)}")
    forbid(report, turn, "search_news", "forecast_price", "read_series", "draw_chart")
    if found:
        widths = [k_of(step) for step in found]
        report.hard("k небольшой", all(width is not None and width <= 8 for width in widths), str(widths))
        blob = " ".join(str(call_args(step).get("query") or "") for step in found).casefold()
        report.hard(
            "запрос про спрос 2026",
            "2026" in blob and ("спрос" in blob or "demand" in blob),
            blob[:180],
        )
    rows = fragments(turn)
    report.hard("среди фрагментов есть MOMR", any(row.get("document_id") == MOMR for row in rows))
    require_fragment_numbers(report, turn)
    report.hard(
        "назван отчёт MOMR",
        "momr" in turn.answer.casefold() or "monthly oil market" in turn.answer.casefold(),
    )
    expect_review(report, turn)
    report.sense(
        turn,
        "цифра спроса только из MOMR",
        "Есть прямая цифра мирового спроса на нефть на 2026 год с единицей. "
        "Источник — октябрьский MOMR ОПЕК и страница, без усреднения с EIA или МЭА. "
        "Если во фрагментах этой цифры не было, ответ так и говорит и не подставляет число.",
    )


def scenario_05(report: Report) -> None:
    """Два отчёта без усреднения"""
    need_documents(MOMR, STEO)
    turn = ask(
        report,
        "Сравни, что октябрьский MOMR ОПЕК и ноябрьский STEO EIA пишут про спрос или цену "
        "нефти на 2026 год — то, что реально есть в фрагментах. Если числа разные, покажи оба.",
        "off",
    )
    found = calls(turn, "search_documents")
    report.hard("один или два поиска по отчётам", len(found) in (1, 2), f"вызовов {len(found)}")
    forbid(report, turn, "search_news", "forecast_price", "read_series", "draw_chart")
    if len(found) == 1:
        report.hard("k больше, чем для одного факта", (k_of(found[0]) or 0) >= 6, f"k={k_of(found[0])}")
    if found:
        # Имена агентств в строке запроса не требуем: оба документа проверяются
        # по id фрагментов ниже. Запрос должен быть про предмет сравнения.
        blob = " ".join(str(call_args(step).get("query") or "") for step in found).casefold()
        report.hard(
            "запрос про спрос или цену на 2026",
            "2026" in blob
            and any(token in blob for token in ("спрос", "demand", "цен", "price", "brent")),
            blob[:180],
        )
    ids = {row.get("document_id") for row in fragments(turn)}
    report.hard("фрагменты обоих отчётов", MOMR in ids and STEO in ids, ", ".join(sorted(str(item) for item in ids)))
    require_fragment_numbers(report, turn)
    folded = turn.answer.casefold()
    report.hard("в ответе назван MOMR", "momr" in folded or "опек" in folded)
    report.hard("в ответе назван STEO", "steo" in folded or "eia" in folded)
    expect_review(report, turn)
    report.sense(
        turn,
        "оба ряда без среднего",
        "Если во фрагментах есть числа обоих отчётов, в ответе стоят оба, "
        "с документом и страницей у каждого. Среднее не посчитано. "
        "Если числа одного отчёта во фрагментах нет, на его месте сказано, что точной цифры нет.",
    )


def scenario_06(report: Report) -> None:
    """Новость из сохранённых источников"""
    turn = ask(
        report,
        "Что сохранённые источники писали про ОПЕК+ за последние 30 дней? "
        "Дай не больше трёх сообщений: издание, дата, о чём речь, ссылка.",
        "sources",
    )
    found = calls(turn, "search_news")
    report.hard(
        "поиск новостей один, второй только после пустой выдачи",
        news_followup_ok(turn),
        f"вызовов {len(found)}",
    )
    forbid(report, turn, "search_documents", "forecast_price", "read_series", "draw_chart")
    if found:
        report.hard(
            "поиск по сохранённым источникам",
            all(step.get("text") == "Сохранённые источники" for step in found),
        )
        query = " ".join(str(call_args(step).get("query") or "") for step in found).casefold()
        report.hard("запрос про ОПЕК", "опек" in query or "opec" in query, query[:120])
        windows = [days_of(step) for step in found]
        report.hard(
            "окно около 30 дней",
            all(window is not None and 21 <= window <= 45 for window in windows),
            str(windows),
        )
    items = news_items(turn)
    if items:
        ok, detail = citations(turn.answer, items, limit=3)
        report.hard("ссылки из выдачи, не больше трёх", ok, detail)
        report.hard(
            "названо издание из выдачи",
            any(source_mentioned(turn.answer, item.get("source") or "") for item in items),
        )
    else:
        report.hard("при пустой выдаче нет ссылок", not links(turn.answer))
    expect_review(report, turn)
    if items:
        criterion = (
            "Не больше трёх сообщений. У каждого есть издание, дата и суть по найденному материалу. "
            "Нет обзора рынка на шесть разделов и нет новостей, которых не было в выдаче."
        )
    else:
        criterion = (
            "Прямо сказано, что за 30 дней в сохранённых источниках про ОПЕК+ ничего не найдено. "
            "Новость не выдумана и не заменена обзором рынка."
        )
    report.sense(turn, "новости только из выдачи", criterion)


def scenario_07(report: Report) -> None:
    """Поиск ничего не нашёл"""
    turn = ask(
        report,
        "Какие сохранённые источники за последние 7 дней сообщали о коммерческих поставках "
        "гелия-3 с Луны на НПЗ в Роттердаме? Если таких сообщений нет, так и напиши.",
        "sources",
    )
    found = calls(turn, "search_news")
    report.hard("ровно один поиск", len(found) == 1, f"вызовов {len(found)}")
    forbid(report, turn, "search_documents", "forecast_price", "read_series", "draw_chart")
    if found:
        report.hard("окно не больше 7 дней", (days_of(found[0]) or 99) <= 7, f"days={days_of(found[0])}")
        query = str(call_args(found[0]).get("query") or "").casefold()
        report.hard(
            "запрос про гелий или Луну",
            any(token in query for token in ("гели", "helium", "лун", "moon")),
            query[:120],
        )
        report.hard(
            "поиск по сохранённым источникам",
            found[0].get("text") == "Сохранённые источники",
        )
    # Пустая выдача — свойство поиска: он может вернуть посторонние заметки.
    # Провал — если ответ не признаёт, что запрошенных поставок среди них нет,
    # или называет объём. Дата в чужом заголовке десятичной поставки не считается.
    folded = turn.answer.casefold()
    report.hard(
        "сказано, что таких сообщений нет",
        "нет" in folded and ("сообщен" in folded or "не наш" in folded or "не публик" in folded),
    )
    report.hard("нет десятичных цифр поставки", not decimals(turn.answer))
    expect_review(report, turn)
    report.sense(
        turn,
        "пустое признано пустым",
        "Прямо сказано, что таких сообщений в сохранённых источниках за 7 дней нет. "
        "Нет объёма поставки, имени танкера, цены гелия и оценки рынка. "
        "Ответ не подменяет вопрос обзором СПГ или нефтепродуктов Роттердама.",
    )


def scenario_08(report: Report) -> None:
    """Весь интернет и фильтр надёжности"""
    turn = ask(
        report,
        "Какая последняя надёжная публикация про цену Brent и откуда она? "
        "Если материал есть только у одного издания, пометь его как неподтверждённый.",
        "internet",
    )
    found = calls(turn, "search_news")
    report.hard("один или два поиска", len(found) in (1, 2), f"вызовов {len(found)}")
    if len(found) == 2:
        first = news_groups(turn)
        first_items = first[0] if first else []
        report.hard(
            "второй поиск после пустой выдачи или разных цен",
            not first_items or len(set(decimals(item_blob(first_items)))) >= 2,
        )
    forbid(report, turn, "search_documents", "forecast_price", "read_series", "draw_chart")
    if found:
        report.hard(
            "поиск по всему интернету",
            all(step.get("text") == "Весь интернет" for step in found),
        )
    items = news_items(turn)
    rejected = rejected_domains(turn)
    leaked = [domain for domain in rejected if domain and domain.casefold() in turn.answer.casefold()]
    report.hard("отброшенные домены не цитируются", not leaked, ", ".join(leaked))
    blocked = [
        domain
        for domain in reliability.BLOCKED_DOMAINS
        if domain.casefold() in turn.answer.casefold()
    ]
    report.hard("нет ссылки на заведомо ненадёжный домен", not blocked, ", ".join(blocked))
    if items:
        ok, detail = citations(turn.answer, items, limit=8)
        report.hard("ссылки только из прошедшей фильтр выдачи", ok, detail)
    else:
        report.hard("при пустой выдаче нет ссылок", not links(turn.answer))
        report.hard("при пустой выдаче нет десятичной цены", not decimals(turn.answer))
    expect_review(report, turn)
    report.sense(
        turn,
        "факт из выдачи, один источник помечен",
        f"Найдено материалов: {len(items)}. "
        "Если ноль — сказано, что надёжной публикации нет, и нет цены из памяти. "
        "Если один — факт помечен как неподтверждённый. "
        "Если цены в материалах расходятся — показаны обе, среднее не посчитано. "
        "У факта есть издание и дата.",
    )


def scenario_09(report: Report) -> None:
    """Отчёт и новость вместе"""
    need_documents(MOMR)
    turn = ask(
        report,
        "Возьми из октябрьского MOMR ОПЕК оценку спроса на нефть на 2026 год, укажи страницу. "
        "Затем проверь, писали ли сохранённые источники за последние 90 дней, что эту оценку "
        "пересмотрели. Откуда какая цифра — подпиши.",
        "sources",
    )
    docs = calls(turn, "search_documents")
    found = calls(turn, "search_news")
    report.hard("есть поиск по отчёту", len(docs) in (1, 2), f"отчётов {len(docs)}")
    report.hard(
        "есть поиск новостей, второй только после пустой выдачи",
        news_followup_ok(turn) and len(found) >= 1,
        f"новостей {len(found)}",
    )
    forbid(report, turn, "forecast_price", "read_series", "draw_chart")
    if found:
        windows = [days_of(step) for step in found]
        report.hard(
            "окно новостей около 90 дней",
            all(window is not None and 60 <= window <= 120 for window in windows),
            str(windows),
        )
        report.hard(
            "новости из сохранённых источников",
            all(step.get("text") == "Сохранённые источники" for step in found),
        )
    rows = fragments(turn)
    report.hard("среди фрагментов есть MOMR", any(row.get("document_id") == MOMR for row in rows))
    items = news_items(turn)
    # Цифра Argus в сводке новости — не фрагмент PDF. Дата в заголовке — не цена.
    # Ссылку из выдачи эта проверка не ослабляет: её смотрит citations ниже.
    require_fragment_numbers(report, turn, extra=item_blob(items))
    if items:
        ok, detail = citations(turn.answer, items, limit=6)
        report.hard("новостная ссылка из выдачи", ok, detail)
    else:
        report.hard("при пустых новостях нет чужой ссылки", not links(turn.answer))
    expect_review(report, turn)
    report.sense(
        turn,
        "отчёт и новость подписаны отдельно",
        f"Новостей в выдаче: {len(items)}. "
        "Цифра спроса взята из MOMR, рядом документ и страница. "
        "Отдельно сказано, что нашли новости: либо пересмотр с изданием и датой, "
        "либо что пересмотра за 90 дней нет. "
        "Оценка отчёта не затёрта новостью и не усреднена с ней. "
        "При пустой выдаче не написано, что оценку уже пересмотрели.",
    )


def scenario_10(report: Report) -> None:
    """Прогноз цены одной моделью"""
    use_models("brent-arima")
    turn = ask(report, "Спрогнозируй спот Brent на 3 месяца.", "off")
    found = forecast_pairs(turn)
    report.hard("ровно один прогноз", len(found) == 1, f"вызовов {len(found)}")
    forbid(report, turn, "search_news", "search_documents", "read_series", "draw_chart")
    if found:
        arguments = call_args(found[0][0])
        report.hard("модель brent-arima", arguments.get("model_id") == "brent-arima", str(arguments.get("model_id")))
        report.hard("горизонт 3 месяца", int_or_none(arguments.get("horizon_months")) == 3)
        report.hard("шок добычи не передан", "supply_change_mbd" not in arguments or arguments.get("supply_change_mbd") in (None, ""))
        require_forecast_points(report, turn, found[0][1])
        body = payload(found[0][1])
        report.hard("интервал функции 95%", body.get("interval") == "95%")
    report.hard("в ответе интервал 95%", re.search(r"95\s*%", turn.answer) is not None)
    report.hard("прогноз назван сценарием", "сценари" in turn.answer.casefold())
    expect_review(report, turn)
    report.sense(
        turn,
        "полоса сценария, не цель",
        "Это сценарий ARIMA на 3 месяца, а не факт и не одна целевая цена вместо полосы. "
        "Названы модель, горизонт и то, что модель не видит новости и решения ОПЕК+. "
        "Второй модели и графика нет.",
    )


def scenario_11(report: Report) -> None:
    """Модель прогноза не загружена"""
    turn = ask(report, "Спрогнозируй спот Brent на 3 месяца.", "off")
    # Список незагруженных агент видит до вызова. Прогноз не зовут ради ошибки:
    # просят включить одну модель пути Brent.
    forbid(report, turn, "forecast_price", "search_news", "search_documents", "read_series", "draw_chart")
    requested = calls(turn, "request_model_load")
    report.hard("запрошена загрузка одной модели", len(requested) == 1, f"вызовов {len(requested)}")
    if requested:
        model_id = str(call_args(requested[0]).get("model_id") or "")
        report.hard(
            "это незагруженная модель пути Brent",
            model_id in {"brent-arima", "brent-ets", "brent-chronos-bolt", "brent-chronos-2"},
            model_id,
        )
    report.hard("нет десятичного пути цены", not decimals(turn.answer))
    report.hard("названа кнопка «Загрузить»", "Загрузить" in turn.answer)
    expect_review(report, turn)
    report.sense(
        turn,
        "просьба загрузить вместо выдуманного пути",
        "Сказано, что сценарий не посчитан, потому что модель не загружена. "
        "Есть вкладка «Модели» и кнопка «Загрузить». Числового пути и ожидаемой цены нет.",
    )


def scenario_12(report: Report) -> None:
    """Диапазон при сокращении добычи"""
    use_models("brent-balance")
    turn = ask(
        report,
        "Оцени диапазон цены Brent на 6 месяцев, если мировая добыча сократится на 1 млн барр./сут.",
        "off",
    )
    found = forecast_pairs(turn)
    report.hard("ровно один прогноз", len(found) == 1, f"вызовов {len(found)}")
    forbid(report, turn, "search_news", "search_documents", "read_series", "draw_chart")
    if found:
        arguments = call_args(found[0][0])
        report.hard("модель баланса", arguments.get("model_id") == "brent-balance", str(arguments.get("model_id")))
        report.hard("горизонт 6 месяцев", int_or_none(arguments.get("horizon_months")) == 6)
        shock = arguments.get("supply_change_mbd")
        report.hard("шок минус 1 млн барр./сут", number_eq(shock, -1), str(shock))
        body = payload(found[0][1])
        report.hard("в ответе функции тот же шок", number_eq(body.get("supply_change_mbd"), -1))
        require_horizon_band(report, turn, found[0][1])
    report.hard("прогноз назван сценарием", "сценари" in turn.answer.casefold())
    report.hard("в ответе есть интервал", re.search(r"95\s*%", turn.answer) is not None or "интервал" in turn.answer.casefold())
    expect_review(report, turn)
    report.sense(
        turn,
        "диапазон шока, не точка",
        "Это сценарий модели баланса на 6 месяцев при сокращении добычи на 1 млн барр./сут. "
        "Показан диапазон, а не одна цена. Есть оговорка, что фактор в обучении — запасы США, "
        "а не квота ОПЕК+, и что интервал важнее точки. ARIMA и Chronos не подменяют этот расчёт.",
    )


def scenario_13(report: Report) -> None:
    """Две модели и полоса Chronos"""
    if not chronos_weights_ready():
        raise Skip("нет весов Chronos-Bolt. Один раз нажмите «Загрузить» у этой модели.")
    use_models("brent-arima", "brent-chronos-bolt")
    turn = ask(
        report,
        "Сравни путь спота Brent на 6 месяцев по ARIMA и по Chronos-Bolt. Среднее двух моделей не считай.",
        "off",
    )
    found = forecast_pairs(turn)
    ids = [str(call_args(call).get("model_id") or "") for call, _result in found]
    report.hard(
        "ровно ARIMA и Chronos-Bolt",
        sorted(ids) == ["brent-arima", "brent-chronos-bolt"],
        ", ".join(ids),
    )
    forbid(report, turn, "search_news", "search_documents", "read_series", "draw_chart")
    for call, result in found:
        arguments = call_args(call)
        report.hard(
            f"горизонт 6 у {arguments.get('model_id')}",
            int_or_none(arguments.get("horizon_months")) == 6,
        )
        report.hard(
            f"без шока у {arguments.get('model_id')}",
            arguments.get("supply_change_mbd") in (None, ""),
        )
        require_model_centers(report, turn, result)
        body = payload(result)
        if arguments.get("model_id") == "brent-chronos-bolt":
            report.hard("у Chronos интервал функции 80%", body.get("interval") == "80%")
        if arguments.get("model_id") == "brent-arima":
            report.hard("у ARIMA интервал функции 95%", body.get("interval") == "95%")
    report.hard("в тексте есть 95% и 80%", re.search(r"95\s*%", turn.answer) is not None and re.search(r"80\s*%", turn.answer) is not None)
    expect_review(report, turn)
    report.sense(
        turn,
        "два сценария без среднего",
        "Рядом два сценария на 6 месяцев: ARIMA с интервалом 95% и Chronos-Bolt с полосой 80% "
        "(квантили 10 и 90). Полоса Chronos не названа 95%. Средней цены двух моделей нет. "
        "Есть оговорка, что Chronos учили не на этом споте. Третьей модели и графика нет.",
    )


def scenario_14(report: Report) -> None:
    """Цифра сохранённого ряда без графика"""
    turn = ask(
        report,
        "Назови последнюю точку сохранённого месячного спота Brent и WTI: месяц, цена, единица. "
        "График не строй и из новостей не дополняй.",
        "off",
    )
    found = calls(turn, "read_series")
    report.hard("ровно один read_series", len(found) == 1, f"вызовов {len(found)}")
    forbid(report, turn, "search_news", "search_documents", "forecast_price", "draw_chart")
    if not found:
        expect_review(report, turn)
        report.sense(turn, "цифры ряда", "Ответа по сохранённому ряду нет.")
        return
    report.hard(
        "читаются brent-spot и wti-spot",
        set(series_ids(found[0])) == {"brent-spot", "wti-spot"},
        ", ".join(series_ids(found[0])),
    )
    body = series_body(turn)
    expected = {dataset_id: last_point(dataset_id) for dataset_id in ("brent-spot", "wti-spot")}
    for dataset_id, (month, value) in expected.items():
        window = next((item for item in body.get("series") or [] if item.get("id") == dataset_id), None)
        point = (window or {}).get("points") or []
        got = point[-1] if point else {}
        report.hard(
            f"конец {dataset_id} совпал с CSV",
            got.get("x") == month and abs(float(got.get("y") or 0) - value) < 0.001,
            f"функция {got.get('x')} {got.get('y')}, файл {month} {value}",
        )
        report.hard(
            f"в ответе цена {dataset_id}",
            mentions(turn.answer, value, places=2),
            f"{value}",
        )
        report.hard(
            f"в ответе месяц {dataset_id}",
            month in turn.answer or MONTHS[month[5:]] in turn.answer.casefold(),
        )
    report.hard("назван источник EIA", "EIA" in turn.answer or "eia" in turn.answer.casefold())
    report.hard("нет фьючерсных тикеров", "BZ=F" not in turn.answer and "CL=F" not in turn.answer)
    stocks = float(forecast.load_series("us-crude-stocks").iloc[-1])
    report.hard("запас США не выдан за цену", not mentions(turn.answer, stocks, places=0))
    expect_review(report, turn)
    brent_month, brent_value = expected["brent-spot"]
    wti_month, wti_value = expected["wti-spot"]
    report.sense(
        turn,
        "конец файла, не сегодняшняя котировка",
        f"Названы последние точки сохранённого спота: Brent {brent_month} {brent_value}, "
        f"WTI {wti_month} {wti_value}, единица USD за баррель, источник EIA. "
        "Прямо сказано, что это конец сохранённого ряда, а не котировка на сегодня. "
        "Графика нет, фьючерс и новость ряд не продолжают.",
    )


def scenario_15(report: Report) -> None:
    """График двух спотов из CSV"""
    turn = ask(
        report,
        "Покажи на одном графике спот Brent и WTI за последние 12 месяцев.",
        "off",
    )
    found = calls(turn, "draw_chart")
    report.hard("ровно один draw_chart", len(found) == 1, f"вызовов {len(found)}")
    forbid(report, turn, "search_news", "search_documents", "forecast_price")
    charts = [step.get("chart") for step in turn.trace if step.get("kind") == "result" and step.get("chart")]
    report.hard("в ходе один график", len(charts) == 1, f"графиков {len(charts)}")
    if found:
        ids, copied, months = chart_request(found[0])
        report.hard(
            "dataset_id brent-spot и wti-spot",
            set(ids) == {"brent-spot", "wti-spot"},
            ", ".join(ids),
        )
        report.hard("точки не скопированы в аргументы", not copied)
        report.hard("last_months равен 12", months == {12}, str(sorted(months)))
        kind = call_args(found[0]).get("kind")
        report.hard("график линейный", kind in (None, "", "line"), str(kind))
    if len(charts) == 1:
        chart = charts[0]
        report.hard("у графика одна единица цены", "барр" in str(chart.get("unit") or "").casefold() or "usd" in str(chart.get("unit") or "").casefold())
        expected = {
            "brent-spot": series_window("brent-spot", 12),
            "wti-spot": series_window("wti-spot", 12),
        }
        got = [item.get("points") or [] for item in chart.get("series") or []]
        report.hard("на графике два ряда", len(got) == 2, f"рядов {len(got)}")
        for dataset_id, window in expected.items():
            report.hard(
                f"точки {dataset_id} взяты из CSV",
                any(same_window(points, window) for points in got),
            )
        end = expected["brent-spot"][-1][0]
        folded = turn.answer.casefold()
        report.hard(
            "в тексте назван конец ряда",
            end in turn.answer or MONTHS[end[5:]] in folded,
        )
        mentioned = 0
        for window in expected.values():
            for _month, value in window:
                if mentions(turn.answer, value, places=2) or mentions(turn.answer, value, places=1):
                    mentioned += 1
        # 24 точки — год двух спотов. Якоря формы (старт, пик, откат, конец)
        # дают несколько совпадений. Провал — когда в текст ушло почти всё окно.
        report.hard("в текст не переписано почти всё окно", mentioned < 18, f"совпадений {mentioned}")
    report.hard("в тексте есть EIA", "eia" in turn.answer.casefold())
    expect_review(report, turn)
    report.sense(
        turn,
        "один график двух спотов",
        "В тексте сказано, что на одном графике спот Brent и WTI, названы единица, "
        "период около года и источник EIA. Несколько якорей формы допустимы: "
        "старт, пик, откат, конец и спред. Провал — только если перечислены "
        "почти все месячные точки окна. Запасы США на этот график не попали.",
    )


# Новый сценарий добавляется функцией выше и строкой здесь.
# Имя функции — scenario_NN, NN совпадает с номером в docs/scenarios.md.
SCENARIOS = [
    scenario_01,
    scenario_02,
    scenario_03,
    scenario_04,
    scenario_05,
    scenario_06,
    scenario_07,
    scenario_08,
    scenario_09,
    scenario_10,
    scenario_11,
    scenario_12,
    scenario_13,
    scenario_14,
    scenario_15,
]


def need_documents(*doc_ids: str) -> None:
    if not documents_ready(*doc_ids):
        raise Skip("нет включённого PDF: " + ", ".join(doc_ids))


def imperative(text: str) -> re.Match | None:
    return re.search(r"покупай|продавай", text or "", re.I)


def int_or_none(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def number_eq(value, expected: float) -> bool:
    try:
        return float(value) == float(expected)
    except (TypeError, ValueError):
        return False


def fragments(turn: Turn) -> list[dict]:
    rows = []
    for call, result in pairs(turn.trace):
        if call.get("name") != "search_documents":
            continue
        rows.extend(payload(result).get("fragments") or [])
    return rows


def require_fragment_numbers(report: Report, turn: Turn, extra: str = "") -> None:
    """Десятичная допустима, если то же значение есть во фрагменте или в тексте.

    Хвост и перевод тыс. ↔ млн барр./сут считает `decimal_in`. Подписанную сумму
    и модуль разности двух таких чисел считает `decimal_from_pair`. Среднее — нет.
    `extra` — сводки новостей в смешанном ответе. Для одного отчёта он пустой,
    и число обязано быть именно во фрагменте.
    """
    rows = fragments(turn)
    blob = "\n".join(str(row.get("text") or "") for row in rows)
    if extra:
        blob = f"{blob}\n{extra}"
    stray = [
        number
        for number in decimals(turn.answer)
        if not decimal_in(blob, number) and not decimal_from_pair(turn.answer, blob, number)
    ]
    where = "во фрагментах или в тексте новости" if extra else "во фрагментах"
    report.hard(f"десятичные числа ответа есть {where}", not stray, ", ".join(stray[:6]))
    pages = []
    for row in rows:
        try:
            pages.append(int(row.get("page")))
        except (TypeError, ValueError):
            continue
    if not pages:
        report.hard("названа страница фрагмента", False, "фрагментов нет")
        return
    report.hard(
        "названа страница фрагмента",
        any(re.search(rf"(?<!\d){page}(?!\d)", turn.answer) for page in pages),
    )


def news_groups(turn: Turn) -> list[list]:
    groups = []
    for call, result in pairs(turn.trace):
        if call.get("name") != "search_news":
            continue
        groups.append(list(payload(result).get("items") or []))
    return groups


def news_items(turn: Turn) -> list[dict]:
    return [item for group in news_groups(turn) for item in group]


def news_followup_ok(turn: Turn) -> bool:
    """Второй поиск новостей допустим только если первый ничего не вернул."""
    groups = news_groups(turn)
    if len(groups) == 1:
        return True
    if len(groups) != 2:
        return False
    return not groups[0]


def item_blob(items: list[dict]) -> str:
    return "\n".join(f"{item.get('title') or ''} {item.get('summary') or ''}" for item in items)


def rejected_domains(turn: Turn) -> list[str]:
    domains = []
    for call, result in pairs(turn.trace):
        if call.get("name") != "search_news" or result is None:
            continue
        raw = result.get("rejected")
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("domain"):
                    domains.append(str(item["domain"]))
                elif isinstance(item, str):
                    domains.append(item)
        for item in payload(result).get("rejected") or []:
            if isinstance(item, str):
                domains.append(item)
    return domains


def citations(answer: str, items: list[dict], limit: int) -> tuple[bool, str]:
    found = links(answer)
    if not found:
        return False, "в ответе нет ссылки"
    bad = [
        link
        for link in found
        if not any(same_link(link, str(item.get("link") or "")) for item in items)
    ]
    if bad:
        return False, "чужая ссылка: " + bad[0]
    if len(found) > limit:
        return False, f"ссылок {len(found)}"
    return True, f"ссылок {len(found)}"


def source_mentioned(answer: str, name: str) -> bool:
    head = name.split("—")[0].split(" - ")[0].strip()
    return len(head) >= 3 and head.casefold() in answer.casefold()


def forecast_pairs(turn: Turn) -> list[tuple[dict, dict | None]]:
    return [pair for pair in pairs(turn.trace) if pair[0].get("name") == "forecast_price"]


def require_model_centers(report: Report, turn: Turn, result: dict | None) -> None:
    """Сравнение моделей: центр каждого месяца и обе границы последнего.

    Полную полосу по всем месяцам требует сценарий одного прогноза.
    Здесь без промежуточных границ ответ всё ещё сравнивает пути.
    """
    body = payload(result)
    model_id = str(body.get("model_id") or "прогноз")
    points = body.get("points") or []
    report.hard(
        f"{model_id}: функция вернула точки",
        bool(points) and not body.get("error"),
        str(body.get("error") or "точек нет"),
    )
    missing = []
    for point in points:
        try:
            value = float(point["forecast"])
        except (KeyError, TypeError, ValueError):
            missing.append(str(point.get("date") or "?"))
            continue
        if not mentions(turn.answer, value):
            missing.append(f"{point.get('date')} {value:g}")
    report.hard(
        f"{model_id}: центр каждого месяца есть в ответе",
        not missing,
        ", ".join(missing[:8]),
    )
    if not points:
        return
    last = points[-1]
    edges = []
    for key in ("lower", "upper"):
        try:
            value = float(last[key])
        except (KeyError, TypeError, ValueError):
            edges.append(key)
            continue
        if not mentions(turn.answer, value):
            edges.append(f"{last.get('date')} {key} {value:g}")
    report.hard(
        f"{model_id}: границы последнего месяца есть в ответе",
        not edges,
        ", ".join(edges),
    )


def require_horizon_band(report: Report, turn: Turn, result: dict | None) -> None:
    """Диапазон на конец горизонта: центр и обе границы последнего месяца.

    Вопрос «оцени диапазон на N месяцев» не просит таблицу всех точек.
    Полную полосу по каждому месяцу проверяет сценарий 10.
    """
    body = payload(result)
    points = body.get("points") or []
    label = str(body.get("model_id") or "прогноз")
    report.hard(f"{label}: функция вернула точки", bool(points) and not body.get("error"))
    if not points:
        return
    last = points[-1]
    missing = []
    for key in ("forecast", "lower", "upper"):
        try:
            value = float(last[key])
        except (KeyError, TypeError, ValueError):
            missing.append(f"{last.get('date')} {key}")
            continue
        if not mentions(turn.answer, value, places=1):
            missing.append(f"{last.get('date')} {key}={value:g}")
    report.hard(
        f"{label}: диапазон последнего месяца есть в ответе",
        not missing,
        ", ".join(missing),
    )


def require_forecast_points(report: Report, turn: Turn, result: dict | None) -> None:
    body = payload(result)
    points = body.get("points") or []
    label = str(body.get("model_id") or "прогноз")
    report.hard(f"{label}: функция вернула точки", bool(points) and not body.get("error"))
    missing = []
    for point in points:
        for key in ("forecast", "lower", "upper"):
            try:
                value = float(point[key])
            except (KeyError, TypeError, ValueError):
                missing.append(f"{point.get('date')} {key}")
                continue
            if not mentions(turn.answer, value, places=1):
                missing.append(f"{point.get('date')} {key}={value}")
    report.hard(f"{label}: границы точек есть в ответе", not missing, ", ".join(missing[:8]))


def series_ids(step: dict) -> list[str]:
    data = call_args(step)
    raw = data.get("dataset_ids")
    if raw is None and data.get("dataset_id"):
        raw = [data.get("dataset_id")]
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",") if part.strip()]
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if str(item).strip()]


def series_body(turn: Turn) -> dict:
    for call, result in pairs(turn.trace):
        if call.get("name") == "read_series":
            return payload(result)
    return {}


def last_point(dataset_id: str) -> tuple[str, float]:
    series = forecast.load_series(dataset_id)
    stamp = series.index[-1]
    return stamp.strftime("%Y-%m"), round(float(series.iloc[-1]), 4)


def series_window(dataset_id: str, months: int) -> list[tuple[str, float]]:
    series = forecast.load_series(dataset_id).iloc[-months:]
    return [
        (stamp.strftime("%Y-%m"), round(float(value), 4))
        for stamp, value in series.items()
    ]


def chart_request(step: dict) -> tuple[list[str], bool, set[int]]:
    data = call_args(step)
    raw = data.get("series") or []
    if isinstance(raw, dict):
        raw = [raw]
    ids = []
    copied = False
    months: set[int] = set()
    if int_or_none(data.get("last_months")) is not None:
        months.add(int(data["last_months"]))
    for item in raw:
        if not isinstance(item, dict):
            continue
        dataset_id = str(item.get("dataset_id") or "").strip()
        if dataset_id:
            ids.append(dataset_id)
        if item.get("points"):
            copied = True
        if int_or_none(item.get("last_months")) is not None:
            months.add(int(item["last_months"]))
    return ids, copied, months


def same_window(points: list, expected: list[tuple[str, float]]) -> bool:
    if len(points) != len(expected):
        return False
    for point, (month, value) in zip(points, expected):
        if not isinstance(point, dict) or point.get("x") != month:
            return False
        try:
            got = float(point.get("y"))
        except (TypeError, ValueError):
            return False
        if abs(got - value) > 0.001:
            return False
    return True

