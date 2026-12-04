"""Новости: разбор ленты и фильтрация. Сайты и Search API не вызываются."""

import json
from datetime import date, datetime, timedelta, timezone

import requests

from backend import news, reliability
from tests.llm_imitator import Imitator


def source(**kwargs):
    data = {"name": "OilPrice", "url": "https://oilprice.com", "feed_url": "https://oilprice.com/rss", "enabled": True}
    data.update(kwargs)
    return news.Source(**data)


def item(title, link, when, summary="", via="RSS", name="OilPrice"):
    return news.NewsItem(name, title, link, when, summary, via)


NOW = datetime(2026, 6, 15, 12, tzinfo=timezone.utc)


def test_saved_sources_have_names_and_sites():
    """В каталоге источников есть названия и адреса сайтов"""
    sources = news.read_sources()
    assert len(sources) >= 30
    assert all(item.url.startswith("http") for item in sources)
    assert any(item.name == "Reuters" for item in sources)


def test_source_row_skips_blank_and_keeps_a_known_feed():
    """Пустая строка пропускается, известная лента не ищется заново"""
    assert news.source_from_row({"name": " ", "url": "", "feed_url": ""}) is None
    saved = source()
    parsed = news.source_from_row(
        {"name": "OilPrice", "url": saved.url, "feed_url": "", "enabled": False},
        {saved.url},
    )
    assert parsed.feed_url == ""
    assert parsed.enabled is False
    try:
        news.source_from_row({"name": "Сайт", "url": "oilprice.com", "feed_url": ""})
    except ValueError as exc:
        assert "http" in str(exc)
    else:
        raise AssertionError("адрес без схемы должен отвергаться")


def test_discover_feed_reads_the_page_and_not_the_network(monkeypatch):
    """Лента находится по разметке страницы, без запроса в интернет"""
    html = '<html><link rel="alternate" type="application/rss+xml" href="/rss/oil"></html>'
    pages = {
        "https://oilprice.com": html.encode(),
        "https://oilprice.com/rss/oil": b"<rss><channel><item><title>Brent</title></item></channel></rss>",
    }

    def fake_get(url):
        body = pages[url]

        class Response:
            content = body
            text = body.decode()

            def raise_for_status(self):
                return None

        response = Response()
        response.url = url
        return response

    monkeypatch.setattr(news, "_get", fake_get)
    assert news.discover_feed("https://oilprice.com") == "https://oilprice.com/rss/oil"


def test_rank_prefers_the_title_and_merge_drops_a_reprint():
    """Слово в заголовке важнее, перепечатка схлопывается"""
    older = item("квота ОПЕК", "https://oilprice.com/a", NOW - timedelta(days=2), "спорт")
    newer = item("спорт", "https://oilprice.com/b", NOW, "квоты ОПЕК обсудили")
    ranked = news._rank([older, newer], "квоты")
    assert ranked[0].title.startswith("квота")

    title = "Iraq raises oil exports again this week"
    reprint = item(
        title,
        "https://www.reuters.com/business/energy/iraq",
        NOW,
        via="веб-поиск",
        name="Reuters",
    )
    original = item(title, "https://oilprice.com/iraq-exports", NOW - timedelta(hours=1))
    # Первые восемь слов совпадают, вторая ссылка — другой сайт: это перепечатка.
    merged = news._merge([original, reprint])
    assert len(merged) == 1


def test_foreign_link_is_not_a_saved_source():
    """Чужой сайт не считается сохранённым источником"""
    sources = [source()]
    found = news._source_for("https://www.oilprice.com/news/1", sources)
    assert found.name == "OilPrice"
    assert news._source_for("https://example.com/oil", sources) is None
    assert news._domain("https://www.eia.gov/today") == "eia.gov"


def test_search_merges_channels_without_leaving_the_process(monkeypatch):
    """Поиск склеивает RSS и веб, не выходя в сеть"""
    monkeypatch.delenv(news.WEB_SEARCH_KEY_ENV, raising=False)
    rss_item = item("Brent", "https://oilprice.com/brent", NOW)
    monkeypatch.setattr(news, "_rss_search", lambda *args: ([rss_item], []))
    monkeypatch.setattr(news, "_web_search", lambda *args: ([], [], []))
    result = news.search([source(), source(name="Выкл", enabled=False)], "brent", 7, "sources")
    assert result["items"][0].title == "Brent"
    assert result["sources"] == ["OilPrice"]
    assert result["web_search"] is False
    payload = json_items(result)
    assert payload["items"][0]["via"] == "RSS"
    assert "link" in payload["note"]


def json_items(result):
    import json

    return json.loads(news.search_result_json(result))


def test_backtest_internet_keeps_reuters_and_drops_a_tabloid(monkeypatch):
    """В проверочном режиме Reuters остаётся, таблоид отбрасывается"""
    monkeypatch.setenv(news.WEB_SEARCH_KEY_ENV, "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example")
    results = [
        {
            "url": "https://www.reuters.com/brent",
            "title": "Brent slips | Reuters",
            "date": "2024-06-01T10:00:00+00:00",
            "summary": "цена",
            "rerank_score": 2,
        },
        {
            "url": "https://www.dailymail.co.uk/brent",
            "title": "Oil shock",
            "date": "2024-06-01T11:00:00+00:00",
            "summary": "слух",
            "rerank_score": 9,
        },
    ]
    monkeypatch.setattr(news, "_web_request", lambda *args: (results, ""))
    found, errors, rejected = news._internet_search_backtest(
        [source(name="Reuters", url="https://www.reuters.com", feed_url="")],
        "brent",
        datetime(2024, 5, 1, tzinfo=timezone.utc),
        datetime(2024, 6, 15, tzinfo=timezone.utc),
    )
    assert errors == []
    assert [row.title for row in found] == ["Brent slips"]
    assert found[0].source == "Reuters"
    assert any(row["domain"] == "dailymail.co.uk" for row in rejected)


def test_web_queries_split_when_the_line_would_be_too_long():
    """Длинный список сайтов режется на несколько запросов"""
    domains = [f"source{i}.example" for i in range(30)]
    queries = news._web_queries("нефть", domains, datetime(2024, 1, 1, tzinfo=timezone.utc))
    assert len(queries) > 1
    assert all("site:" in query and "after:2024-01-01" in query for query in queries)
    assert all(len(query) <= news.WEB_QUERY_LIMIT for query in queries)


def test_tool_description_changes_with_scope():
    """Описание функции зависит от охвата поиска"""
    sources = [source()]
    saved = news.search_tool(sources, "sources")
    whole = news.search_tool(sources, "internet")
    assert saved["function"]["name"] == "search_news"
    assert "только в источниках" in saved["function"]["description"]
    assert "всему интернету" in whole["function"]["description"]
    assert "OilPrice" in saved["function"]["description"]
    assert "errors" in saved["function"]["description"]
    assert "errors" in whole["function"]["description"]


def test_unreachable_feed_reaches_the_agent_as_a_reason(monkeypatch):
    """Недоступная лента приходит агенту причиной, а не трассировкой requests"""
    monkeypatch.delenv(news.WEB_SEARCH_KEY_ENV, raising=False)

    def broken(_source):
        raise requests.ConnectionError(
            "HTTPSConnectionPool(host='www.vedomosti.ru', port=443): "
            "Failed to establish a new connection: [Errno 49] Can't assign requested address"
        )

    monkeypatch.setattr(news, "_load", broken)
    monkeypatch.setattr(news, "_web_search", lambda *_args: ([], [], []))
    result = news.search([source(name="Ведомости — ТЭК")], "нефть", 7, "sources")
    error = json.loads(news.search_result_json(result))["errors"][0]
    assert error == {
        "source": "Ведомости — ТЭК",
        "channel": "RSS",
        "error": "нет соединения (локальной машине не хватило сетевого адреса)",
    }
    assert "HTTPSConnectionPool" not in error["error"]


def test_feed_and_search_failures_name_the_cause(monkeypatch):
    """Код ответа, таймаут и обрыв поиска называются коротко"""
    forbidden = requests.Response()
    forbidden.status_code = 403
    assert news._reach_error(requests.HTTPError(response=forbidden)) == "запрос отклонён (403)"
    missing = requests.Response()
    missing.status_code = 404
    assert news._reach_error(requests.HTTPError(response=missing)) == "адрес не найден (404)"
    assert news._reach_error(requests.Timeout("read timed out")) == f"нет ответа за {news.REQUEST_TIMEOUT} с"
    assert news._reach_error(ValueError("по адресу ленты не RSS/Atom")) == "по адресу ленты не RSS/Atom"
    assert news._reach_error(requests.ConnectionError("Name or service not known")) == (
        "нет соединения (имя сайта не нашлось)"
    )

    def boom(*_args, **_kwargs):
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr(news.requests, "post", boom)
    results, error = news._web_request("brent", "key", 5)
    assert results == []
    assert error == "нет соединения (соединение отклонено)"
    assert news._web_errors([error]) == [
        {"source": news.WEB_SEARCH_NAME, "channel": "веб-поиск", "error": error}
    ]


def test_feed_date_and_plain_text():
    """Дата ленты и текст без HTML разбираются"""
    assert news._plain("<b>Цена&nbsp;нефти</b>") == "Цена нефти"
    parsed = news._parse_date("2024-06-01T00:00:00Z")
    assert parsed.year == 2024
    assert news._in_window(None, NOW, None) is True
    assert news._in_window(None, NOW, NOW) is False
    assert news._parse_date("не дата") is None
    empty = news.search_result_json({"items": [], "rejected": []})
    assert "ничего не найдено" in empty


def test_search_until_drops_undated_future_and_too_old(monkeypatch):
    """Поиск на дату отсечки оставляет только новость внутри окна"""
    monkeypatch.delenv(news.WEB_SEARCH_KEY_ENV, raising=False)
    items = [
        item("давняя brent", "https://oilprice.com/old", datetime(2024, 5, 1, tzinfo=timezone.utc)),
        item("старая brent", "https://oilprice.com/mid", datetime(2024, 6, 1, tzinfo=timezone.utc)),
        item("без даты brent", "https://oilprice.com/none", None),
        item("новая brent", "https://oilprice.com/new", datetime(2024, 6, 20, tzinfo=timezone.utc)),
    ]
    monkeypatch.setattr(news, "_load", lambda _source: items)
    found = news.search([source()], "brent", 30, "sources", until=date(2024, 6, 15), backtest=True)
    assert [row.title for row in found["items"]] == ["старая brent"]


def test_live_internet_asks_the_imitator_backtest_uses_lists(monkeypatch, tmp_path):
    """Обычный интернет спрашивает имитатор, проверочный — только списки"""
    monkeypatch.setenv(news.WEB_SEARCH_KEY_ENV, "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example")
    monkeypatch.setenv("LLMS", "оценка|rater-model|")
    monkeypatch.setattr(reliability, "RATINGS_PATH", tmp_path / "ratings.json")
    results = [
        {
            "url": "https://www.reuters.com/brent",
            "title": "Brent slips | Reuters",
            "date": "2024-06-01T10:00:00+00:00",
            "summary": "цена",
            "rerank_score": 2,
        },
        {
            "url": "https://example.com/brent",
            "title": "Local note",
            "date": "2024-06-01T12:00:00+00:00",
            "summary": "заметка",
            "rerank_score": 1,
        },
    ]
    monkeypatch.setattr(news, "_web_request", lambda *_args: (results, ""))
    prepared = json.dumps(
        {"ratings": [{"domain": "example.com", "reliable": True, "reason": "есть редакция"}]},
        ensure_ascii=False,
    )
    imitator = Imitator([prepared])
    imitator.install(monkeypatch, reliability)
    sources = [source(name="Reuters", url="https://www.reuters.com", feed_url="")]
    start = datetime(2024, 5, 1, tzinfo=timezone.utc)

    found, _errors, rejected = news._internet_search_backtest(sources, "brent", start, None)
    assert imitator.exchanges == []
    assert [row.title for row in found] == ["Brent slips"]
    assert any(row["domain"] == "example.com" for row in rejected)

    found, _errors, rejected = news._internet_search(sources, "brent", start, None)
    assert [row.title for row in found] == ["Brent slips", "Local note"]
    assert rejected == []
    exchange = imitator.exchanges[0]
    assert exchange.answer == prepared
    sent = exchange.request["messages"][1]["content"]
    assert "example.com" in sent
    assert "reuters.com" not in sent


def test_web_search_follows_the_env_flag(monkeypatch):
    """Веб-поиск включается, только если заданы и ключ, и адрес"""
    monkeypatch.delenv(news.WEB_SEARCH_KEY_ENV, raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    assert news.web_search_enabled() is False
    monkeypatch.setenv(news.WEB_SEARCH_KEY_ENV, "test-key")
    assert news.web_search_enabled() is False
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example/")
    assert news.web_search_enabled() is True


def test_web_request_uses_the_shared_address(monkeypatch):
    """Запрос поиска уходит на адрес из LLM_BASE_URL, а не на зашитый хост"""
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example/")
    seen = {}

    class Response:
        status_code = 200
        ok = True
        text = ""

        def json(self):
            return {"results": []}

    def post(url, **kwargs):
        seen["url"] = url
        seen["auth"] = kwargs["headers"]["Authorization"]
        seen["proxies"] = kwargs["proxies"]
        return Response()

    monkeypatch.delenv("LLM_PROXY", raising=False)
    monkeypatch.setattr(news.requests, "post", post)
    results, error = news._web_request("brent", "secret", 5)
    assert results == []
    assert error == ""
    assert seen["url"] == "https://llm.example/v1/tools/search"
    assert seen["auth"] == "Bearer secret"
    assert seen["proxies"] is None


def test_feed_request_uses_the_llm_proxy(monkeypatch):
    """Лента идёт через LLM_PROXY, если он задан, и напрямую, если переменная пуста"""
    seen = {}

    class Response:
        content = b"<rss></rss>"

        def raise_for_status(self):
            return None

    def get(url, **kwargs):
        seen["url"] = url
        seen["proxies"] = kwargs["proxies"]
        return Response()

    monkeypatch.setattr(news.requests, "get", get)
    monkeypatch.delenv("LLM_PROXY", raising=False)
    news._get("https://oilprice.com/rss")
    assert seen["url"] == "https://oilprice.com/rss"
    assert seen["proxies"] is None
    monkeypatch.setenv("LLM_PROXY", "http://127.0.0.1:8888")
    news._get("https://oilprice.com/rss")
    assert seen["proxies"] == {
        "http": "http://127.0.0.1:8888",
        "https": "http://127.0.0.1:8888",
    }


def test_web_request_uses_the_llm_proxy(monkeypatch):
    """Веб-поиск на API модели идёт через LLM_PROXY, если он задан"""
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example")
    monkeypatch.setenv("LLM_PROXY", "http://127.0.0.1:8888")
    seen = {}

    class Response:
        status_code = 200
        ok = True
        text = ""

        def json(self):
            return {"results": []}

    def post(url, **kwargs):
        seen["proxies"] = kwargs["proxies"]
        return Response()

    monkeypatch.setattr(news.requests, "post", post)
    news._web_request("brent", "secret", 5)
    assert seen["proxies"] == {
        "http": "http://127.0.0.1:8888",
        "https": "http://127.0.0.1:8888",
    }
