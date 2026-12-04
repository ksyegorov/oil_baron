"""Источники новостей и поиск по ним.

Агент получает новости только через функцию `search`. В ней два канала:

- RSS-ленты сохранённых источников (`data/news_sources.json`) — самые свежие
  публикации, прямо с сайта;
- веб-поиск на `{LLM_BASE_URL}/v1/tools/search`. Если задан `LLM_PROXY`,
  и этот запрос, и чтение RSS идут через него, как и чат. Охват поиска
  задаёт `scope`:
  - `sources` — только домены сохранённых источников через оператор `site:`.
    Ответ ещё раз фильтруется по домену, поэтому чужая ссылка не пройдёт,
    даже если поисковик проигнорирует `site:`;
  - `internet` — весь интернет, но каждый домен проходит фильтр надёжности
    из `reliability.py`.

Других путей в интернет у модели нет, поэтому охват поиска держится на
устройстве кода, а не на просьбе в промпте.
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import feedparser
import requests

from . import reliability
from .claims import CONTRACT as NUMBER_CONTRACT
from .llm_env import API_KEY_ENV, BASE_URL_ENV, api_key, base_url, request_proxies
from .paths import REPO as ROOT

SOURCES_PATH = ROOT / "data" / "news_sources.json"

REQUEST_TIMEOUT = 10
# Ленты обновляются раз в несколько минут; кэш не даёт дёргать сайты на каждый вопрос.
CACHE_TTL = 600
DEFAULT_DAYS = 30
# Чем заменить пустой запрос: в общих лентах (ТАСС, «Интерфакс») без фильтра
# по словам сверху окажутся спорт и политика.
DEFAULT_QUERY = "нефть газ СПГ ОПЕК oil gas LNG OPEC"
RSS_LIMIT = 6
WEB_LIMIT = 6
SUMMARY_LIMIT = 500
# Некоторые сайты отвечают 403 на запросы без браузерного User-Agent.
HEADERS = {"User-Agent": "Mozilla/5.0 (oil-baron news reader)"}
FEED_TYPES = {"application/rss+xml", "application/atom+xml", "application/xml", "text/xml"}
FEED_PATHS = ["/rss.xml", "/rss", "/feed", "/rss/", "/feed/", "/atom.xml"]

# Имя оставлено: экраны и тесты говорят «ключ веб-поиска», а значение — общий ключ.
WEB_SEARCH_KEY_ENV = API_KEY_ENV
# Search API принимает запрос не длиннее 128 символов вместе с операторами,
# поэтому домены раскладываются по нескольким запросам.
WEB_QUERY_LIMIT = 128
WEB_KEYWORDS_LIMIT = 50
WEB_RESULTS_PER_QUERY = 5
# Цена запроса не зависит от `count`; по всему интернету берём с запасом, потому
# что заметная часть отсеется фильтром надёжности.
INTERNET_RESULTS = 30
INTERNET_LIMIT = 8
# Без языкового фильтра выдача забита японскими и испанскими копиями тех же статей.
WEB_LANGUAGES = "ru,en"
WEB_SEARCH_NAME = "Веб-поиск"
SCOPES = ("sources", "internet")
# Модель должна пересказать причину, а не писать «недоступно». Текст ошибки
# для этого уже короткий: источник, канал (RSS или веб-поиск) и что случилось.
ACCESS_ERROR_RULE = (
    "Если в ответе есть errors, назови пользователю каждый такой источник, канал и причину из поля error. "
    "Это отказ ленты или веб-поиска, а не вывод, что у издания нет материала. "
    "Если статьи этого источника всё же есть в items, так и напиши. "
)


@dataclass
class Source:
    name: str
    url: str
    feed_url: str = ""
    enabled: bool = True


@dataclass
class NewsItem:
    source: str
    title: str
    link: str
    published: datetime | None
    summary: str
    via: str


def read_sources() -> list[Source]:
    if not SOURCES_PATH.exists():
        return []
    data = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    return [Source(**item) for item in data.get("sources", [])]


def write_sources(sources: list[Source]) -> None:
    SOURCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {"sources": [asdict(source) for source in sources]}
    SOURCES_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def search_url() -> str:
    """Адрес Search API на том же хосте, что и чат.

    У DeepSeek это `https://api.deepseek.com/v1/tools/search`, поэтому к
    `LLM_BASE_URL` дописывается `/v1/tools/search`. Другой провайдер этим
    путём может не обладать: тогда канал вернёт ошибку HTTP, а RSS останется.
    """
    root = base_url()
    if not root:
        return ""
    return f"{root}/v1/tools/search"


def web_search_gap() -> str:
    """Каких переменных не хватает, чтобы веб-поиск включился. Пусто — он включён."""
    missing = []
    if not api_key():
        missing.append(API_KEY_ENV)
    if not base_url():
        missing.append(BASE_URL_ENV)
    return " и ".join(missing)


def web_search_enabled() -> bool:
    return web_search_gap() == ""


def _search_key() -> str:
    """Ключ запроса. Без адреса слать некуда, поэтому ключ считается пустым."""
    if not base_url():
        return ""
    return api_key()


def source_from_row(row: dict, saved_urls: set[str] = frozenset()) -> Source | None:
    """Превращает строку таблицы из интерфейса в источник.

    Пустая строка — это `None`. Ошибка ввода — `ValueError` с текстом для пользователя.
    Ленту ищем только для сайтов не из `saved_urls`. Если её не указали и не
    нашли, источник остаётся без неё: его всё равно найдёт веб-поиск по домену.
    """
    name = _text(row.get("name"))
    url = _text(row.get("url"))
    feed_url = _text(row.get("feed_url"))
    if not (name or url or feed_url):
        return None
    if not url.startswith(("http://", "https://")):
        raise ValueError("адрес сайта должен начинаться с http:// или https://")
    if feed_url and not feed_url.startswith(("http://", "https://")):
        raise ValueError("адрес RSS-ленты должен начинаться с http:// или https://")
    if not feed_url and url not in saved_urls:
        try:
            feed_url = discover_feed(url)
        except ValueError:
            feed_url = ""
    return Source(
        name=name or url,
        url=url,
        feed_url=feed_url,
        enabled=_flag(row.get("enabled")),
    )


def discover_feed(url: str) -> str:
    """Находит RSS-ленту сайта.

    По порядку: сам адрес уже лента; на странице есть `<link rel="alternate">`;
    лента лежит по одному из типовых путей. Многие сайты не объявляют ленту
    в разметке, поэтому без третьего шага автопоиск почти не срабатывает.
    """
    try:
        response = _get(url)
    except requests.RequestException as exc:
        raise ValueError(f"сайт не открылся: {exc}") from exc
    if _is_feed(response.content):
        return response.url
    parser = _FeedLinkParser()
    parser.feed(response.text)
    candidates = [urljoin(response.url, link) for link in parser.links]
    candidates += [urljoin(response.url, path) for path in FEED_PATHS]
    for candidate in candidates:
        try:
            if _is_feed(_get(candidate).content):
                return candidate
        except requests.RequestException:
            continue
    raise ValueError("RSS-лента не найдена, укажите её адрес вручную")


def search(
    sources: list[Source],
    query: str,
    days: int = DEFAULT_DAYS,
    scope: str = "sources",
    *,
    until: date | None = None,
    backtest: bool = False,
) -> dict:
    """Ищет новости за последние `days` дней в RSS и веб-поиском.

    `scope="sources"` — веб-поиск только по сайтам источников, `"internet"` —
    по всему интернету с фильтром надёжности. Из каждого канала берутся лучшие
    материалы, дубли убираются, итог сортируется от свежих к старым. Если лента
    или веб-поиск не открылись, в `errors` лежит источник, канал и короткая
    причина: агент называет их пользователю. Сырой текст `requests` туда не
    кладётся — по нему причину не сказать. Отброшенные фильтром сайты
    возвращаются отдельно.
    """
    enabled = [source for source in sources if source.enabled]
    query = query.strip() or DEFAULT_QUERY
    days = max(1, days)
    if until is not None:
        until_dt = datetime.combine(until, datetime.max.time(), tzinfo=timezone.utc)
        window_start = until_dt - timedelta(days=days)
        cutoff = window_start
        end_cutoff = until_dt
    else:
        end_cutoff = datetime.now(timezone.utc)
        cutoff = end_cutoff - timedelta(days=days)
    if scope == "internet":
        web_search = _internet_search_backtest if backtest else _internet_search
    else:
        web_search = _web_search
    web_limit = INTERNET_LIMIT if scope == "internet" else WEB_LIMIT
    with ThreadPoolExecutor(max_workers=2) as pool:
        window_end = end_cutoff if until is not None else None
        rss = pool.submit(_rss_search, enabled, query, cutoff, window_end)
        web = pool.submit(web_search, enabled, query, cutoff, window_end)
        rss_items, rss_errors = rss.result()
        web_items, web_errors, rejected = web.result()
    return {
        "query": query,
        "days": days,
        "scope": scope,
        "sources": [source.name for source in enabled],
        "web_search": web_search_enabled(),
        "errors": rss_errors + web_errors,
        "rejected": rejected,
        "items": _merge(web_items[:web_limit] + rss_items[:RSS_LIMIT]),
    }


def search_tool(sources: list[Source], scope: str = "sources") -> dict:
    """Описание функции `search_news` для модели в формате OpenAI tools."""
    names = ", ".join(source.name for source in sources if source.enabled)
    if scope == "internet":
        description = (
            "Ищет новости нефтегазовой отрасли по всему интернету и в RSS-лентах "
            f"сохранённых источников ({names}). Сайты из выдачи уже прошли фильтр "
            "надёжности: таблоиды, соцсети, брокеры, ИИ-контент и незнакомые сайты отброшены. "
            "Всё равно проверяй: предпочитай первоисточники (регулятор, компания, ОПЕК, МЭА) "
            "и агентства перепечаткам; факт, найденный только у одного источника, помечай "
            "как неподтверждённый; при расхождении цифр покажи оба варианта. "
            "Цифру ставь тегом fact, в ref — ссылка из выдачи. Дату — тегом date. "
            "Если ничего не найдено, так и скажи и не подставляй новости по памяти. "
            f"{ACCESS_ERROR_RULE}"
            "Один вызов на ответ. Повторный — только если этот ничего не вернул "
            "или цифры в нём расходятся."
        )
    else:
        description = (
            "Ищет новости нефтегазовой отрасли только в источниках, которые сохранил "
            f"пользователь: {names}. Других источников новостей у тебя нет. "
            "Ищет в RSS-лентах (свежие публикации) и веб-поиском по сайтам этих источников "
            "(архив). Цифру ставь тегом fact, в ref — ссылка из выдачи. Дату — тегом date. "
            "Если ничего не найдено, так и скажи и не подставляй новости по памяти. "
            f"{ACCESS_ERROR_RULE}"
            "Один вызов на ответ. Повторный — только если этот ничего не вернул "
            "или цифры в нём расходятся."
        )
    return {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Ключевые слова через пробел, на русском и английском сразу, "
                            "до 50 символов, например: «ОПЕК+ квоты OPEC quota». "
                            "Пустая строка — общие новости отрасли."
                        ),
                    },
                    "days": {
                        "type": "integer",
                        "description": (
                            f"За сколько последних дней искать, по умолчанию {DEFAULT_DAYS}. "
                            "Для истории вопроса можно больше, например 365."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    }


# Рядом с выдачей, как CITATION_NOTE у фрагментов отчёта. Издание и дата модель
# ставит и без этого, а поле link в прогоне сценариев выпадало.
CITATION_NOTE = (
    "Цифру из материала поставь тегом fact, в ref скопируй link символ в символ. "
    "Дату публикации поставь тегом date. "
    "Каждый использованный материал закрой тегом news с тем же link: "
    "экран поставит знак *. По наведению виден адрес, по нажатию он открывается. "
    "Адрес вне тега не копируй. "
    + NUMBER_CONTRACT
)


def search_result_json(result: dict) -> str:
    """Результат поиска в виде, который уходит модели в сообщении `tool`."""
    items = [
        {
            "source": item.source,
            "title": item.title,
            "link": item.link,
            "published": item.published.strftime("%Y-%m-%d %H:%M UTC") if item.published else None,
            "via": item.via,
            "summary": item.summary,
        }
        for item in result["items"]
    ]
    rejected = sorted(item["domain"] for item in result["rejected"])
    payload = {**result, "items": items, "rejected": rejected}
    if not items:
        payload["note"] = "По запросу ничего не найдено в надёжных источниках."
    else:
        payload["note"] = CITATION_NOTE
    return json.dumps(payload, ensure_ascii=False)


# RSS-ленты.

_cache: dict[str, tuple[float, list[NewsItem]]] = {}


def _rss_search(
    sources: list[Source],
    query: str,
    cutoff: datetime,
    end_cutoff: datetime | None = None,
) -> tuple[list, list]:
    with_feed = [source for source in sources if source.feed_url]
    with ThreadPoolExecutor(max_workers=8) as pool:
        loaded = list(pool.map(_load_safely, with_feed))
    # Без верхней границы (обычный режим) новость без даты остаётся: у части лент её нет.
    # В проверочном режиме границы две, и без даты материал не проходит.
    items = [
        item
        for found, _ in loaded
        for item in found
        if _in_window(item.published, cutoff, end_cutoff)
    ]
    errors = [
        _access_error(source.name, "RSS", error)
        for source, (_, error) in zip(with_feed, loaded)
        if error
    ]
    return _rank(items, query), errors


def _load_safely(source: Source) -> tuple[list[NewsItem], str]:
    try:
        return _load(source), ""
    except (requests.RequestException, ValueError) as exc:
        return [], _reach_error(exc)


def _access_error(source: str, channel: str, error: str) -> dict:
    return {"source": source, "channel": channel, "error": error}


def _reach_error(exc: BaseException) -> str:
    """Короткая причина без трассировки `requests`.

    Текст `HTTPSConnectionPool…` модель видит как сбой, но не может по нему
    сказать пользователю, почему лента или поиск не открылись.
    """
    if isinstance(exc, ValueError):
        return str(exc)
    if isinstance(exc, requests.HTTPError):
        code = exc.response.status_code if exc.response is not None else 0
        if code == 403:
            return "запрос отклонён (403)"
        if code == 404:
            return "адрес не найден (404)"
        if code == 429:
            return "слишком много запросов (429)"
        if code:
            return f"ответ с ошибкой {code}"
        return "ответ с ошибкой"
    if isinstance(exc, requests.Timeout):
        return f"нет ответа за {REQUEST_TIMEOUT} с"
    if isinstance(exc, requests.ConnectionError):
        return f"нет соединения ({_connection_hint(exc)})"
    return "не открылось"


def _connection_hint(exc: BaseException) -> str:
    text = str(exc).lower()
    if "can't assign requested address" in text or "eaddrnotavail" in text:
        return "локальной машине не хватило сетевого адреса"
    if (
        "name or service not known" in text
        or "nodename nor servname" in text
        or "name resolution" in text
        or "temporary failure in name" in text
    ):
        return "имя сайта не нашлось"
    if "connection refused" in text:
        return "соединение отклонено"
    if "network is unreachable" in text:
        return "сеть недоступна"
    if "timed out" in text or "timeout" in text:
        return "истекло время ожидания"
    if "connection reset" in text or "connection aborted" in text:
        return "соединение оборвалось"
    return "сеть не ответила"


def _load(source: Source) -> list[NewsItem]:
    cached = _cache.get(source.feed_url)
    if cached and time.monotonic() - cached[0] < CACHE_TTL:
        return cached[1]
    feed = feedparser.parse(_get(source.feed_url).content)
    if feed.bozo and not feed.entries:
        raise ValueError("по адресу ленты не RSS/Atom")
    items = [_feed_item(source, entry) for entry in feed.entries]
    _cache[source.feed_url] = (time.monotonic(), items)
    return items


def _feed_item(source: Source, entry) -> NewsItem:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    published = datetime(*parsed[:6], tzinfo=timezone.utc) if parsed else None
    return NewsItem(
        source=source.name,
        title=_plain(entry.get("title", "")),
        link=entry.get("link", ""),
        published=published,
        summary=_plain(entry.get("summary", ""))[:SUMMARY_LIMIT],
        via="RSS",
    )


def _rank(items: list[NewsItem], query: str) -> list[NewsItem]:
    """Сортирует по числу совпавших слов: в заголовке весит вдвое больше, чем в анонсе.

    Слова сравниваются по началу (`квоты` найдёт `квота`), это грубая замена
    морфологии без лишних библиотек. Без ключевых слов — просто свежие сверху.
    """
    stems = _stems(query)

    def score(item: NewsItem) -> int:
        title = _words(item.title)
        summary = _words(item.summary)
        return sum(2 if _has(stem, title) else 1 if _has(stem, summary) else 0 for stem in stems)

    scored = [(score(item), _timestamp(item), item) for item in items]
    if stems:
        scored = [row for row in scored if row[0] > 0]
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [item for _, _, item in scored]


def _stems(text: str) -> set[str]:
    return {word[: max(4, len(word) - 2)] for word in _words(text) if len(word) >= 3}


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _has(stem: str, words: list[str]) -> bool:
    return any(word.startswith(stem) for word in words)


# Веб-поиск на адресе из LLM_BASE_URL.


def _web_search(
    sources: list[Source],
    query: str,
    cutoff: datetime,
    end_cutoff: datetime | None = None,
) -> tuple[list, list, list]:
    """Ищет по доменам источников через Search API и сортирует по `rerank_score`.

    Без ключа канал молча выключен, агент остаётся с RSS.
    """
    key = _search_key()
    domains = sorted({_domain(source.url) for source in sources})
    if not (key and domains):
        return [], [], []
    queries = _web_queries(query, domains, cutoff, end_cutoff)
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(
            pool.map(lambda text: _web_request(text, key, WEB_RESULTS_PER_QUERY), queries)
        )
    results = [result for found, _ in answers for result in found]
    errors = sorted({error for _, error in answers if error})
    items = []
    for result in _by_relevance(results):
        source = _source_for(result.get("url", ""), sources)
        if source:
            item = _web_item(source.name, result, "веб-поиск")
            if _in_window(item.published, cutoff, end_cutoff):
                items.append(item)
    return items, _web_errors(errors), []


def _internet_search(
    sources: list[Source],
    query: str,
    cutoff: datetime,
    end_cutoff: datetime | None = None,
) -> tuple[list, list, list]:
    """Ищет по всему интернету и оставляет только сайты, прошедшие фильтр надёжности.

    Возвращает найденное, ошибки и отброшенные домены с причиной.
    """
    key = _search_key()
    if not key:
        return [], [], []
    keywords = _shorten(query.strip(), WEB_KEYWORDS_LIMIT)
    text = _internet_query(keywords, cutoff, end_cutoff)
    results, error = _web_request(text, key, INTERNET_RESULTS)
    trusted = {_domain(source.url) for source in sources}
    verdicts = reliability.judge(sorted({_domain(r.get("url", "")) for r in results}), trusted)
    items = []
    for result in _by_relevance(results):
        domain = _domain(result.get("url", ""))
        if verdicts[domain].reliable:
            source = _source_for(result.get("url", ""), sources)
            name = source.name if source else (result.get("site_name") or domain)
            item = _web_item(name, result, "интернет")
            if _in_window(item.published, cutoff, end_cutoff):
                items.append(item)
    rejected = [
        {"domain": domain, "reason": verdict.reason}
        for domain, verdict in sorted(verdicts.items())
        if not verdict.reliable
    ]
    return items, _web_errors([error] if error else []), rejected


def _internet_search_backtest(
    sources: list[Source],
    query: str,
    cutoff: datetime,
    end_cutoff: datetime | None = None,
) -> tuple[list, list, list]:
    """Интернет в проверочном режиме: без оценки доменов LLM."""
    key = _search_key()
    if not key:
        return [], [], []
    keywords = _shorten(query.strip(), WEB_KEYWORDS_LIMIT)
    text = _internet_query(keywords, cutoff, end_cutoff)
    results, error = _web_request(text, key, INTERNET_RESULTS)
    trusted = {_domain(source.url) for source in sources}
    domains = sorted({_domain(r.get("url", "")) for r in results if r.get("url")})
    verdicts = reliability.judge_rules_only(domains, trusted)
    items = []
    for result in _by_relevance(results):
        domain = _domain(result.get("url", ""))
        if verdicts.get(domain) and verdicts[domain].reliable:
            source = _source_for(result.get("url", ""), sources)
            name = source.name if source else (result.get("site_name") or domain)
            item = _web_item(name, result, "интернет")
            if _in_window(item.published, cutoff, end_cutoff):
                items.append(item)
    rejected = [
        {"domain": domain, "reason": verdict.reason}
        for domain, verdict in sorted(verdicts.items())
        if not verdict.reliable
    ]
    return items, _web_errors([error] if error else []), rejected


def _in_window(published: datetime | None, start: datetime, end: datetime | None) -> bool:
    """`end is None` — обычный режим: материал без даты остаётся. Иначе даты обязательны."""
    if published is None:
        return end is None
    if published < start:
        return False
    return end is None or published <= end


def _internet_query(keywords: str, cutoff: datetime, end: datetime | None) -> str:
    text = f"{keywords} after:{cutoff:%Y-%m-%d}"
    if end is not None:
        text += f" before:{end:%Y-%m-%d}"
    return f"{text} lang:{WEB_LANGUAGES}"


def _by_relevance(results: list[dict]) -> list[dict]:
    return sorted(results, key=lambda r: r.get("rerank_score", 0), reverse=True)


def _web_errors(errors: list[str]) -> list[dict]:
    return [_access_error(WEB_SEARCH_NAME, "веб-поиск", error) for error in errors]


def _web_queries(
    query: str, domains: list[str], cutoff: datetime, end: datetime | None = None
) -> list[str]:
    """Раскладывает домены по запросам вида `слова after:дата lang:ru,en site:a OR site:b`."""
    keywords = _shorten(query.strip(), WEB_KEYWORDS_LIMIT)
    base = f"{keywords} after:{cutoff:%Y-%m-%d}"
    if end is not None:
        base += f" before:{end:%Y-%m-%d}"
    base += f" lang:{WEB_LANGUAGES}"
    queries: list[str] = []
    group: list[str] = []
    for domain in domains:
        if group and len(_web_query(base, group + [domain])) > WEB_QUERY_LIMIT:
            queries.append(_web_query(base, group))
            group = []
        group.append(domain)
    if group:
        queries.append(_web_query(base, group))
    return queries


def _web_query(base: str, domains: list[str]) -> str:
    return base + " " + " OR ".join(f"site:{domain}" for domain in domains)


def _web_request(query: str, api_key: str, count: int) -> tuple[list[dict], str]:
    try:
        response = requests.post(
            search_url(),
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": query, "count": count},
            timeout=REQUEST_TIMEOUT * 2,
            proxies=request_proxies(),
        )
    except requests.RequestException as exc:
        return [], _reach_error(exc)
    if response.status_code == 402:
        return [], "на счёте закончились деньги"
    if not response.ok:
        return [], f"HTTP {response.status_code}: {response.text[:200]}"
    return response.json().get("results", []), ""


def _web_item(source_name: str, result: dict, via: str) -> NewsItem:
    # Поисковик дописывает к заголовку имя сайта: «Iraq Threatens … | OilPrice.com».
    title = _plain(result.get("title", "")).split(" | ")[0]
    return NewsItem(
        source=source_name,
        title=title,
        link=result.get("url", ""),
        published=_parse_date(result.get("date")),
        summary=_plain(result.get("summary") or result.get("snippet") or "")[:SUMMARY_LIMIT],
        via=via,
    )


def _source_for(url: str, sources: list[Source]) -> Source | None:
    """Источник, которому принадлежит ссылка; `None` — ссылка с чужого сайта."""
    host = _domain(url)
    for source in sources:
        domain = _domain(source.url)
        if host == domain or host.endswith("." + domain):
            return source
    return None


def _domain(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host.removeprefix("www.")


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0]


# Общее.


def _merge(items: list[NewsItem]) -> list[NewsItem]:
    """Убирает дубли (одна статья из RSS и из поиска) и ставит свежие сверху.

    Дубль узнаём по ссылке или по словам заголовка: поиск часто отдаёт ту же
    статью по другому адресу (AMP-версию) или перепечатку на другом сайте.
    У перепечаток разные хвосты («… - ET EnergyWorld»), поэтому сравниваем
    первые восемь слов. Короткие заголовки вроде «Press Releases» — только
    внутри одного сайта.
    """
    seen: set[str] = set()
    unique: list[NewsItem] = []
    for item in items:
        words = _words(item.title)[:8]
        title_key = " ".join(words) if len(words) >= 5 else item.source + "|" + " ".join(words)
        keys = {_link_key(item.link), title_key}
        if keys & seen:
            continue
        seen |= keys
        unique.append(item)
    return sorted(unique, key=_timestamp, reverse=True)


def _link_key(link: str) -> str:
    parts = urlsplit(link)
    return _domain(link) + parts.path.rstrip("/")


def _timestamp(item: NewsItem) -> float:
    return item.published.timestamp() if item.published else 0.0


def _get(url: str) -> requests.Response:
    """Страница или лента источника. Прокси — `LLM_PROXY`, если он задан.

    Пустая переменная оставляет прямое соединение. Ряды и веса этот вызов
    не качает: у них свои запросы.
    """
    response = requests.get(
        url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
        proxies=request_proxies(),
    )
    response.raise_for_status()
    return response


def _is_feed(content: bytes) -> bool:
    feed = feedparser.parse(content)
    return bool(feed.version and feed.entries)


def _plain(html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", unescape(text)).strip()


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _flag(value) -> bool:
    # В новой строке таблицы галочка может прийти как None или NaN — считаем её включённой.
    if value is None or value != value:
        return True
    return bool(value)


class _FeedLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "link":
            return
        values = {key: value or "" for key, value in attrs}
        is_alternate = "alternate" in values.get("rel", "").lower()
        if is_alternate and values.get("type", "").lower() in FEED_TYPES and values.get("href"):
            self.links.append(values["href"])
