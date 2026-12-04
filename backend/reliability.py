"""Фильтр надёжности сайтов для поиска по всему интернету.

Поле `authority` из Search API отсеивает плохо: оценку 3 из 4 получают и
таблоиды, и криптобиржи, и сайты с ИИ-текстами. Поэтому решаем сами, в три
ступени, от дешёвой к дорогой:

1. Списки в коде: заведомо надёжные и заведомо ненадёжные домены.
2. Кэш прошлых оценок в `data/domain_ratings.json`.
3. Незнакомые домены одной пачкой оценивает модель по явным критериям
   (ключ и адрес — `LLM_API_KEY` и `LLM_BASE_URL`, id — из `DEFAULT_LLM`),
   ответ ложится в кэш.

Всё, что оценить не удалось, считается ненадёжным: аналитику лучше потерять
хорошую статью, чем получить выдумку с сайта-однодневки.
"""

import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta

from openai import OpenAI

from .llm_env import API_KEY_ENV, api_key, base_url, openai_client_kwargs, service_model
from .paths import REPO as ROOT

RATINGS_PATH = ROOT / "data" / "domain_ratings.json"

# Имя оставлено: тесты выключают оценщик через эту переменную. Значение — общий ключ.
RATER_KEY_ENV = API_KEY_ENV
# Сайты меняются: раз в квартал оценку стоит обновить.
RATING_TTL = timedelta(days=90)

TRUSTED_DOMAINS = {
    # Агентства и деловые СМИ.
    "reuters.com", "bloomberg.com", "apnews.com", "afp.com", "ft.com", "wsj.com",
    "economist.com", "nikkei.com", "cnbc.com", "bbc.com", "bbc.co.uk",
    "interfax.ru", "interfax.com", "tass.ru", "tass.com", "kommersant.ru",
    "vedomosti.ru", "rbc.ru", "1prime.ru",
    # Ценовые и отраслевые агентства, аналитики.
    "argusmedia.com", "spglobal.com", "energyintel.com", "rystadenergy.com",
    "woodmac.com", "kpler.com", "vortexa.com",
    # Международные организации и биржи.
    "iea.org", "opec.org", "jodidata.org", "worldbank.org", "imf.org",
    "ice.com", "cmegroup.com", "moex.com",
}
# Официальные сайты государств: первоисточник их собственных решений и данных.
TRUSTED_ZONES = (".gov", ".int", ".europa.eu")

BLOCKED_DOMAINS = {
    # Соцсети, видео, платформы для блогов: нет редакции.
    "facebook.com", "instagram.com", "x.com", "twitter.com", "t.me", "vk.com",
    "ok.ru", "youtube.com", "tiktok.com", "linkedin.com", "pinterest.com",
    "reddit.com", "quora.com", "pikabu.ru", "dzen.ru", "zen.yandex.ru",
    "livejournal.com", "medium.com", "substack.com", "telegra.ph",
    # Форумы трейдеров и брокеры.
    "tradingview.com", "mql5.com", "smart-lab.ru", "stocktwits.com",
    # Криптобиржи: «новости» рынка нефти там пишутся ради трафика.
    "binance.com", "kucoin.com", "okx.com", "bybit.com", "bitget.com", "mexc.com",
    # Таблоиды и конспирология.
    "life.ru", "mk.ru", "kp.ru", "tsargrad.tv", "dailymail.co.uk", "thesun.co.uk",
    "mirror.co.uk", "express.co.uk", "dailystar.co.uk", "zerohedge.com",
    # Энциклопедия правится кем угодно и не является первоисточником.
    "wikipedia.org",
}

RATER_PROMPT = """Ты проверяешь сайты как источники фактов о нефтегазовом рынке для профессиональных аналитиков.
Для каждого домена реши, можно ли брать с него факты и цифры без дополнительной проверки.

Надёжные: информационные агентства; деловые и отраслевые СМИ с редакцией и ответственностью за публикации; ценовые и аналитические агентства; регуляторы, министерства, международные организации; биржи; сами компании (о себе); научные издания и университеты.

Ненадёжные: таблоиды и развлекательные СМИ; сайты, которые перепечатывают чужие новости без своей редакции; SEO- и ИИ-контент, сайты-однодневки; брокеры, криптобиржи и их блоги; форумы, соцсети, личные блоги и платформы для блогов; пропагандистские и конспирологические сайты; сайты, о которых ты не знаешь ничего определённого.

Сомневаешься — ставь «ненадёжный».

Ответ строго в JSON: {"ratings": [{"domain": "...", "reliable": true|false, "reason": "до 8 слов по-русски"}]} — по одной записи на каждый домен из запроса."""


@dataclass
class Verdict:
    reliable: bool
    reason: str
    rated: str = ""


def judge_rules_only(domains: list[str], trusted: set[str]) -> dict[str, Verdict]:
    """Только списки и сохранённые источники. Без LLM — для проверочного режима."""
    return {
        domain: _by_rules(domain, trusted)
        or Verdict(False, "неизвестный домен: в проверочном режиме без оценки LLM")
        for domain in domains
    }


def judge(domains: list[str], trusted: set[str]) -> dict[str, Verdict]:
    """Оценивает домены; `trusted` — домены сохранённых источников, им верим сразу."""
    verdicts = {domain: _by_rules(domain, trusted) for domain in domains}
    unknown = [domain for domain, verdict in verdicts.items() if verdict is None]
    cache = _read_cache()
    for domain in unknown:
        cached = cache.get(domain)
        if cached and date.today() - date.fromisoformat(cached.rated) < RATING_TTL:
            verdicts[domain] = cached
    to_rate = [domain for domain in unknown if verdicts[domain] is None]
    if to_rate:
        rated = _ask_model(to_rate)
        cache.update({domain: verdict for domain, verdict in rated.items() if verdict.rated})
        _write_cache(cache)
        verdicts.update(rated)
    return verdicts


def _by_rules(domain: str, trusted: set[str]) -> Verdict | None:
    if _matches(domain, BLOCKED_DOMAINS):
        return Verdict(False, "в списке ненадёжных: соцсеть, таблоид, брокер или форум")
    if _matches(domain, trusted):
        return Verdict(True, "сохранённый источник")
    if _matches(domain, TRUSTED_DOMAINS):
        return Verdict(True, "в списке надёжных")
    labels = "." + domain
    if any(labels.endswith(zone) or f"{zone}." in labels for zone in TRUSTED_ZONES):
        return Verdict(True, "официальный сайт государства или международной организации")
    return None


def _matches(domain: str, known: set[str]) -> bool:
    return any(domain == item or domain.endswith("." + item) for item in known)


def _ask_model(domains: list[str]) -> dict[str, Verdict]:
    """Спрашивает модель про пачку доменов; при любой ошибке все они ненадёжны и не кэшируются."""
    key = api_key()
    url = base_url()
    model = service_model()
    failed = {domain: Verdict(False, "не удалось оценить надёжность") for domain in domains}
    if not (key and url and model):
        return failed
    # Импорт внутри функции: `agent` сам импортирует этот модуль через новости.
    from .agent import create_completion

    try:
        response = create_completion(
            OpenAI(api_key=key, base_url=url, **openai_client_kwargs()),
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": RATER_PROMPT},
                {"role": "user", "content": json.dumps([{"domain": d} for d in domains])},
            ],
        )
        ratings = json.loads(response.choices[0].message.content)["ratings"]
    except Exception:
        return failed
    today = date.today().isoformat()
    verdicts = dict(failed)
    for rating in ratings:
        domain = str(rating.get("domain", "")).lower()
        if domain in verdicts:
            verdicts[domain] = Verdict(
                reliable=rating.get("reliable") is True,
                reason=str(rating.get("reason", ""))[:100],
                rated=today,
            )
    return verdicts


def _read_cache() -> dict[str, Verdict]:
    if not RATINGS_PATH.exists():
        return {}
    data = json.loads(RATINGS_PATH.read_text(encoding="utf-8"))
    return {domain: Verdict(**item) for domain, item in data.items()}


def _write_cache(cache: dict[str, Verdict]) -> None:
    RATINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {domain: asdict(cache[domain]) for domain in sorted(cache)}
    RATINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
