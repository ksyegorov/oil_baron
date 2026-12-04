"""Проверка чисел в ответе по материалам этого хода.

Модель помечает каждое число тегом. Дата — календарь, факт — ссылка на
конкретный фрагмент, новость, точку ряда, прогноз или реплику пользователя,
расчёт — формула из уже указанных чисел, пункт списка — номер с единицы
подряд. Код сверяет тег с JSON хода, а не ищет похожую десятичную во всём
тексте: так цена не проходит за дату, а цифра чужого месяца — за нужную точку.

В сессии остаются теги. Экран показывает дату словами, у факта и новости —
знак «*», у расчёта — формулу и вход каждого числа, у пункта — саму цифру.
Число, которое проверка не приняла, остаётся в тексте и красится красным.
У новости по наведению виден адрес и по нажатию он открывается. У отчёта
и CSV по наведению видны имя файла и страница или номер строки, нажатие
ничего не открывает.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

# Короткий контракт для просьбы ответить и для примечаний к поиску.
# Полные правила — в data/system_prompt.md, чтобы их можно было править текстом.
CONTRACT = (
    "Каждое число — в теге. "
    "Дата: <date>2026</date>, <date>2026-10</date> или <date>2026-10-15</date>. "
    'Факт: <fact ref="doc:id:страница">число</fact>, '
    'либо ref="news:ссылка", ref="series:id:YYYY-MM", ref="forecast:id", ref="user". '
    'Расчёт: <calc expr="106.8 - 105.6">1.2</calc>. '
    "В формуле только уже указанные факты и более ранние расчёты. "
    "Пункт списка: <item>1</item>. Номера с 1 подряд, новый список снова с 1. "
    "Новость: <news>адрес из link</news>. Адрес вне тега не пиши. "
    "Экран поставит *: у новости по наведению адрес, у файла — имя и страница или строка. "
    "Страницу и имя файла в текст не копируй. Счёт в предложении пиши словами."
)

_MONTHS = (
    "",
    "январь",
    "февраль",
    "март",
    "апрель",
    "май",
    "июнь",
    "июль",
    "август",
    "сентябрь",
    "октябрь",
    "ноябрь",
    "декабрь",
)
_MONTHS_GEN = (
    "",
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)

# Группы: 1 дата, 2–3 факт, 4–5 расчёт, 6 номер пункта, 7 новость.
# Адрес живёт внутри тега: в пути статьи есть год и номер, и проверка
# цифр не должна принять их за данные.
_FORMED = re.compile(
    r"<date>\s*([^<]*?)\s*</date>"
    r'|<fact\s+ref="([^"]*)"\s*>\s*([^<]*?)\s*</fact>'
    r'|<calc\s+expr="([^"]*)"\s*>\s*([^<]*?)\s*</calc>'
    r"|<item>\s*([^<]*?)\s*</item>"
    r"|<news>\s*([^<]*?)\s*</news>",
    re.IGNORECASE,
)
_BROKEN = re.compile(r"</?(?:date|fact|calc|item|news)\b[^>]*>", re.IGNORECASE)
_UNCLOSED = re.compile(r"<(?:date|fact|calc|item|news)\b[^>]*$", re.IGNORECASE)
_ITEM = re.compile(r"[1-9]\d*")
_NUMBER = re.compile(r"(?<!\d)\d+(?:[.,]\d+)?(?!\d)")
_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[()+*/\-]")
_OPENERS = (
    "<date",
    "</date",
    "<fact",
    "</fact",
    "<calc",
    "</calc",
    "<item",
    "</item",
    "<news",
    "</news",
)

_INJECTED = (
    "Проверка",
    "Функции больше",
    "Это был служебный",
)


@dataclass(frozen=True)
class Issue:
    start: int
    end: int
    token: str
    reason: str


@dataclass
class Audit:
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class DocMat:
    document_id: str
    title: str
    filename: str
    page: int
    source_url: str
    numbers: tuple[str, ...]


@dataclass(frozen=True)
class NewsMat:
    source: str
    title: str
    link: str
    published: str
    numbers: tuple[str, ...]


@dataclass(frozen=True)
class SeriesMat:
    dataset_id: str
    title: str
    source: str
    points: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class ForecastMat:
    model_id: str
    title: str
    source: str
    interval: str
    by_date: dict[str, tuple[str, ...]]
    interval_numbers: tuple[str, ...]


@dataclass
class Materials:
    docs: list[DocMat] = field(default_factory=list)
    news: list[NewsMat] = field(default_factory=list)
    series: list[SeriesMat] = field(default_factory=list)
    forecasts: list[ForecastMat] = field(default_factory=list)


@dataclass(frozen=True)
class Accepted:
    """Число, которое уже можно подставлять в следующую формулу."""

    kind: str
    written: str
    citation: str


def question_of(messages: list | None) -> str:
    """Последняя реплика пользователя, без служебных просьб графа."""
    for message in reversed(messages or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content") or ""
        if not isinstance(content, str) or not content.strip():
            continue
        if content.startswith(_INJECTED):
            continue
        return content
    return ""


def audit(
    text: str,
    *,
    trace: list | None = None,
    messages: list | None = None,
    user_text: str = "",
) -> Audit:
    """Каждое число либо тег, либо ошибка. Ссылка сверяется с материалом хода."""
    raw = text or ""
    materials = load_materials(trace=trace, messages=messages)
    formed = list(_FORMED.finditer(raw))
    broken = _broken_spans(raw, formed)
    issues = [
        Issue(start, end, raw[start:end], "кривой тег")
        for start, end in broken
    ]
    masked = _mask(raw, [match.span() for match in formed] + broken)
    issues.extend(
        Issue(match.start(), match.end(), match.group(0), "число вне тега")
        for match in _NUMBER.finditer(masked)
    )
    accepted: list[Accepted] = []
    # Следующий принятый номер пункта. Единица начинает список заново.
    next_item = [1]
    for match in formed:
        issue = _check_tag(raw, match, materials, user_text, accepted, next_item)
        if issue is not None:
            issues.append(issue)
    issues.sort(key=lambda item: (item.start, item.end))
    return Audit(issues)


def notes(result: Audit) -> str:
    """Замечания для одной доработки. Длинный тег обрезается."""
    lines = []
    for issue in result.issues[:12]:
        token = " ".join(issue.token.split())
        if len(token) > 80:
            token = token[:80].rstrip() + "…"
        lines.append(f"- {token}: {issue.reason}")
    return "\n".join(lines)


def as_step(result: Audit, text: str) -> dict:
    """Шаг хода. Удачный ответ тоже его пишет: видно, что проверка была."""
    if result.ok:
        body = (
            "Все указанные числа подтверждены."
            if _NUMBER.search(text or "")
            else "В ответе нет чисел."
        )
    else:
        body = notes(result) or "Числа не подтверждены."
    return {
        "kind": "audit",
        "title": "Проверка цифр",
        "ok": result.ok,
        "text": body,
        "issues": [
            {"token": " ".join(issue.token.split())[:200], "reason": issue.reason}
            for issue in result.issues
        ],
    }


def visible(
    text: str,
    *,
    trace: list | None = None,
    messages: list | None = None,
    user_text: str = "",
    partial: bool = False,
) -> str:
    """Теги становятся текстом. Неподтверждённое число красится, хвост тега прячется.

    `user_text` нужен сверке `<fact ref="user">`: без вопроса это число
    выглядело бы неподтверждённым, хотя в реплике оно есть.
    """
    raw = text or ""
    if partial:
        raw, _held = hold_partial(raw)
    if not raw:
        return ""
    shelf = load_materials(trace=trace, messages=messages)
    checked = audit(raw, trace=trace, messages=messages, user_text=user_text)
    if "<" not in raw and checked.ok:
        return raw
    return render(raw, shelf, checked.issues)


def hold_partial(text: str) -> tuple[str, str]:
    """Прячет хвост, который ещё может дописаться до тега даты, факта или расчёта."""
    raw = text or ""
    lower = raw.lower()
    last = -1
    name = ""
    for opener in ("<date", "<fact", "<calc", "<item", "<news"):
        pos = lower.rfind(opener)
        if pos > last:
            last = pos
            name = opener[1:]
    if last >= 0 and f"</{name}>" not in lower[last:]:
        return raw[:last], raw[last:]
    hold = 0
    for opener in _OPENERS:
        limit = min(len(opener), len(lower))
        for size in range(1, limit + 1):
            if lower.endswith(opener[:size]):
                hold = max(hold, size)
    if hold:
        return raw[:-hold], raw[-hold:]
    return raw, ""


def render(
    text: str,
    materials: Materials | None = None,
    issues: list[Issue] | None = None,
) -> str:
    """Дата словами, факт с источником, расчёт отдельным блоком.

    Проблемный фрагмент проверки оборачивается в красную пометку.
    У расчёта красится результат, а не вся формула: блок остаётся markdown.
    """
    raw = text or ""
    shelf = materials or Materials()
    problems = list(issues or [])
    accepted: list[Accepted] = []
    pieces: list[str] = []
    cursor = 0
    for match in _FORMED.finditer(raw):
        # Чужой тег модели остаётся текстом: знак «*» и красная цифра — HTML ответа.
        pieces.append(_paint_plain(raw[cursor : match.start()], cursor, problems))
        shown = _render_tag(match, shelf, accepted)
        if _overlaps(match.start(), match.end(), problems):
            # У непринятого факта нет источника: подпись «из вопроса» была бы ложью.
            if match.group(2) is not None:
                shown = _escape(match.group(3).strip())
            shown = _mark_unconfirmed(shown)
        pieces.append(shown)
        cursor = match.end()
    pieces.append(_paint_plain(raw[cursor:], cursor, problems))
    return "".join(pieces)


def _overlaps(start: int, end: int, issues: list[Issue]) -> bool:
    return any(issue.start < end and start < issue.end for issue in issues)


def _paint_plain(fragment: str, abs_start: int, issues: list[Issue]) -> str:
    """Экранирует кусок и красит числа, которые проверка не приняла."""
    if not fragment:
        return ""
    if not issues:
        return _escape(fragment)
    pieces: list[str] = []
    cursor = 0
    for match in _NUMBER.finditer(fragment):
        start = abs_start + match.start()
        end = abs_start + match.end()
        pieces.append(_escape(fragment[cursor : match.start()]))
        token = _escape(match.group(0))
        if any(issue.start <= start and end <= issue.end for issue in issues):
            token = f'<span class="unconfirmed">{token}</span>'
        pieces.append(token)
        cursor = match.end()
    pieces.append(_escape(fragment[cursor:]))
    return "".join(pieces)


def _mark_unconfirmed(rendered: str) -> str:
    """Красит показанное число. У формулы — только результат в жирном."""
    if rendered.startswith("\n\n**"):
        end = rendered.find("**", 4)
        if end > 4:
            return (
                '\n\n**<span class="unconfirmed">'
                + rendered[4:end]
                + "</span>**"
                + rendered[end + 2 :]
            )
    return f'<span class="unconfirmed">{rendered}</span>'


def load_materials(
    *,
    trace: list | None = None,
    messages: list | None = None,
) -> Materials:
    """JSON результатов инструментов. Ошибка разбора одного шага остальные не глушит."""
    mats = Materials()
    blobs: list[str] = []
    for step in trace or []:
        if isinstance(step, dict) and step.get("kind") == "result":
            blobs.append(str(step.get("content") or ""))
    for message in messages or []:
        if isinstance(message, dict) and message.get("role") == "tool":
            blobs.append(str(message.get("content") or ""))
    for blob in blobs:
        _absorb(mats, blob)
    return mats


def _check_tag(
    text,
    match,
    materials,
    user_text,
    accepted: list[Accepted],
    next_item: list[int],
) -> Issue | None:
    token = text[match.start() : match.end()]
    if match.group(1) is not None:
        if _parse_date(match.group(1)) is None:
            return Issue(match.start(), match.end(), token, "это не дата")
        return None
    if match.group(6) is not None:
        return _check_item(token, match, next_item)
    if match.group(7) is not None:
        return _check_news(token, match, materials)
    if match.group(2) is not None:
        body = match.group(3).strip()
        if _decimal(body) is None:
            return Issue(match.start(), match.end(), token, "в теге нет числа")
        citation, reason = _fact(match.group(2), body, materials, user_text)
        if reason:
            return Issue(match.start(), match.end(), token, reason)
        accepted.append(Accepted("fact", body, citation))
        return None
    body = match.group(5).strip()
    expr = match.group(4).strip()
    if _decimal(body) is None:
        return Issue(match.start(), match.end(), token, "в теге нет числа")
    try:
        computed, used = _eval_expr(expr)
    except ValueError as exc:
        return Issue(match.start(), match.end(), token, str(exc))
    matched = [
        number
        for number in used
        if any(_same_written(number, item.written) for item in accepted)
    ]
    literals = [number for number in used if number not in matched]
    # «2» в (a + b) / 2 — длина формулы, не рыночная цифра.
    # Другое свободное число по-прежнему не проходит.
    if literals and not _literals_are_count(literals, len(matched)):
        return Issue(
            match.start(),
            match.end(),
            token,
            "в формуле есть число, которого нет среди фактов",
        )
    places = _places(body)
    if _rounded(computed, places) != _rounded(_decimal(body), places):
        return Issue(match.start(), match.end(), token, "формула не сходится")
    accepted.append(Accepted("calc", body, "расчёт выше"))
    return None


def _check_news(token: str, match, materials: Materials) -> Issue | None:
    """Адрес новости — поле link этого хода, целиком. Чужой адрес не проходит."""
    link = match.group(7).strip()
    if not link:
        return Issue(match.start(), match.end(), token, "в теге нет адреса")
    if not any(row.link.strip() == link for row in materials.news):
        return Issue(match.start(), match.end(), token, "нет новости с этой ссылкой")
    return None


def _check_item(token: str, match, next_item: list[int]) -> Issue | None:
    """Номер пункта — целое с 1 подряд. Единица начинает новый список.

    Цена и год сюда не входят: 80 и 2026 не продолжают 1, 2, 3.
    Отклонённый номер ожидание не сдвигает. В формулу пункт не попадает.
    """
    body = match.group(6).strip()
    if not _ITEM.fullmatch(body):
        return Issue(match.start(), match.end(), token, "это не номер пункта")
    number = int(body)
    if number != 1 and number != next_item[0]:
        return Issue(match.start(), match.end(), token, "номер пункта не по порядку")
    next_item[0] = number + 1
    return None


def _fact(ref: str, body: str, materials: Materials, user_text: str) -> tuple[str, str]:
    parsed = _parse_ref(ref.strip())
    if parsed is None:
        return "", "ссылка факта не разобрана"
    kind = parsed[0]
    if kind == "user":
        if _hits(body, _numbers(user_text)):
            return "из вопроса", ""
        return "", "этого числа нет в вопросе"
    if kind == "doc":
        rows = [
            row
            for row in materials.docs
            if row.document_id == parsed[1] and row.page == parsed[2]
        ]
        if not rows:
            return "", "нет такого фрагмента"
        if not any(_hits(body, row.numbers) for row in rows):
            return "", "в указанном фрагменте этого числа нет"
        return _cite_doc(rows[0]), ""
    if kind == "news":
        rows = [row for row in materials.news if row.link.strip() == parsed[1].strip()]
        if not rows:
            return "", "нет новости с этой ссылкой"
        if not any(_hits(body, row.numbers) for row in rows):
            return "", "в этой новости этого числа нет"
        return _cite_news(rows[0]), ""
    if kind == "series":
        rows = [row for row in materials.series if row.dataset_id == parsed[1]]
        if not rows:
            return "", "нет такого ряда"
        month = parsed[2]
        if not any(month in row.points for row in rows):
            return "", "в ряде нет этого месяца"
        if not any(_hits(body, row.points.get(month) or ()) for row in rows):
            return "", "в этой точке ряда другого числа"
        return _cite_series(rows[0], month), ""
    rows = [row for row in materials.forecasts if row.model_id == parsed[1]]
    if not rows:
        return "", "нет такого прогноза"
    label = _forecast_label(rows[0], body)
    if not label:
        return "", "в этом прогнозе этого числа нет"
    return _cite_forecast(rows[0], label), ""


def _render_tag(match, materials: Materials, accepted: list[Accepted]) -> str:
    if match.group(1) is not None:
        shown = _render_date(match.group(1))
        if _parse_date(match.group(1)) is not None:
            return shown
        return _escape(match.group(0))
    if match.group(2) is not None:
        body = match.group(3).strip()
        ref = match.group(2).strip()
        if _decimal(body) is None:
            return _escape(match.group(0))
        # «user» не с чем сверять на экране: вопрос сюда не передан.
        # Сверка числа с репликой уже сделана в audit, подпись одна.
        if ref == "user":
            citation = "из вопроса"
        else:
            citation, reason = _fact(ref, body, materials, "")
            if reason or not citation:
                return _escape(body)
        accepted.append(Accepted("fact", body, citation))
        return f"{_escape(body)} ({citation})"
    if match.group(6) is not None:
        body = match.group(6).strip()
        if _ITEM.fullmatch(body):
            return body
        return _escape(match.group(0))
    if match.group(7) is not None:
        link = match.group(7).strip()
        rows = [row for row in materials.news if row.link.strip() == link]
        if not rows:
            return _web_mark(link) if link else _escape(match.group(0))
        return _web_mark(rows[0].link.strip())
    body = match.group(5).strip()
    expr = match.group(4).strip()
    block = _render_calc(expr, body, accepted)
    accepted.append(Accepted("calc", body, "расчёт выше"))
    return block


def _render_calc(expr: str, result: str, accepted: list[Accepted]) -> str:
    lines = [f"\n\n**{_escape(result)}** = {_escape(expr)}"]
    seen: set[str] = set()
    try:
        _computed, used = _eval_expr(expr)
    except ValueError:
        used = [match.group(0) for match in _NUMBER.finditer(expr)]
    for number in used:
        if number in seen:
            continue
        seen.add(number)
        if _literals_are_count([number], len(used) - used.count(number)):
            lines.append(f"- {number} — число слагаемых")
            continue
        citation = _citation_for(number, accepted)
        lines.append(f"- {_escape(number)} — {citation or 'нет источника'}")
    return "\n".join(lines) + "\n\n"


def _literals_are_count(literals: list[str], matched_count: int) -> bool:
    """Делитель среднего — сколько фактов в этой формуле, и ничего больше."""
    if matched_count < 2:
        return False
    for token in literals:
        value = _decimal(token)
        if value is None or _places(token) != 0 or value != Decimal(matched_count):
            return False
    return True


def _citation_for(number: str, accepted: list[Accepted]) -> str:
    found_fact = ""
    found_calc = ""
    for item in accepted:
        if not _same_written(number, item.written):
            continue
        if item.kind == "fact":
            found_fact = item.citation
        else:
            found_calc = item.citation or "расчёт выше"
    return found_fact or found_calc


def _forecast_label(row: ForecastMat, body: str) -> str:
    if _hits(body, row.interval_numbers):
        return "interval"
    for when, numbers in row.by_date.items():
        if _hits(body, numbers):
            return when
    return ""


def _hits(claimed: str, numbers: tuple[str, ...] | list[str]) -> bool:
    return any(_same_magnitude(claimed, item) for item in numbers)


def _cite_doc(row: DocMat) -> str:
    name = row.filename.strip() or row.title.strip() or row.document_id or "файл"
    hint = f"{name}, стр. {row.page}" if row.page else name
    return _file_mark(hint)


def _cite_news(row: NewsMat) -> str:
    """У числа из новости только знак. Издание и дата в скобках не пишутся."""
    link = row.link.strip()
    if not link:
        return ""
    return _web_mark(link)


def _web_mark(url: str) -> str:
    """Знак «*» с переходом. Полный адрес — во всплывающей подсказке.

    Звезда записана сущностью: одиночная `*` в markdown стала бы курсивом
    между двумя такими знаками. Адрес в атрибутах экранирован.
    """
    safe = _attr(url.strip())
    return f'<a class="src-link" href="{safe}" title="{safe}">&#42;</a>'


def _file_mark(hint: str) -> str:
    """Знак «*» без перехода: имя файла и страница или строка CSV."""
    return f'<span class="src-file" title="{_attr(hint)}">&#42;</span>'


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _attr(text: str) -> str:
    return _escape(text).replace('"', "&quot;")


def _cite_series(row: SeriesMat, month: str) -> str:
    filename, line = _csv_row(row.dataset_id, month)
    name = filename or row.title.strip() or row.dataset_id or "файл"
    hint = f"{name}, строка {line}" if line else name
    return _file_mark(hint)


def _csv_row(dataset_id: str, month: str) -> tuple[str, int | None]:
    """Имя CSV и номер строки месяца. Каталог рядов открывается только отсюда."""
    try:
        from . import forecast

        return forecast.csv_row(dataset_id, month)
    except (ValueError, OSError):
        return "", None


def _cite_forecast(row: ForecastMat, label: str) -> str:
    bits = [row.title or row.model_id]
    if label == "interval":
        bits.append(f"интервал {row.interval}".strip())
    elif label:
        bits.append(_render_date(label))
    text = ", ".join(bit for bit in bits if bit)
    if row.source:
        text += f", {row.source}"
    return _escape(text)


def _render_date(body: str) -> str:
    parsed = _parse_date(body)
    if parsed is None:
        return (body or "").strip()
    if len(parsed) == 4:
        return parsed
    year, month = int(parsed[:4]), int(parsed[5:7])
    if len(parsed) == 7:
        return f"{_MONTHS[month]} {year}"
    day = int(parsed[8:10])
    return f"{day} {_MONTHS_GEN[month]} {year}"


def _render_published(value: str) -> str:
    head = (value or "").strip()[:10]
    if _parse_date(head) and len(head) == 10:
        return _render_date(head)
    return (value or "").strip()


def _parse_date(body: str) -> str | None:
    raw = (body or "").strip()
    if re.fullmatch(r"\d{4}", raw):
        year = int(raw)
        return raw if 1900 <= year <= 2100 else None
    if re.fullmatch(r"\d{4}-\d{2}", raw):
        year, month = int(raw[:4]), int(raw[5:])
        if 1900 <= year <= 2100 and 1 <= month <= 12:
            return raw
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        try:
            date.fromisoformat(raw)
        except ValueError:
            return None
        year = int(raw[:4])
        return raw if 1900 <= year <= 2100 else None
    return None


def _parse_ref(ref: str) -> tuple | None:
    if ref == "user":
        return ("user",)
    if ref.startswith("news:"):
        link = ref[5:]
        return ("news", link) if link else None
    if ref.startswith("forecast:"):
        model_id = ref[len("forecast:") :].strip()
        return ("forecast", model_id) if model_id else None
    doc = re.fullmatch(r"doc:(.+):(\d+)", ref)
    if doc:
        return ("doc", doc.group(1), int(doc.group(2)))
    series = re.fullmatch(r"series:(.+):(\d{4}-\d{2})", ref)
    if series:
        return ("series", series.group(1), series.group(2))
    return None


def _broken_spans(text: str, formed: list) -> list[tuple[int, int]]:
    covered = [match.span() for match in formed]
    spans = []
    for match in _BROKEN.finditer(text):
        if _inside(match.span(), covered):
            continue
        spans.append(match.span())
        covered.append(match.span())
    tail = _UNCLOSED.search(text)
    if tail and not _inside(tail.span(), covered):
        spans.append(tail.span())
    return spans


def _inside(span: tuple[int, int], covered: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(left <= start and end <= right for left, right in covered)


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for index in range(start, min(end, len(chars))):
            chars[index] = " "
    return "".join(chars)


def _absorb(mats: Materials, blob: str) -> None:
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return
    if not isinstance(data, dict):
        return
    for row in data.get("fragments") or []:
        if isinstance(row, dict) and row.get("document_id"):
            mats.docs.append(_doc(row))
    for row in data.get("items") or []:
        if isinstance(row, dict) and (row.get("link") or row.get("source")):
            mats.news.append(_news(row))
    for row in list(data.get("series") or []) + list(data.get("datasets") or []):
        _take_series(mats, row)
    if data.get("dataset_id") and isinstance(data.get("points"), list):
        _take_series(
            mats,
            {
                "id": data.get("dataset_id"),
                "title": data.get("title") or "",
                "source": data.get("source") or "",
                "points": data.get("points"),
            },
        )
    if data.get("model_id") and (data.get("points") or data.get("last")):
        mats.forecasts.append(_forecast(data))


def _doc(row: dict) -> DocMat:
    try:
        page = int(row.get("page"))
    except (TypeError, ValueError):
        page = 0
    return DocMat(
        document_id=str(row.get("document_id") or ""),
        title=str(row.get("title") or ""),
        filename=str(row.get("filename") or ""),
        page=page,
        source_url=str(row.get("source_url") or ""),
        numbers=_numbers(str(row.get("text") or "")),
    )


def _news(row: dict) -> NewsMat:
    blob = f"{row.get('title') or ''} {row.get('summary') or ''}"
    return NewsMat(
        source=str(row.get("source") or ""),
        title=str(row.get("title") or ""),
        link=str(row.get("link") or ""),
        published=str(row.get("published") or ""),
        numbers=_numbers(blob),
    )


def _take_series(mats: Materials, row) -> None:
    if not isinstance(row, dict):
        return
    dataset_id = str(row.get("id") or row.get("dataset_id") or "").strip()
    if not dataset_id:
        return
    points: dict[str, tuple[str, ...]] = {}
    for point in row.get("points") or []:
        if not isinstance(point, dict):
            continue
        month = str(point.get("x") or point.get("date") or "")
        if not re.fullmatch(r"\d{4}-\d{2}", month):
            continue
        numbers = tuple(_json_numbers(point.get("y")))
        if numbers:
            points[month] = numbers
    mats.series.append(
        SeriesMat(
            dataset_id=dataset_id,
            title=str(row.get("title") or row.get("name") or ""),
            source=str(row.get("source") or ""),
            points=points,
        )
    )


def _forecast(data: dict) -> ForecastMat:
    by_date: dict[str, list[str]] = {}
    for point in data.get("points") or []:
        if not isinstance(point, dict):
            continue
        when = str(point.get("date") or "")
        numbers: list[str] = []
        for key in ("forecast", "lower", "upper"):
            numbers.extend(_json_numbers(point.get(key)))
        if when and numbers:
            by_date.setdefault(when, []).extend(numbers)
    last = data.get("last") if isinstance(data.get("last"), dict) else {}
    when = str(last.get("date") or "")
    last_numbers = _json_numbers(last.get("price"))
    if when and last_numbers:
        by_date.setdefault(when, []).extend(last_numbers)
    interval = str(data.get("interval") or "")
    return ForecastMat(
        model_id=str(data.get("model_id") or ""),
        title=str(data.get("title") or ""),
        source=str(data.get("source") or ""),
        interval=interval,
        by_date={key: tuple(value) for key, value in by_date.items()},
        interval_numbers=_numbers(interval),
    )


def _numbers(text: str) -> tuple[str, ...]:
    return tuple(match.group(0) for match in _NUMBER.finditer(text or ""))


def _json_numbers(value) -> list[str]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, str):
        return list(_numbers(value))
    if isinstance(value, int):
        return [str(value)]
    if isinstance(value, float):
        text = format(value, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return [text] if text else []
    return []


def _eval_expr(expr: str) -> tuple[Decimal, list[str]]:
    """Сложение, вычитание, умножение, деление и скобки. Чужой знак — ошибка."""
    if not expr.strip():
        raise ValueError("формула пустая")
    tokens = [match.group(0) for match in _TOKEN.finditer(expr)]
    if _TOKEN.sub("", expr).strip():
        raise ValueError("в формуле лишние знаки")
    numbers: list[str] = []
    pos = 0

    def peek() -> str:
        return tokens[pos] if pos < len(tokens) else ""

    def eat() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("формула обрывается")
        token = tokens[pos]
        pos += 1
        return token

    def parse_expr() -> Decimal:
        value = parse_term()
        while peek() in ("+", "-"):
            op = eat()
            right = parse_term()
            value = value + right if op == "+" else value - right
        return value

    def parse_term() -> Decimal:
        value = parse_factor()
        while peek() in ("*", "/"):
            op = eat()
            right = parse_factor()
            if op == "/":
                if right == 0:
                    raise ValueError("деление на ноль")
                value = value / right
            else:
                value = value * right
        return value

    def parse_factor() -> Decimal:
        if peek() == "-":
            eat()
            return -parse_factor()
        if peek() == "+":
            eat()
            return parse_factor()
        if peek() == "(":
            eat()
            value = parse_expr()
            if peek() != ")":
                raise ValueError("формула не разбирается")
            eat()
            return value
        token = peek()
        if not token or not token[0].isdigit():
            raise ValueError("формула не разбирается")
        eat()
        number = _decimal(token)
        if number is None:
            raise ValueError("формула не разбирается")
        numbers.append(token)
        return number

    value = parse_expr()
    if pos != len(tokens):
        raise ValueError("формула не разбирается")
    return value, numbers


def _same_magnitude(claimed: str, source: str) -> bool:
    """Хвост и перевод тысяч ↔ миллионов. Знак источника не обязателен."""
    target = _decimal(claimed)
    origin = _decimal(source)
    if target is None or origin is None:
        return False
    places = _places(claimed)
    wanted = _rounded(abs(target), places)
    for scaled in (abs(origin), abs(origin) / Decimal(1000), abs(origin) * Decimal(1000)):
        if _rounded(scaled, places) == wanted:
            return True
    return False


def _same_written(left: str, right: str) -> bool:
    """Совпадение входа формулы с уже указанным фактом, без перевода единиц."""
    first = _decimal(left)
    second = _decimal(right)
    if first is None or second is None:
        return False
    places = max(_places(left), _places(right))
    return _rounded(abs(first), places) == _rounded(abs(second), places)


def _decimal(number: str) -> Decimal | None:
    try:
        return Decimal(str(number).replace(",", ".").replace("−", "-"))
    except (InvalidOperation, ValueError):
        return None


def _places(number: str) -> int:
    normalized = str(number).replace(",", ".").lstrip("+-").lstrip("−")
    if "." not in normalized:
        return 0
    return len(normalized.split(".", 1)[1])


def _rounded(value: Decimal, places: int) -> Decimal:
    quantum = Decimal(1).scaleb(-places)
    return value.quantize(quantum, rounding=ROUND_HALF_UP)
