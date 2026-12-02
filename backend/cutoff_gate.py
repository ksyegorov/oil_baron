"""Сторож проверочного режима: в контекст агента попадает только то, что не новее отсечки.

Защита двухслойная. Источники сами ищут и режут данные по дате отсечки.
`admit()` перепроверяет каждый JSON перед сообщением `role=tool`.

Правило одно: нет даты — нет доступа. Даты лежат в метаданных на диске
(`published` у отчёта, `as_of` у ряда, `knowledge_date` у модели, cut-off LLM
в `.env`). Сторож их не угадывает.
"""

import json
import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime, timezone

import pandas as pd

TRACE_DETAILS = 8

RU_MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
    "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
EN_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}

# Только полные даты с днём. «к 2030 году» и «ноябрь 2026» — горизонт, не след будущего.
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DOTTED = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
_RU = re.compile(r"\b(\d{1,2})\s+(" + "|".join(RU_MONTHS) + r")\s+(\d{4})\b", re.IGNORECASE)
_EN = re.compile(r"\b(" + "|".join(EN_MONTHS) + r")\s+(\d{1,2}),\s+(\d{4})\b", re.IGNORECASE)


@dataclass
class Admitted:
    content: str
    dropped: list[dict]
    trace: dict


def parse_cutoff(value) -> date | None:
    """ISO-дата. `YYYY-MM` читается как первое число месяца."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        return datetime.strptime(text[:7], "%Y-%m").date()
    except ValueError:
        return None


def knowledge_end(value) -> date | None:
    """Последний день, который артефакт мог видеть.

    `YYYY-MM` значит весь месяц: cut-off «2025-06» — это 30 июня, не 1 июня.
    Иначе модель прошла бы проверку с отсечкой 15 июня.
    """
    parsed = parse_cutoff(value)
    if parsed is None:
        return None
    text = str(value).strip() if not isinstance(value, (date, datetime)) else ""
    if len(text) == 7:
        return parsed.replace(day=monthrange(parsed.year, parsed.month)[1])
    return parsed


def parse_llm_cutoff(value) -> date | None:
    return knowledge_end(value)


def check_llm(cutoff_llm: date | None, session_cutoff: date) -> tuple[bool, str]:
    if cutoff_llm is None:
        return False, "у выбранной модели не указан cut-off в LLMS (третья колонка)"
    if cutoff_llm > session_cutoff:
        return (
            False,
            f"cut-off модели ({cutoff_llm.isoformat()}) позже отсечки сессии "
            f"({session_cutoff.isoformat()})",
        )
    return True, ""


def month_allowed(month_start: date, cutoff: date) -> bool:
    """Месяц допустим, только если он целиком закончился до отсечки."""
    month_start = month_start.replace(day=1)
    if month_start.month == 12:
        next_month = date(month_start.year + 1, 1, 1)
    else:
        next_month = date(month_start.year, month_start.month + 1, 1)
    return next_month <= cutoff


def parse_month_label(label: str) -> date | None:
    text = (label or "").strip()
    if len(text) >= 7 and text[4] == "-":
        try:
            return date(int(text[:4]), int(text[5:7]), 1)
        except ValueError:
            return None
    return None


def clip_series_points(points: list, cutoff: date) -> tuple[list[dict], list[str]]:
    kept: list[dict] = []
    reasons: list[str] = []
    for point in points or []:
        if not isinstance(point, dict):
            reasons.append("точка не объект")
            continue
        month = parse_month_label(str(point.get("x") or point.get("date") or ""))
        if month is None:
            reasons.append("точка без даты")
            continue
        if not month_allowed(month, cutoff):
            reasons.append(f"месяц {month:%Y-%m} ещё не завершён к отсечке")
            continue
        kept.append(point)
    return kept, reasons


def clip_series_index(series: pd.Series, cutoff: date) -> pd.Series:
    if series.empty:
        return series
    keep = []
    for stamp in series.index:
        if hasattr(stamp, "date"):
            month = stamp.date().replace(day=1)
        else:
            month = parse_month_label(str(stamp))
            if month is None:
                continue
        if month_allowed(month, cutoff):
            keep.append(stamp)
    return series.loc[keep]


def dates_in_text(text: str) -> list[date]:
    found: list[date] = []
    if not text:
        return found
    for match in _ISO.finditer(text):
        _add(found, int(match.group(1)), int(match.group(2)), int(match.group(3)))
    for match in _DOTTED.finditer(text):
        _add(found, int(match.group(3)), int(match.group(2)), int(match.group(1)))
    for match in _RU.finditer(text):
        _add(found, int(match.group(3)), RU_MONTHS[match.group(2).lower()], int(match.group(1)))
    for match in _EN.finditer(text):
        _add(found, int(match.group(3)), EN_MONTHS[match.group(1).lower()], int(match.group(2)))
    return found


def _add(found: list[date], year: int, month: int, day: int) -> None:
    try:
        found.append(date(year, month, day))
    except ValueError:
        return


def text_has_future_date(text: str, cutoff: date) -> bool:
    return any(item > cutoff for item in dates_in_text(text))


def _drop(reason: str, detail: str = "") -> dict:
    row = {"reason": reason}
    if detail:
        row["detail"] = detail[:200]
    return row


def _parse_datetime(text: str) -> datetime | None:
    text = (text or "").strip()
    if not text:
        return None
    if text.endswith(" UTC"):
        text = text[: -len(" UTC")]
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    parsed = parse_cutoff(text)
    if parsed is None:
        return None
    return datetime.combine(parsed, datetime.min.time(), tzinfo=timezone.utc)


def filter_news_payload(data: dict, cutoff: date) -> tuple[dict, list[dict]]:
    dropped: list[dict] = []
    items = []
    for item in data.get("items") or []:
        if not isinstance(item, dict):
            continue
        published = _parse_datetime(str(item.get("published") or ""))
        title = str(item.get("title") or "")
        if published is None:
            dropped.append(_drop("нет даты публикации", title))
            continue
        if published.date() > cutoff:
            dropped.append(_drop("позже отсечки", title))
            continue
        block = " ".join(str(item.get(key) or "") for key in ("title", "summary"))
        if text_has_future_date(block, cutoff):
            dropped.append(_drop("в тексте дата позже отсечки", title))
            continue
        items.append(item)
    out = dict(data)
    out["items"] = items
    return out, dropped


def filter_documents_payload(data: dict, cutoff: date, published_by_doc: dict[str, str]) -> tuple[dict, list[dict]]:
    dropped: list[dict] = []
    fragments = []
    for frag in data.get("fragments") or []:
        if not isinstance(frag, dict):
            continue
        title = str(frag.get("title") or "")
        doc_id = str(frag.get("document_id") or "")
        published = knowledge_end(published_by_doc.get(doc_id)) if doc_id else None
        if published is None:
            dropped.append(_drop("у отчёта нет даты публикации", title))
            continue
        if published > cutoff:
            dropped.append(_drop("отчёт новее отсечки", title))
            continue
        if text_has_future_date(str(frag.get("text") or ""), cutoff):
            dropped.append(_drop("в фрагменте дата позже отсечки", title))
            continue
        fragments.append(frag)
    out = dict(data)
    out["fragments"] = fragments
    return out, dropped


def _clip_blocks(blocks: list, cutoff: date) -> tuple[list[dict], list[dict]]:
    dropped: list[dict] = []
    kept = []
    for block in blocks or []:
        if not isinstance(block, dict):
            continue
        label = str(block.get("title") or block.get("id") or "")
        as_of = parse_cutoff(block.get("as_of"))
        if as_of is None:
            dropped.append(_drop("у ряда нет даты снимка as_of", label))
            continue
        points, reasons = clip_series_points(block.get("points") or [], cutoff)
        for reason in reasons:
            dropped.append(_drop(reason, label))
        if not points:
            dropped.append(_drop("ряд пуст после обрезки", label))
            continue
        block = dict(block)
        block["points"] = points
        block["start"] = points[0].get("x") or points[0].get("date")
        block["end"] = points[-1].get("x") or points[-1].get("date")
        if as_of > cutoff:
            block["snapshot_after_cutoff"] = True
        kept.append(block)
    return kept, dropped


def filter_series_payload(data: dict, cutoff: date) -> tuple[dict, list[dict]]:
    series, dropped = _clip_blocks(data.get("series") or [], cutoff)
    out = dict(data)
    out["series"] = series
    return out, dropped


def filter_forecast_payload(data: dict, cutoff: date) -> tuple[dict, list[dict]]:
    if data.get("error"):
        return data, []
    knowledge = knowledge_end(data.get("knowledge_date"))
    if knowledge is None:
        return {"error": "У модели нет knowledge_date. В проверочном режиме она недоступна."}, [
            _drop("нет knowledge_date", str(data.get("model_id") or ""))
        ]
    if knowledge > cutoff:
        return {"error": "Дата знаний модели позже отсечки сессии."}, [
            _drop("модель новее отсечки", str(data.get("model_id") or ""))
        ]
    last = parse_month_label(str((data.get("last") or {}).get("date") or ""))
    if last is None or not month_allowed(last, cutoff):
        return {"error": "Последняя точка ряда недоступна на дату отсечки."}, [
            _drop("последняя точка ряда позже допустимого месяца")
        ]
    return data, []


def filter_chart_payload(data: dict, cutoff: date) -> tuple[dict, list[dict]]:
    if not data.get("datasets"):
        return data, []
    blocks, dropped = _clip_blocks(data.get("datasets") or [], cutoff)
    out = dict(data)
    out["datasets"] = blocks
    return out, dropped


def filter_fetch_payload(data: dict, cutoff: date) -> tuple[dict, list[dict]]:
    if data.get("error"):
        return data, []
    blocks, dropped = _clip_blocks([data], cutoff)
    if not blocks:
        return {"error": "Скачанный ряд не прошёл сторож отсечки."}, dropped
    return blocks[0], dropped


def admit(name: str, content: str, cutoff: date | None, *, published_by_doc: dict[str, str] | None = None) -> Admitted:
    """Пропускает JSON результата. Без отсечки ничего не меняет."""
    if cutoff is None:
        return Admitted(content=content, dropped=[], trace={})
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        dropped = [_drop("ответ функции не JSON")]
        payload = {"error": "Ответ функции отклонён: в проверочном режиме нужен JSON с датами."}
        return Admitted(
            content=json.dumps(payload, ensure_ascii=False),
            dropped=dropped,
            trace=_trace(name, dropped),
        )
    if not isinstance(data, dict):
        dropped = [_drop("ответ функции не объект")]
        return Admitted(
            content=json.dumps({"error": "Ответ функции отклонён сторожем."}, ensure_ascii=False),
            dropped=dropped,
            trace=_trace(name, dropped),
        )
    dropped: list[dict] = []
    if name == "search_news":
        data, dropped = filter_news_payload(data, cutoff)
    elif name == "search_documents":
        data, dropped = filter_documents_payload(data, cutoff, published_by_doc or {})
    elif name == "read_series":
        data, dropped = filter_series_payload(data, cutoff)
    elif name == "forecast_price":
        data, dropped = filter_forecast_payload(data, cutoff)
    elif name == "draw_chart":
        data, dropped = filter_chart_payload(data, cutoff)
    elif name == "fetch_dataset":
        data, dropped = filter_fetch_payload(data, cutoff)
    elif name in ("request_resource", "request_model_load"):
        pass
    elif text_has_future_date(content, cutoff):
        data = {"error": "Ответ функции содержит дату позже отсечки и отклонён."}
        dropped = [_drop("в ответе дата позже отсечки")]
    text = json.dumps(data, ensure_ascii=False)
    return Admitted(content=text, dropped=dropped, trace=_trace(name, dropped) if dropped else {})


def _trace(name: str, dropped: list[dict]) -> dict:
    lines = [f"Функция `{name}`: отсечено элементов — {len(dropped)}."]
    for row in dropped[:TRACE_DETAILS]:
        detail = row.get("detail") or ""
        lines.append(f"- {row['reason']}" + (f": {detail}" if detail else ""))
    if len(dropped) > TRACE_DETAILS:
        lines.append(f"- … ещё {len(dropped) - TRACE_DETAILS}")
    return {
        "kind": "gate",
        "title": "Сторож отсечки",
        "name": name,
        "count": len(dropped),
        "text": "\n".join(lines),
        "dropped": dropped[:20],
    }


def llm_rejection_message(
    session_cutoff: date,
    model_label: str,
    model_cutoff: date | None,
    candidates: list[tuple[str, date | None]],
) -> str:
    lines = [
        f"**Проверочный режим.** Отсечка сессии: **{session_cutoff.isoformat()}**.",
        "",
    ]
    if model_cutoff is None:
        lines.append(
            f"У модели «{model_label}» не указан cut-off (третья колонка в `LLMS`). "
            "Модель не вызывается: её обучающие данные могут включать будущее относительно отсечки."
        )
    else:
        lines.append(
            f"У модели «{model_label}» cut-off **{model_cutoff.isoformat()}**, "
            "это позже отсечки сессии. Модель не вызывается."
        )
    ok = [
        f"«{label}» (cut-off {cut.isoformat()})"
        for label, cut in candidates
        if cut is not None and cut <= session_cutoff
    ]
    lines.append("")
    if ok:
        lines.append("Подходящие модели из `LLMS`:")
        lines.extend(f"- {item}" for item in ok)
        lines.append("")
        lines.append("Выберите одну из них в **Настройках** или добавьте в `.env` модель с более ранним cut-off.")
    else:
        lines.append(
            "В `LLMS` нет модели с известным cut-off не позже отсечки. "
            "Добавьте строку с третьей колонкой `YYYY-MM` по данным провайдера."
        )
    return "\n".join(lines)
