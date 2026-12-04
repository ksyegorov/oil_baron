"""Сторож проверочного режима.

Правило одно. У элемента одна дата в данных: `published` у новости и отчёта,
`knowledge_date` у модели, `as_of` у ряда. Если даты нет или она позже отсечки
сессии, элемент агенту не отдаётся. Текст и отдельные точки сторож не читает:
дату он не угадывает.

`clip_series_index` — не этот фильтр. Им прогноз берёт месяцы, которые к
отсечке уже закончились, и заново считает модель. Агенту при этом отдаётся
модель со своей `knowledge_date`, а не файл ряда.
"""

import json
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

TRACE_DETAILS = 8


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
    """День, до которого элемент что-то знает.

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


def blocked(element_date: date | None, cutoff: date) -> bool:
    """Элемент закрыт, когда даты нет или она позже отсечки сессии."""
    return element_date is None or element_date > cutoff


def check_llm(cutoff_llm: date | None, session_cutoff: date) -> tuple[bool, str]:
    if blocked(cutoff_llm, session_cutoff):
        if cutoff_llm is None:
            return False, "у выбранной модели не указан cut-off в LLMS (третья колонка)"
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


def clip_series_index(series: pd.Series, cutoff: date) -> pd.Series:
    """Оставляет месяцы, которые к отсечке уже закончились.

    Это окно для пересчёта модели, не ответ агенту. Среднее за июнь при
    отсечке 15 июня ещё не опубликовано, поэтому июнь в окно не входит.
    """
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


def _drop(reason: str, detail: str = "") -> dict:
    row = {"reason": reason}
    if detail:
        row["detail"] = detail[:200]
    return row


def _label(item: dict) -> str:
    for key in ("title", "model_id", "id"):
        text = str(item.get(key) or "").strip()
        if text:
            return text
    return ""


def _closed_error(when: date | None, cutoff: date) -> str:
    if when is None:
        return "Элемент закрыт: у него нет даты."
    return (
        f"Элемент закрыт: отсечка {cutoff.isoformat()} раньше его даты {when.isoformat()}."
    )


def filter_dated_items(
    items: list, cutoff: date, date_key: str
) -> tuple[list[dict], list[dict]]:
    """Оставляет элементы, чья дата не позже отсечки."""
    kept: list[dict] = []
    dropped: list[dict] = []
    for item in items or []:
        if not isinstance(item, dict):
            dropped.append(_drop("элемент не объект"))
            continue
        when = knowledge_end(item.get(date_key))
        if blocked(when, cutoff):
            reason = "нет даты" if when is None else "отсечка раньше даты элемента"
            dropped.append(_drop(reason, _label(item)))
            continue
        kept.append(item)
    return kept, dropped


def filter_news_payload(data: dict, cutoff: date) -> tuple[dict, list[dict]]:
    if data.get("error"):
        return data, []
    items, dropped = filter_dated_items(data.get("items") or [], cutoff, "published")
    out = dict(data)
    out["items"] = items
    return out, dropped


def filter_documents_payload(data: dict, cutoff: date) -> tuple[dict, list[dict]]:
    if data.get("error"):
        return data, []
    fragments, dropped = filter_dated_items(data.get("fragments") or [], cutoff, "published")
    out = dict(data)
    out["fragments"] = fragments
    return out, dropped


def filter_blocks(data: dict, cutoff: date, key: str) -> tuple[dict, list[dict]]:
    """Ряд и график: дата элемента — `as_of`. Поздний снимок закрывает блок целиком."""
    if data.get("error") or not data.get(key):
        return data, []
    blocks, dropped = filter_dated_items(data.get(key) or [], cutoff, "as_of")
    out = dict(data)
    out[key] = blocks
    if dropped and not blocks:
        out["error"] = _closed_error(_first_date(data.get(key) or [], "as_of", cutoff), cutoff)
    return out, dropped


def _first_date(items: list, date_key: str, cutoff: date) -> date | None:
    """Дата для текста ошибки: первая, из-за которой элемент закрыт."""
    for item in items:
        if not isinstance(item, dict):
            continue
        when = knowledge_end(item.get(date_key))
        if blocked(when, cutoff):
            return when
    return None


def filter_forecast_payload(data: dict, cutoff: date) -> tuple[dict, list[dict]]:
    return _filter_one(data, cutoff, "knowledge_date")


def filter_fetch_payload(data: dict, cutoff: date) -> tuple[dict, list[dict]]:
    return _filter_one(data, cutoff, "as_of")


def _filter_one(data: dict, cutoff: date, date_key: str) -> tuple[dict, list[dict]]:
    if data.get("error"):
        return data, []
    when = knowledge_end(data.get(date_key))
    if blocked(when, cutoff):
        reason = "нет даты" if when is None else "отсечка раньше даты элемента"
        return {"error": _closed_error(when, cutoff)}, [_drop(reason, _label(data))]
    return data, []


def admit(name: str, content: str, cutoff: date | None) -> Admitted:
    """Пропускает JSON результата. Без отсечки ничего не меняет."""
    if cutoff is None:
        return Admitted(content=content, dropped=[], trace={})
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        dropped = [_drop("ответ функции не JSON")]
        payload = {"error": "Ответ функции отклонён: в проверочном режиме нужен JSON с датой элемента."}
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
        data, dropped = filter_documents_payload(data, cutoff)
    elif name == "read_series":
        data, dropped = filter_blocks(data, cutoff, "series")
    elif name == "forecast_price":
        data, dropped = filter_forecast_payload(data, cutoff)
    elif name == "draw_chart":
        data, dropped = filter_blocks(data, cutoff, "datasets")
    elif name == "fetch_dataset":
        data, dropped = filter_fetch_payload(data, cutoff)
    text = json.dumps(data, ensure_ascii=False)
    return Admitted(content=text, dropped=dropped, trace=_trace(name, dropped) if dropped else {})


def _trace(name: str, dropped: list[dict]) -> dict:
    lines = [f"Функция `{name}`: закрыто элементов — {len(dropped)}."]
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
