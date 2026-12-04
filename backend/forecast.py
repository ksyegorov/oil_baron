"""Прогноз цены: ряды, модели и функция `forecast_price` для агента.

Агент не сканирует текст вопроса ключевыми словами. Он видит описание функции и сам
решает, когда считать путь цены или диапазон при изменении добычи — так же,
как сам решает, когда искать новость или фрагмент отчёта.

Цепочка такая:

1. Месячный ряд лежит в CSV. Подготовленные снимки EIA — в `data/forecast/series`.
   Свежий спот и фьючерсы — в `data/forecast/cache`. Свой файл пользователя —
   в `data/forecast/uploads`.
2. Статистическая модель — JSON с уже оценёнными коэффициентами, не pickle.
   Предобученные лежат в `data/forecast/pretrained`, обученные на своём ряде —
   в `data/forecast/trained`. Нейросеть в этом JSON только указатель на карточку
   Hugging Face: веса качаются в `data/forecast/weights` и в git не входят.
3. Кнопка «Загрузить» записывает id в `data/forecast/state.json`. Для нейросети
   она же в первый раз скачивает веса. Пока id там нет, функция агенту отвечает
   ошибкой и не отдаёт цифры.
4. Статистический прогноз подставляет сохранённые коэффициенты в тот же ряд
   (`filter` у ARIMA и сглаживания, уравнение регрессии для шока добычи).
   Нейросеть смотрит на окно ряда и сразу выдаёт квантили, без дообучения.

Горизонт функции — месяцы. Дневной CSV перед обучением усредняется по месяцам:
на коротком окне дневная модель раздувает интервал и долго считается, а вопрос
обычно про ближайшие месяцы, не про завтрашний тик.
"""

import hashlib
import io
import json
import math
import os
import uuid
import warnings
from dataclasses import dataclass
from datetime import date
from itertools import product
from pathlib import Path

# torch в поиске по PDF и scipy здесь приносят свои копии OpenMP.
# Тот же флажок, что в documents.py: иначе процесс на macOS останавливается.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing

from . import cutoff_gate
from .paths import REPO as ROOT

FORECAST_DIR = ROOT / "data" / "forecast"
SERIES_DIR = FORECAST_DIR / "series"
SERIES_CATALOG = FORECAST_DIR / "series.json"
PRETRAINED_DIR = FORECAST_DIR / "pretrained"
TRAINED_DIR = FORECAST_DIR / "trained"
UPLOADS_DIR = FORECAST_DIR / "uploads"
CACHE_DIR = FORECAST_DIR / "cache"
WEIGHTS_DIR = FORECAST_DIR / "weights"
STATE_PATH = FORECAST_DIR / "state.json"

# Окно предобученных моделей. До 2010 у спота другой режим, и интервал
# на всём ряде с 1987 почти ничего не говорит о ближайших месяцах.
SAMPLE_START = "2010-01-01"
MIN_MONTHS = 36
MIN_HORIZON = 1
MAX_HORIZON = 18
# Мировая добыча около 100 млн барр./сут. Больше 15 — уже не сценарий, а опечатка.
MAX_SHOCK = 15.0
# Как у графика: четыре ряда и не длиннее 72 точек. Дневной год сюда не влезает.
SERIES_READ_MAX = 4
SERIES_WINDOW_MAX = 72
SERIES_WINDOW_DEFAULT = 12
# Средняя длина месяца. Ею запас в миллионах баррелей переводится в млн барр./сут.
DAYS_PER_MONTH = 365.25 / 12
MAX_UPLOAD_BYTES = 5_000_000
Z_95 = 1.96

METHOD_LABELS = {
    "arima": "ARIMA",
    "ets": "Экспоненциальное сглаживание",
    "regression": "Регрессия на баланс",
    "chronos-bolt": "Chronos-Bolt",
    "chronos-2": "Chronos-2",
}
NEURAL_METHODS = frozenset({"chronos-bolt", "chronos-2"})
# Сети обучены на квантилях 0.1…0.9. Крайние 2,5% библиотека не считает,
# а подставляет край сетки и сама предупреждает, что полоса станет плохой.
NEURAL_QUANTILES = (0.1, 0.5, 0.9)
KIND_LABELS = {
    "builtin": "подготовленный снимок",
    "eia": "свежий спот EIA",
    "futures": "фьючерс",
    "upload": "загруженный CSV",
    "agent": "скачано агентом",
}
AGENT_FETCH_MAX_BYTES = 20_000_000

# Публичные файлы EIA Petroleum Navigator. Ключ API не нужен: это те же ряды,
# что у витрины EIA, просто таблицей. Ключ жил бы в .env и без него вкладка молчала бы.
EIA_SOURCES = (
    {
        "id": "brent-spot",
        "title": "Brent, спот",
        "filename": "brent-spot.csv",
        "unit": "USD/барр",
        "url": "https://www.eia.gov/dnav/pet/hist_xls/RBRTEm.xls",
    },
    {
        "id": "wti-spot",
        "title": "WTI, спот",
        "filename": "wti-spot.csv",
        "unit": "USD/барр",
        "url": "https://www.eia.gov/dnav/pet/hist_xls/RWTCm.xls",
    },
    {
        "id": "us-crude-stocks",
        "title": "Запасы нефти США",
        "filename": "us-crude-stocks.csv",
        "unit": "тыс. барр.",
        "url": "https://www.eia.gov/dnav/pet/hist_xls/MCRSTUS1m.xls",
    },
)

FUTURES = (
    ("brent-futures", "Brent, фьючерс", "BZ=F"),
    ("wti-futures", "WTI, фьючерс", "CL=F"),
)

# Тексты карточек фиксированы: в них нет цифр прогноза, только что модель умеет.
PRETRAINED_SPECS = (
    {
        "id": "brent-arima",
        "title": "Brent, ARIMA",
        "method": "arima",
        "series_id": "brent-spot",
        "summary": (
            "Путь месячного спота Brent по инерции ряда с 2010 года. "
            "В окне есть 2014, 2020 и 2022, поэтому интервал заранее широкий. "
            "Новостей и решений ОПЕК+ модель не видит."
        ),
    },
    {
        "id": "wti-arima",
        "title": "WTI, ARIMA",
        "method": "arima",
        "series_id": "wti-spot",
        "summary": (
            "То же для спота WTI в Кушинге: продолжение месячного ряда, "
            "без новостей и без отдельного шока добычи."
        ),
    },
    {
        "id": "brent-ets",
        "title": "Brent, сглаживание",
        "method": "ets",
        "series_id": "brent-spot",
        "summary": (
            "Тот же спот Brent и то же окно, другой метод: Холт, свежие месяцы важнее старых. "
            "Если точка разошлась с ARIMA, покажите обе и не усредняйте."
        ),
    },
    {
        "id": "wti-ets",
        "title": "WTI, сглаживание",
        "method": "ets",
        "series_id": "wti-spot",
        "summary": (
            "Сглаживание спота WTI. Свежие месяцы весят больше, чем в ARIMA. "
            "Это второй взгляд на тот же ряд, не уточнение первой модели."
        ),
    },
    {
        "id": "brent-balance",
        "title": "Brent, баланс добычи",
        "method": "regression",
        "series_id": "brent-spot",
        "summary": (
            "Диапазон Brent, если добыча изменится на N млн барр./сут. "
            "В обучении фактор — изменение коммерческих запасов нефти США, не квота ОПЕК+. "
            "Наклон по истории слабый: интервал важнее точки."
        ),
    },
    {
        "id": "brent-chronos-bolt",
        "title": "Brent, Chronos-Bolt",
        "method": "chronos-bolt",
        "series_id": "brent-spot",
        "hf_id": "amazon/chronos-bolt-tiny",
        "parameters": "9 млн",
        "method_note": (
            "Chronos-Bolt tiny — готовая нейросеть Amazon, энкодер-декодер T5, 9 млн параметров. "
            "Её учили на чужих рядах, не на нефти. Здесь она видит только месячный спот Brent с 2010 года "
            "и сразу выдаёт квантили, без дообучения."
        ),
        "summary": (
            "Нейросеть Chronos-Bolt, 9 млн параметров, лицензия Apache-2.0. "
            "Веса при первой загрузке скачиваются с Hugging Face и в git не кладутся. "
            "На этом споте сеть не училась: нулевой вызов по окну с 2010 года. "
            "Полоса — квантили 10% и 90%, не интервал 95%."
        ),
    },
    {
        "id": "brent-chronos-2",
        "title": "Brent, Chronos-2",
        "method": "chronos-2",
        "series_id": "brent-spot",
        "hf_id": "autogluon/chronos-2-small",
        "parameters": "28 млн",
        "method_note": (
            "Chronos-2 small — более новая нейросеть того же семейства, энкодер на 28 млн параметров. "
            "Её тоже учили на чужих рядах. По этому споту Brent она не дообучалась "
            "и выдаёт квантили на запрошенный горизонт."
        ),
        "summary": (
            "Нейросеть Chronos-2 small, 28 млн параметров, лицензия Apache-2.0. "
            "Новее Chronos-Bolt и тяжелее: первая загрузка качает веса с Hugging Face. "
            "На нефти не дообучалась. Полоса — квантили 10% и 90%."
        ),
    },
)


@dataclass
class ModelCard:
    id: str
    title: str
    method: str
    method_label: str
    pretrained: bool
    loaded: bool
    summary: str
    series_title: str
    unit: str
    trained_from: str
    trained_through: str
    metric: str
    source: str
    accepts_supply_shock: bool
    remote: bool


def list_models() -> list[ModelCard]:
    """Карточки в порядке каталога: сначала предобученные, потом свои."""
    loaded = set(read_state()["loaded"])
    by_id = {artifact["id"]: artifact for artifact in _iter_artifacts()}
    cards: list[ModelCard] = []
    for spec in PRETRAINED_SPECS:
        artifact = by_id.pop(spec["id"], None)
        if artifact:
            cards.append(_card(artifact, artifact["id"] in loaded))
    for artifact in by_id.values():
        cards.append(_card(artifact, artifact["id"] in loaded))
    return cards


def list_datasets() -> list[dict]:
    """Ряды для таблицы и для обучения. Удалять можно все, кроме снимка EIA."""
    records = []
    for record in _iter_datasets():
        records.append(
            {
                "id": record["id"],
                "title": record["title"],
                "kind": record.get("kind") or "upload",
                "kind_label": KIND_LABELS.get(record.get("kind"), record.get("kind") or ""),
                "unit": record.get("unit") or "",
                "start": record.get("start") or "",
                "end": record.get("end") or "",
                "rows": record.get("rows") or 0,
                "source": record.get("source") or "",
                "deletable": record.get("kind") != "builtin",
            }
        )
    return records


def load(model_id: str) -> None:
    """Открывает модель агенту. Сначала один пробный шаг: битый файл не помечается загруженным."""
    artifact = _read_artifact(model_id)
    _check_inputs(artifact)
    shock = 0.0 if artifact["method"] == "regression" else None
    result = compute(artifact, 1, shock, shock_omitted=False)
    if result.get("error"):
        raise ValueError(result["error"])
    state = read_state()
    if model_id not in state["loaded"]:
        state["loaded"].append(model_id)
        write_state(state)


def unload(model_id: str) -> None:
    state = read_state()
    state["loaded"] = [item for item in state["loaded"] if item != model_id]
    write_state(state)


def prune_loaded() -> None:
    """Убирает из списка загруженных id, файла которых уже нет."""
    alive = {artifact["id"] for artifact in _iter_artifacts()}
    state = read_state()
    kept = [item for item in state["loaded"] if item in alive]
    if kept != state["loaded"]:
        state["loaded"] = kept
        write_state(state)


def forecast_price(
    model_id: str,
    horizon_months: int,
    supply_change_mbd: float | None = None,
    until: date | None = None,
) -> dict:
    """Считает сценарий загруженной модели. Ожидаемые отказы — поле `error`, не исключение.

    Исключение здесь было бы хуже: агент получил бы обрыв ответа, а не фразу,
    которую можно пересказать пользователю.
    """
    model_id = (model_id or "").strip()
    if not model_id:
        return {"error": "Не указана модель. Выберите id из списка загруженных."}
    try:
        artifact = _read_artifact(model_id)
    except KeyError:
        return {"error": f"Модели {model_id} нет в списке."}
    if until is not None:
        return _forecast_at_cutoff(artifact, model_id, horizon_months, supply_change_mbd, until)
    if model_id not in read_state()["loaded"]:
        return {
            "error": (
                f"Модель «{artifact['title']}» не загружена. "
                "На вкладке «Модели» нажмите «Загрузить». Цифр прогноза нет."
            )
        }
    try:
        horizon = int(horizon_months)
    except (TypeError, ValueError):
        return {"error": "Горизонт должен быть целым числом месяцев."}
    if not MIN_HORIZON <= horizon <= MAX_HORIZON:
        return {"error": f"Горизонт должен быть от {MIN_HORIZON} до {MAX_HORIZON} месяцев."}
    shock, omitted, error = _shock_argument(artifact, supply_change_mbd)
    if error:
        return {"error": error}
    try:
        _check_inputs(artifact)
        return compute(artifact, horizon, shock, shock_omitted=omitted)
    except ValueError as exc:
        return {"error": str(exc)}


def result_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


def dataset_listing() -> str:
    """Короткая строка для описания функции: id, название, единица, конец ряда."""
    items = list_datasets()
    if not items:
        return "сохранённых рядов нет."
    return "; ".join(
        f"{item['id']} — {item['title']}, {item['unit']}, {item['start'][:7]}—{item['end'][:7]}"
        for item in items
    )


def read_series(
    dataset_ids,
    last_months: int | None = SERIES_WINDOW_DEFAULT,
    until: date | None = None,
) -> dict:
    """Отдаёт хвост сохранённого CSV. Файл не скачивается и снимок модели не меняется.

    Ожидаемый отказ — поле `error`, как у прогноза: агент пересказывает его,
    а не получает обрыв ответа.
    """
    ids, error = _dataset_ids(dataset_ids)
    if error:
        return {"error": error}
    months, error = _last_months(last_months)
    if error:
        return {"error": error}
    windows = []
    for dataset_id in ids:
        try:
            windows.append(_window(dataset_id, months, until=until))
        except ValueError as exc:
            return {"error": _with_known_ids(str(exc))}
    short = [item["title"] for item in windows if item["rows"] < months]
    note = (
        "Сохранённый CSV, заново не скачивался. "
        "Конец ряда — последняя опубликованная точка, не сегодняшний день. "
        "Если одного показателя в списке два id, для ответа бери тот, у которого конец позже. "
        "Для графика вызови draw_chart с этими dataset_id и тем же last_months: точки не копируй."
    )
    if short:
        note = (
            "В ряде меньше запрошенных месяцев, отдано всё, что есть: "
            + ", ".join(short)
            + ". "
            + note
        )
    return {"last_months": months, "series": windows, "note": note}


def csv_row(dataset_id: str, month: str) -> tuple[str, int | None]:
    """Имя CSV и номер строки месяца в файле. Строка 1 — заголовок.

    Номер такой, как в редакторе: первая точка снимка Brent — строка 2.
    Нет такой даты — имя файла и None, подсказка на экране тогда без номера.
    """
    record = _dataset_record(dataset_id)
    path = Path(record["path"])
    filename = path.name
    prefix = (month or "").strip()
    if len(prefix) != 7 or prefix[4] != "-":
        return filename, None
    with path.open(encoding="utf-8", newline="") as handle:
        for number, line in enumerate(handle, start=1):
            cell = line.split(",", 1)[0].strip().strip('"')
            if cell.startswith(prefix) and (
                len(cell) == len(prefix) or not cell[len(prefix)].isdigit()
            ):
                return filename, number
    return filename, None


def series_tool(listing: str | None = None) -> dict:
    """Описание `read_series` для модели. Список id собирается в момент запроса."""
    catalog = listing if listing is not None else dataset_listing()
    return {
        "type": "function",
        "function": {
            "name": "read_series",
            "description": (
                "Читает сохранённый месячный CSV: спот, запасы или ряд со вкладки «Модели». "
                "Ничего не скачивает и в новостях не ищет. "
                "Вызывай, когда нужна цифра или таблица этого ряда, а график не просили. "
                "Если просят нарисовать Brent, WTI, запасы или другой сохранённый ряд — "
                "не эту функцию, а draw_chart с dataset_id и last_months. "
                "Конец ряда — последняя точка файла. Недостающий месяц из новости не дописывай. "
                "Если одного показателя два id, бери тот, у которого позже конец. "
                f"Сейчас есть: {catalog}"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": 'От 1 до 4 id, например ["brent-spot", "wti-spot"].',
                    },
                    "last_months": {
                        "type": "integer",
                        "description": (
                            f"Сколько последних месяцев отдать. Для года — {SERIES_WINDOW_DEFAULT}. "
                            f"От 2 до {SERIES_WINDOW_MAX}."
                        ),
                    },
                },
                "required": ["dataset_ids"],
            },
        },
    }


def attach_chart_series(
    arguments: dict, until: date | None = None
) -> tuple[dict, list[dict]]:
    """Подставляет точки из CSV, если в ряду указан dataset_id.

    Ряд без dataset_id не трогает: его точки по-прежнему те, что прислала модель.
    Ошибка чтения — словарь с `error`, график тогда не строится.
    """
    if not isinstance(arguments, dict) or arguments.get("_broken") or arguments.get("error"):
        return arguments, []
    raw = arguments.get("series")
    if isinstance(raw, dict):
        items = [raw]
    elif isinstance(raw, list):
        items = list(raw)
    else:
        return arguments, []
    if not any(_dataset_id_of(item) for item in items):
        return arguments, []
    filled = []
    windows = []
    units = []
    for item in items:
        dataset_id = _dataset_id_of(item)
        if not dataset_id:
            filled.append(item)
            continue
        months, error = _last_months(_series_months(item, arguments))
        if error:
            return {"error": error}, []
        try:
            window = _window(dataset_id, months, until=until)
        except ValueError as exc:
            return {"error": _with_known_ids(str(exc))}, []
        filled.append(
            {
                "name": _text_name(item.get("name") if isinstance(item, dict) else "", window["title"]),
                "points": window["points"],
            }
        )
        windows.append(window)
        units.append(window["unit"])
    known_units = {unit for unit in units if unit}
    if len(known_units) > 1:
        return {"error": "У сохранённых рядов разные единицы. Разнеси их по разным графикам."}, []
    result = dict(arguments)
    result["series"] = filled
    if not str(result.get("unit") or "").strip() and len(known_units) == 1:
        result["unit"] = next(iter(known_units))
    if windows and all(_dataset_id_of(item) for item in items):
        result["source"] = _short_source(windows)
    elif windows and not str(result.get("source") or "").strip():
        result["source"] = _short_source(windows)
    return result, windows


def _dataset_ids(raw) -> tuple[list[str], str]:
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",") if part.strip()] or [raw]
    if not isinstance(raw, list) or not raw:
        return [], "Нужен хотя бы один id ряда, например brent-spot."
    if len(raw) > SERIES_READ_MAX:
        return [], f"За раз не больше {SERIES_READ_MAX} рядов."
    ids = []
    for item in raw:
        dataset_id = str(item or "").strip()
        if not dataset_id:
            return [], "Пустой id ряда."
        ids.append(dataset_id)
    if len(ids) != len(set(ids)):
        return [], "Один и тот же ряд указан дважды."
    return ids, ""


def _last_months(raw) -> tuple[int, str]:
    """Сколько месяцев взять с конца. Пустое значение — год. Меньше двух точек линию не держат."""
    if raw is None or raw == "":
        return SERIES_WINDOW_DEFAULT, ""
    # bool — подкласс int, иначе True стало бы горизонтом в один месяц.
    if isinstance(raw, bool):
        return 0, "last_months должен быть целым числом месяцев."
    try:
        months = int(raw)
    except (TypeError, ValueError):
        return 0, "last_months должен быть целым числом месяцев."
    if not 2 <= months <= SERIES_WINDOW_MAX:
        return 0, f"Можно взять от 2 до {SERIES_WINDOW_MAX} месяцев."
    return months, ""


def _window(dataset_id: str, last_months: int, until: date | None = None) -> dict:
    record = _dataset_record(dataset_id)
    series = load_series(dataset_id)
    if until is not None:
        # Дата ряда — снимок в каталоге. Отсечка раньше снимка закрывает файл
        # целиком: старые точки могли быть пересмотрены уже после этой даты.
        as_of = cutoff_gate.knowledge_end(record.get("as_of"))
        if cutoff_gate.blocked(as_of, until):
            if as_of is None:
                raise ValueError(f"У ряда «{record['title']}» нет даты снимка as_of.")
            raise ValueError(
                f"Ряд «{record['title']}» закрыт: дата снимка {as_of.isoformat()} "
                f"позже отсечки {until.isoformat()}."
            )
        series = cutoff_gate.clip_series_index(series, until)
    if series.empty:
        raise ValueError(f"Ряд «{record['title']}» пуст после обрезки по отсечке.")
    window = series.iloc[-last_months:]
    points = [
        {"x": timestamp.strftime("%Y-%m"), "y": _point_value(value)}
        for timestamp, value in window.items()
    ]
    return {
        "id": dataset_id,
        "title": record["title"],
        "unit": record.get("unit") or "",
        "source": record.get("source") or "",
        "as_of": record.get("as_of") or "",
        "start": window.index.min().strftime("%Y-%m"),
        "end": window.index.max().strftime("%Y-%m"),
        "rows": len(points),
        "points": points,
    }


def _point_value(value) -> float | int:
    number = round(float(value), 4)
    if number.is_integer() and abs(number) < 10**12:
        return int(number)
    return number


def _dataset_id_of(item) -> str:
    if not isinstance(item, dict):
        return ""
    return str(item.get("dataset_id") or "").strip()


def _series_months(item, arguments: dict):
    if isinstance(item, dict) and item.get("last_months") not in (None, ""):
        return item.get("last_months")
    return arguments.get("last_months", SERIES_WINDOW_DEFAULT)


def _text_name(value, fallback: str) -> str:
    name = " ".join(str(value or "").split())
    return name or fallback


def _short_source(windows: list[dict]) -> str:
    bits = []
    for item in windows:
        origin = item["source"].split(".")[0].strip() or "сохранённый CSV"
        bits.append(f"{item['title']}, {item['start']}—{item['end']} ({origin})")
    return "; ".join(bits)


def _with_known_ids(message: str) -> str:
    known = ", ".join(item["id"] for item in list_datasets())
    if not known:
        return message
    return f"{message} Есть ряды: {known}."


def unloaded_models() -> list[ModelCard]:
    """Карточки, которые пользователь ещё не включил кнопкой «Загрузить»."""
    return [card for card in list_models() if not card.loaded]


def _model_role(card: ModelCard) -> str:
    if card.accepts_supply_shock:
        return "шок добычи"
    if card.method in NEURAL_METHODS:
        return "путь цены, полоса 80%"
    return "путь цены"


def _model_line(card: ModelCard) -> str:
    return f"{card.id} — {card.title}, {_model_role(card)}"


def _availability(cards: list[ModelCard]) -> str:
    """Оба списка в описании функции: агент видит их до вызова, а не из ошибки.

    Раньше при пустом списке описание требовало вызвать функцию, чтобы услышать
    «не загружена». Из-за этого прогноз звали и на вопрос «купить или продать».
    """
    loaded = [card for card in cards if card.loaded]
    waiting = [card for card in cards if not card.loaded]
    if loaded:
        loaded_text = (
            "Загружены, их можно передавать в model_id: "
            + "; ".join(_model_line(card) for card in loaded)
            + "."
        )
    else:
        loaded_text = "Загруженных моделей нет: forecast_price вызывать нечем."
    if waiting:
        waiting_text = (
            "Не загружены, их id в forecast_price не передавай: "
            + "; ".join(_model_line(card) for card in waiting)
            + ". Если пользователь просит путь цены или диапазон при изменении добычи, "
            "а подходящая модель только здесь, вызови request_model_load с её id "
            "и попроси нажать «Загрузить» на вкладке «Модели». Цифры не выдумывай."
        )
    else:
        waiting_text = "Незагруженных моделей нет."
    return (
        f"{loaded_text} {waiting_text} "
        "Вопрос «купить или продать» — не повод ни для прогноза, ни для просьбы загрузить модель."
    )


def request_model_load_tool(waiting: list[ModelCard]) -> dict:
    """Просьба включить карточку. В списке только то, чего ещё нет в state.json."""
    listing = "; ".join(f"{card.id} — {card.title}" for card in waiting)
    return {
        "type": "function",
        "function": {
            "name": "request_model_load",
            "description": (
                "Попросить пользователя загрузить модель, без которой нельзя посчитать "
                "запрошенный путь цены или диапазон при изменении добычи. "
                "Вызывай только если такая просьба есть в вопросе, а подходящая модель "
                "есть в списке незагруженных. Не вызывай для «купить или продать» "
                "и не подставляй цены вместо расчёта. "
                f"Можно просить: {listing}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "enum": [card.id for card in waiting],
                        "description": "id незагруженной модели из списка выше.",
                    },
                    "why": {
                        "type": "string",
                        "description": "Зачем она нужна для этого вопроса, одно предложение.",
                    },
                },
                "required": ["model_id"],
            },
        },
    }


def forecast_tool() -> dict:
    """Описание `forecast_price` для модели в формате OpenAI tools."""
    cards = list_models()
    model_hint = "id из списка загруженных."
    if any(not card.loaded for card in cards):
        model_hint += " Незагруженный id не передавай: для него есть request_model_load."
    return {
        "type": "function",
        "function": {
            "name": "forecast_price",
            "description": (
                "Считает статистический сценарий цены нефти: точки, интервал 95% и короткую оговорку. "
                "Вызывай, когда просят спрогнозировать цену, построить путь на несколько месяцев "
                "или оценить диапазон при изменении добычи, и только с загруженной моделью. "
                "Примеры: «спрогнозируй цену Brent на 3 месяца», "
                "«оцени диапазон цен при сокращении добычи на 1 млн барр./сут». "
                "Путь цены без шока — одна модель: ARIMA, сглаживание или Chronos. "
                "Вторую вызывай только если пользователь просит сравнить модели; усреднять нельзя. "
                "У Chronos полоса — квантили 10% и 90%, не интервал 95%. "
                "Шок добычи — только модель баланса: "
                "supply_change_mbd отрицательный, если добычу сокращают. "
                "Цифры, интервал и оговорку бери только из ответа. "
                f"{_availability(cards)}"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": model_hint,
                    },
                    "horizon_months": {
                        "type": "integer",
                        "description": f"На сколько месяцев вперёд считать, от {MIN_HORIZON} до {MAX_HORIZON}.",
                    },
                    "supply_change_mbd": {
                        "type": "number",
                        "description": (
                            "Изменение добычи, млн барр./сут. Отрицательное — сокращение. "
                            "Только для модели баланса. Для ARIMA, сглаживания и Chronos параметр не передавай."
                        ),
                    },
                },
                "required": ["model_id", "horizon_months"],
            },
        },
    }


def preview_csv(data: bytes) -> dict:
    """Первые строки и догадка, где дата и где число. Сохранение — отдельным шагом."""
    frame = _read_table(data)
    columns = [str(column) for column in frame.columns]
    return {
        "columns": columns,
        "date_index": _guess_date_column(frame),
        "value_index": _guess_value_column(frame),
        "head": frame.head(8).astype(str),
    }


def save_upload(data: bytes, title: str, date_column: str, value_column: str) -> dict:
    frame = _read_table(data)
    series = _series_from_frame(frame, date_column, value_column)
    name = title.strip() or "Свой ряд"
    return _write_dataset(
        dataset_id="upload-" + uuid.uuid4().hex[:8],
        title=name,
        series=series,
        unit="USD/барр",
        kind="upload",
        source=f"CSV пользователя «{name}». Перед обучением дневные точки усреднены по месяцам.",
        folder=UPLOADS_DIR,
    )


def delete_datasets(dataset_ids: list[str]) -> None:
    blocked: list[str] = []
    for dataset_id in dataset_ids:
        record = _dataset_record(dataset_id)
        if record.get("kind") == "builtin":
            raise ValueError("Подготовленный снимок EIA не удаляется: на нём предобученные модели.")
        users = [
            artifact["title"]
            for artifact in _iter_artifacts()
            if any(item["id"] == dataset_id for item in artifact.get("inputs") or [])
        ]
        if users:
            blocked.append(f"{record['title']} — на нём обучались: {', '.join(users)}")
    if blocked:
        raise ValueError(
            "Сначала удалите модели, которые учатся на этих рядах. " + " ".join(blocked)
        )
    for dataset_id in dataset_ids:
        record = _dataset_record(dataset_id)
        Path(record["path"]).unlink(missing_ok=True)
        Path(record["meta_path"]).unlink(missing_ok=True)


def delete_trained(model_ids: list[str]) -> None:
    for model_id in model_ids:
        artifact = _read_artifact(model_id)
        if artifact.get("pretrained"):
            raise ValueError("Предобученную модель удалить нельзя, её можно только выгрузить.")
        path = TRAINED_DIR / f"{model_id}.json"
        if path.is_file():
            path.unlink()
        unload(model_id)


def train(dataset_id: str, method: str, title: str) -> ModelCard:
    """Оценивает ARIMA или сглаживание и кладёт карточку. Агенту она ещё не видна, пока не нажата «Загрузить»."""
    if method not in ("arima", "ets"):
        raise ValueError("На своём ряде обучаются ARIMA и экспоненциальное сглаживание.")
    record = _dataset_record(dataset_id)
    series = load_series(dataset_id)
    if len(series) < MIN_MONTHS:
        raise ValueError(f"Нужно хотя бы {MIN_MONTHS} месяцев, в ряде {len(series)}.")
    fitted = fit_arima(series) if method == "arima" else fit_ets(series)
    name = title.strip() or f"{METHOD_LABELS[method]} по ряду «{record['title']}»"
    filled = int(series.attrs.get("filled") or 0)
    summary = (
        f"Обучена на ряде «{record['title']}» "
        f"({fitted['trained_from']}—{fitted['trained_through']}, {fitted['nobs']} мес.). "
        "Это продолжение самого ряда. Новостей и баланса добычи в модели нет."
    )
    if filled:
        summary += f" Одиночных пропусков заполнено: {filled}."
    artifact = {
        **fitted,
        "id": "user-" + uuid.uuid4().hex[:8],
        "title": name,
        "pretrained": False,
        "summary": summary,
        "series_title": record["title"],
        "unit": record.get("unit") or "USD/барр",
        "inputs": [{"id": dataset_id, "sha256": _sha(Path(record["path"]))} ],
        "sample_start": _month_start(fitted["trained_from"]),
        "knowledge_date": _knowledge_iso(fitted["trained_through"]),
    }
    _write_json(TRAINED_DIR / f"{artifact['id']}.json", artifact)
    return _card(artifact, loaded=False)


def refresh_eia() -> list[str]:
    """Скачивает свежий спот в cache. Снимок предобученных моделей не трогает."""
    written = []
    for source in EIA_SOURCES:
        if source["id"] == "us-crude-stocks":
            continue
        series, official = _download_eia(source["url"])
        dataset_id = source["id"].replace("-spot", "-eia-fresh")
        _write_dataset(
            dataset_id=dataset_id,
            title=source["title"] + ", свежий",
            series=series,
            unit=source["unit"],
            kind="eia",
            source=(
                f"{official} Скачано {date.today().isoformat()}. "
                "Отдельный ряд: предобученные модели остаются на своём снимке."
            ),
            folder=CACHE_DIR,
        )
        written.append(source["title"])
    return written


def refresh_futures() -> list[str]:
    """Месячное среднее дневного закрытия фьючерса. Это не спот EIA."""
    written = []
    for dataset_id, title, ticker in FUTURES:
        series = _download_futures(ticker)
        _write_dataset(
            dataset_id=dataset_id,
            title=title,
            series=series,
            unit="USD/барр",
            kind="futures",
            source=(
                f"Фьючерс {ticker}, дневное закрытие через yfinance, среднее за месяц. "
                f"Скачано {date.today().isoformat()}. Это не спот EIA."
            ),
            folder=CACHE_DIR,
        )
        written.append(title)
    return written


def download_builtin() -> None:
    """Кладёт снимок EIA в series/. После этого нужен `--fit`, иначе коэффициенты от старого файла."""
    catalog = {}
    for source in EIA_SOURCES:
        series, official = _download_eia(source["url"])
        path = SERIES_DIR / source["filename"]
        _write_series_csv(path, series)
        catalog[source["id"]] = {
            "title": source["title"],
            "filename": source["filename"],
            "unit": source["unit"],
            "kind": "builtin",
            "source": (
                f"{official} Снимок {date.today().isoformat()} для предобученных моделей. "
                "Кнопки «скачать свежий» его не перезаписывают."
            ),
            "rows": int(len(series)),
            "start": series.index.min().strftime("%Y-%m-%d"),
            "end": series.index.max().strftime("%Y-%m-%d"),
            "as_of": date.today().isoformat(),
        }
    _write_json(SERIES_CATALOG, catalog)


def build_pretrained() -> list[str]:
    """Оценивает каталог заново и переписывает JSON. Ряды в series/ уже должны лежать."""
    written = []
    for spec in PRETRAINED_SPECS:
        if spec["method"] in NEURAL_METHODS:
            _write_json(PRETRAINED_DIR / f"{spec['id']}.json", _neural_manifest(spec))
            written.append(spec["id"])
            continue
        if spec["method"] == "regression":
            fitted = fit_balance()
            inputs = [
                {"id": "brent-spot", "sha256": _sha(_dataset_record("brent-spot")["path"])},
                {"id": "us-crude-stocks", "sha256": _sha(_dataset_record("us-crude-stocks")["path"])},
            ]
            series_title = "Brent, спот"
            unit = "USD/барр"
        else:
            series = _estimation_sample(load_series(spec["series_id"]))
            fitted = fit_arima(series) if spec["method"] == "arima" else fit_ets(series)
            record = _dataset_record(spec["series_id"])
            inputs = [{"id": spec["series_id"], "sha256": _sha(Path(record["path"]))}]
            series_title = record["title"]
            unit = record["unit"]
        artifact = {
            **fitted,
            "id": spec["id"],
            "title": spec["title"],
            "method": spec["method"],
            "pretrained": True,
            "summary": spec["summary"],
            "series_title": series_title,
            "unit": unit,
            "inputs": inputs,
            "sample_start": SAMPLE_START,
            "knowledge_date": _knowledge_iso(fitted["trained_through"]),
        }
        _write_json(PRETRAINED_DIR / f"{spec['id']}.json", artifact)
        written.append(spec["id"])
    return written


def _neural_manifest(spec: dict) -> dict:
    """Указатель на карточку Hugging Face. Весов здесь нет: их качает «Загрузить».

    Дата весов не вычисляется: она уже записана в JSON прошлым прогоном.
    Пересборка манифеста её сохраняет, а не придумывает заново.
    """
    series = _estimation_sample(load_series(spec["series_id"]))
    record = _dataset_record(spec["series_id"])
    previous_path = PRETRAINED_DIR / f"{spec['id']}.json"
    previous = {}
    if previous_path.is_file():
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
    knowledge = previous.get("knowledge_date") or ""
    if not cutoff_gate.knowledge_end(knowledge):
        raise ValueError(
            f"В {previous_path.name} нет knowledge_date. "
            "Это дата файла весов на Hugging Face, её нужно записать в JSON вручную."
        )
    return {
        "id": spec["id"],
        "title": spec["title"],
        "method": spec["method"],
        "pretrained": True,
        "summary": spec["summary"],
        "series_title": record["title"],
        "unit": record["unit"],
        "inputs": [{"id": spec["series_id"], "sha256": _sha(Path(record["path"]))}],
        "sample_start": SAMPLE_START,
        "hf_id": spec["hf_id"],
        "parameters": spec["parameters"],
        "method_note": spec["method_note"],
        "knowledge_date": cutoff_gate.knowledge_end(knowledge).isoformat(),
        "knowledge_note": previous.get("knowledge_note") or "",
        **_window_fields(series),
    }


def fit_arima(series: pd.Series) -> dict:
    """Перебор коротких порядков по AIC. Длинный перебор на месячном ряде ничего не добавляет, только минуты."""
    best = None
    for order in product(range(3), range(2), range(3)):
        if order == (0, 0, 0):
            continue
        # При d=0 константа держит уровень. При d=1 константа — это дрейф, его тоже пробуем.
        trends = ("c",) if order[1] == 0 else ("n", "c")
        for trend in trends:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = ARIMA(series, order=order, trend=trend).fit()
            except Exception:
                # Часть коротких порядков не сходится. Пропускаем, а не роняем обучение.
                continue
            if best is None or result.aic < best[0]:
                best = (float(result.aic), order, trend, result)
    if best is None:
        raise ValueError("ARIMA не сошлась ни на одном коротком порядке.")
    aic, order, trend, result = best
    trend_text = "без константы" if trend == "n" else "с константой"
    return _window_fields(series) | {
        "method": "arima",
        "order": list(order),
        "trend": trend,
        "params": _dump_mapping(result.params),
        "aic": round(aic, 2),
        "method_note": f"ARIMA{order} {trend_text}. Порядок выбран по AIC среди p,q ≤ 2 и d ≤ 1.",
    }


def fit_ets(series: pd.Series) -> dict:
    """Холт: уровень и аддитивный тренд. Сезонность месяца у спота слабая, отдельный сезонный член не держим."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ExponentialSmoothing(series, trend=True).fit(disp=False)
    level = float(result.params.get("smoothing_level", float("nan")))
    slope = float(result.params.get("smoothing_trend", float("nan")))
    return _window_fields(series) | {
        "method": "ets",
        "trend": True,
        "params": _dump_mapping(result.params),
        "aic": round(float(result.aic), 2),
        "method_note": (
            "Экспоненциальное сглаживание с трендом (Холт). "
            f"Вес уровня {level:.2f}, вес тренда {slope:.2f}: чем ближе вес уровня к 1, тем сильнее последний месяц."
        ),
    }


def _forecast_at_cutoff(
    artifact: dict,
    model_id: str,
    horizon: int,
    supply_change_mbd: float | None,
    until: date,
) -> dict:
    """Считает прогноз так, будто сегодня `until`.

    Статистические модели заново оцениваются на обрезанном ряду: сохранённые
    коэффициенты видели будущее. Нейросеть не переобучается, поэтому её
    пускает только `knowledge_date` из JSON — дата весов, записанная в файл.
    """
    if model_id not in read_state()["loaded"]:
        return {
            "error": (
                f"Модель «{artifact['title']}» не загружена. "
                "На вкладке «Модели» нажмите «Загрузить». Цифр прогноза нет."
            )
        }
    knowledge = cutoff_gate.knowledge_end(artifact.get("knowledge_date"))
    if knowledge is None:
        return {"error": f"В файле модели «{artifact['title']}» нет knowledge_date."}
    shock, omitted, error = _shock_argument(artifact, supply_change_mbd)
    if error:
        return {"error": error}
    try:
        horizon = int(horizon)
    except (TypeError, ValueError):
        return {"error": "Горизонт должен быть целым числом месяцев."}
    if not MIN_HORIZON <= horizon <= MAX_HORIZON:
        return {"error": f"Горизонт должен быть от {MIN_HORIZON} до {MAX_HORIZON} месяцев."}
    if artifact.get("method") in NEURAL_METHODS:
        if knowledge > until:
            return {"error": "Дата весов нейросети позже отсечки сессии."}
        clipped = {**artifact, "series_until": until.isoformat()}
        try:
            result = _forecast_chronos(clipped, horizon)
        except ValueError as exc:
            return {"error": str(exc)}
        result["knowledge_date"] = knowledge.isoformat()
        return result
    try:
        live = _live_artifact(artifact, until)
        trained = cutoff_gate.knowledge_end(live.get("trained_through"))
        if trained is None or trained > until:
            return {"error": "После обучения на обрезанном ряду дата знаний не попала в отсечку."}
        live["series_until"] = until.isoformat()
        live["knowledge_date"] = trained.isoformat()
        result = compute(live, horizon, shock, shock_omitted=omitted)
    except ValueError as exc:
        return {"error": str(exc)}
    result["knowledge_date"] = live["knowledge_date"]
    return result


def _live_artifact(artifact: dict, until: date) -> dict:
    method = artifact["method"]
    if method == "regression":
        merged = {**artifact, **fit_balance_until(until)}
        return merged
    series_id = artifact.get("series_id") or artifact["inputs"][0]["id"]
    series = cutoff_gate.clip_series_index(load_series(series_id), until).asfreq("MS")
    sample = _estimation_sample(series)
    if len(sample) < MIN_MONTHS:
        raise ValueError(f"После отсечки в ряде меньше {MIN_MONTHS} месяцев для обучения.")
    if method == "arima":
        merged = {**artifact, **fit_arima(sample)}
    elif method == "ets":
        merged = {**artifact, **fit_ets(sample)}
    else:
        raise ValueError(f"Метод {method} не поддержан в проверочном режиме.")
    merged["inputs"] = artifact.get("inputs") or [{"id": series_id}]
    return merged


def fit_balance_until(until: date) -> dict:
    price = cutoff_gate.clip_series_index(load_series("brent-spot"), until)
    stocks = cutoff_gate.clip_series_index(load_series("us-crude-stocks"), until)
    balance = stocks.diff() / 1000.0 / DAYS_PER_MONTH
    frame = pd.concat({"change": price.diff(), "balance": balance}, axis=1).dropna()
    frame = frame[frame.index >= pd.Timestamp(SAMPLE_START)]
    if len(frame) < MIN_MONTHS:
        raise ValueError(f"Для регрессии нужно хотя бы {MIN_MONTHS} общих месяцев до {until}.")
    names = ["const", "balance"]
    fitted = sm.OLS(frame["change"], sm.add_constant(frame["balance"])).fit()
    cov = fitted.cov_params().loc[names, names]
    return {
        "method": "regression",
        "params": {name: round(float(fitted.params[name]), 6) for name in names},
        "pvalues": {name: round(float(fitted.pvalues[name]), 4) for name in names},
        "cov": [[round(float(value), 8) for value in row] for row in cov.values],
        "mse": round(float(fitted.mse_resid), 6),
        "rsquared": round(float(fitted.rsquared), 4),
        "nobs": int(fitted.nobs),
        "mean_abs_balance": round(float(frame["balance"].abs().mean()), 4),
        "trained_from": frame.index.min().strftime("%Y-%m"),
        "trained_through": frame.index.max().strftime("%Y-%m"),
        "method_note": (
            "Δцены = константа + наклон × изменение баланса, млн барр./сут. "
            "Баланс посчитан из месячного изменения коммерческих запасов нефти США."
        ),
    }


def fit_balance() -> dict:
    """Месячное изменение Brent на изменение запасов США, переведённое в млн барр./сут.

    Уравнение на приростах, а не на уровнях: общий тренд цены и запасов
    иначе прилипает к наклону и выглядит как точный эффект добычи.
    Знак баланса: запасы выросли — нефти за месяц осталось больше.
    Сокращение добычи в сценарии — отрицательное число в тех же млн барр./сут.
    Шок прибавляется один раз и держится: повторять его каждый месяц значило бы
    линейно копить эффект, которого уравнение не описывает.
    """
    price = load_series("brent-spot")
    stocks = load_series("us-crude-stocks")
    balance = stocks.diff() / 1000.0 / DAYS_PER_MONTH
    frame = pd.concat({"change": price.diff(), "balance": balance}, axis=1).dropna()
    frame = frame[frame.index >= pd.Timestamp(SAMPLE_START)]
    if len(frame) < MIN_MONTHS:
        raise ValueError(f"Для регрессии нужно хотя бы {MIN_MONTHS} общих месяцев.")
    names = ["const", "balance"]
    fitted = sm.OLS(frame["change"], sm.add_constant(frame["balance"])).fit()
    cov = fitted.cov_params().loc[names, names]
    return {
        "method": "regression",
        "params": {name: round(float(fitted.params[name]), 6) for name in names},
        "pvalues": {name: round(float(fitted.pvalues[name]), 4) for name in names},
        "cov": [[round(float(value), 8) for value in row] for row in cov.values],
        "mse": round(float(fitted.mse_resid), 6),
        "rsquared": round(float(fitted.rsquared), 4),
        "nobs": int(fitted.nobs),
        "mean_abs_balance": round(float(frame["balance"].abs().mean()), 4),
        "trained_from": frame.index.min().strftime("%Y-%m"),
        "trained_through": frame.index.max().strftime("%Y-%m"),
        "method_note": (
            "Δцены = константа + наклон × изменение баланса, млн барр./сут. "
            "Баланс посчитан из месячного изменения коммерческих запасов нефти США."
        ),
    }


def compute(
    artifact: dict,
    horizon: int,
    shock: float | None,
    *,
    shock_omitted: bool,
) -> dict:
    if artifact["method"] == "regression":
        return _forecast_regression(artifact, horizon, float(shock or 0.0), shock_omitted)
    if artifact["method"] == "arima":
        return _forecast_path(artifact, horizon, _arima_result(artifact))
    if artifact["method"] == "ets":
        return _forecast_path(artifact, horizon, _ets_result(artifact))
    if artifact["method"] in NEURAL_METHODS:
        return _forecast_chronos(artifact, horizon)
    raise ValueError(f"Неизвестный метод {artifact['method']}.")


def load_series(dataset_id: str) -> pd.Series:
    record = _dataset_record(dataset_id)
    frame = pd.read_csv(record["path"], parse_dates=["date"])
    if "value" not in frame.columns:
        raise ValueError(f"В ряде «{record['title']}» нет колонки value.")
    series = pd.to_numeric(frame["value"], errors="coerce")
    series.index = pd.to_datetime(frame["date"])
    series = series.dropna().sort_index()
    monthly = _to_monthly(series)
    if monthly.empty:
        raise ValueError(f"В ряде «{record['title']}» не осталось чисел.")
    return monthly


def read_state() -> dict:
    if not STATE_PATH.exists():
        return {"loaded": []}
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"loaded": []}
    loaded = data.get("loaded")
    if not isinstance(loaded, list):
        return {"loaded": []}
    return {"loaded": [str(item) for item in loaded]}


def write_state(state: dict) -> None:
    _write_json(STATE_PATH, {"loaded": state.get("loaded") or []})


_PIPELINES: dict[str, object] = {}


def _chronos_pipeline(hf_id: str):
    """Держит уже открытую сеть. Повторный прогноз не читает веса с диска заново."""
    cached = _PIPELINES.get(hf_id)
    if cached is not None:
        return cached
    try:
        import torch
        from chronos import BaseChronosPipeline
    except ImportError as exc:
        raise ValueError("Нейросеть не установлена: в окружении нужен пакет chronos-forecasting.") from exc
    try:
        pipeline = BaseChronosPipeline.from_pretrained(
            hf_id,
            device_map="cpu",
            torch_dtype=torch.float32,
            cache_dir=str(WEIGHTS_DIR),
        )
    except Exception as exc:
        raise ValueError(
            f"Не удалось открыть {hf_id}. Нужна сеть до Hugging Face, дальше веса берутся из кэша."
        ) from exc
    _PIPELINES[hf_id] = pipeline
    return pipeline


def _forecast_chronos(artifact: dict, horizon: int, until: date | None = None) -> dict:
    series = _model_series(artifact, until=until)
    hf_id = artifact.get("hf_id")
    if not hf_id:
        raise ValueError(f"В файле модели «{artifact['title']}» нет карточки Hugging Face.")
    import torch

    # Список из одного ряда понимают обе сети. Голый вектор Chronos-2 отвергает:
    # ей нужна форма (ряды, переменные, длина).
    context = torch.tensor(series.to_numpy(dtype="float64"), dtype=torch.float32)
    quantiles, _median = _chronos_pipeline(hf_id).predict_quantiles(
        [context],
        prediction_length=horizon,
        quantile_levels=list(NEURAL_QUANTILES),
    )
    table = _as_horizon_quantiles(quantiles)
    points = _points(series.index[-1], table[:, 1].tolist(), table[:, 0].tolist(), table[:, 2].tolist())
    last_price = float(series.iloc[-1])
    last_month = series.index[-1].strftime("%Y-%m")
    end = points[-1]
    width = end["upper"] - end["lower"]
    if end["forecast"] > last_price + 0.5:
        where = "выше последней точки"
    elif end["forecast"] < last_price - 0.5:
        where = "ниже последней точки"
    else:
        where = "рядом с последней точкой"
    interpretation = (
        f"{artifact['title']}: {artifact['method_note']} "
        f"Последняя точка — {last_month}, {last_price:.1f} {artifact['unit']}. "
        f"Через {horizon} мес. медиана {end['forecast']:.1f}, "
        f"квантили 10–90% {end['lower']:.1f}–{end['upper']:.1f} ({where}, ширина {width:.0f}). "
        "Это нулевой вызов чужой нейросети, не котировка и не рекомендация."
    )
    return _envelope(
        artifact,
        horizon,
        series,
        points,
        interpretation,
        supply_change_mbd=None,
        limits=(
            "Полоса — 10-й и 90-й квантили сети, не интервал 95%: "
            "эти модели так обучены и крайние 2,5% не выдают. "
            f"Окно {artifact['trained_from']}—{artifact['trained_through']}, дообучения на нём не было. "
            "Новостей и решений ОПЕК+ сеть не видит."
        ),
        interval="80%",
    )


def _as_horizon_quantiles(quantiles) -> np.ndarray:
    """Приводит ответ Chronos к таблице (горизонт, квантиль). Ось длины 1 не схлопывается."""
    if isinstance(quantiles, list):
        if len(quantiles) != 1:
            raise ValueError("Нейросеть вернула несколько рядов, ожидался один.")
        quantiles = quantiles[0]
    array = np.asarray(quantiles.detach().cpu().numpy(), dtype=float)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or array.shape[1] != len(NEURAL_QUANTILES):
        raise ValueError(f"Неожиданная форма прогноза нейросети: {tuple(array.shape)}.")
    return array


def _forecast_path(artifact: dict, horizon: int, result) -> dict:
    series = _model_series(artifact)
    forecast = result.get_forecast(horizon)
    mean = [float(value) for value in forecast.predicted_mean]
    bounds = forecast.conf_int(alpha=0.05)
    lower = [float(value) for value in bounds.iloc[:, 0]]
    upper = [float(value) for value in bounds.iloc[:, 1]]
    points = _points(series.index[-1], mean, lower, upper)
    last_price = float(series.iloc[-1])
    last_month = series.index[-1].strftime("%Y-%m")
    end = points[-1]
    width = end["upper"] - end["lower"]
    if end["forecast"] > last_price + 0.5:
        where = "выше последней точки"
    elif end["forecast"] < last_price - 0.5:
        where = "ниже последней точки"
    else:
        where = "рядом с последней точкой"
    interpretation = (
        f"{artifact['title']}: {artifact['method_note']} "
        f"Последняя точка — {last_month}, {last_price:.1f} {artifact['unit']}. "
        f"Через {horizon} мес. точечный сценарий {end['forecast']:.1f}, "
        f"интервал 95% {end['lower']:.1f}–{end['upper']:.1f} ({where}, ширина {width:.0f}). "
        "Это инерция ряда, без новостей и решений ОПЕК+. Не котировка и не рекомендация."
    )
    return _envelope(
        artifact,
        horizon,
        series,
        points,
        interpretation,
        supply_change_mbd=None,
        limits=(
            "Интервал — статистический разброс окна обучения, не прогноз конкретной новости. "
            f"Окно {artifact['trained_from']}—{artifact['trained_through']}. "
            "После последней точки ряда модель ничего не видела."
        ),
    )


def _forecast_regression(
    artifact: dict,
    horizon: int,
    shock: float,
    shock_omitted: bool,
) -> dict:
    series = _model_series(artifact)
    const = float(artifact["params"]["const"])
    beta = float(artifact["params"]["balance"])
    cov = np.array(artifact["cov"], dtype=float)
    mse = float(artifact["mse"])
    mean_path: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    level = float(series.iloc[-1])
    # Сумма до месяца h: h * константа + наклон * шок. Шок входит один раз.
    for step in range(1, horizon + 1):
        mean_change = step * const + beta * shock
        exog = np.array([float(step), shock])
        variance = float(exog @ cov @ exog) + step * mse
        se = math.sqrt(max(variance, 0.0))
        center = level + mean_change
        mean_path.append(center)
        lower.append(center - Z_95 * se)
        upper.append(center + Z_95 * se)
    points = _points(series.index[-1], mean_path, lower, upper)
    end = points[-1]
    p_value = float(artifact["pvalues"]["balance"])
    shift = beta * shock
    if shock_omitted:
        shock_text = "Изменение добычи не передано, в расчёте шок равен нулю. "
    else:
        shock_text = (
            f"Задан шок {shock:g} млн барр./сут (отрицательный — сокращение). "
            f"Он сдвигает точку на {shift:.1f} {artifact['unit']} один раз и держится до конца горизонта, "
            "а не прибавляется каждый месяц. "
        )
    slope = (
        f"Наклон {beta:.2f} {artifact['unit']} на 1 млн барр./сут, p={p_value:.2f}. "
    )
    if p_value > 0.1:
        slope += "От нуля он не отличим, поэтому ширину диапазона задаёт разброс самого Brent, а не точный эффект квоты. "
    typical = float(artifact.get("mean_abs_balance") or 0)
    if shock and typical and abs(shock) > 2 * typical:
        slope += (
            f"По модулю шок больше типичного месячного движения этих запасов "
            f"({typical:.2f} млн барр./сут). "
        )
    last_month = series.index[-1].strftime("%Y-%m")
    interpretation = (
        f"{artifact['title']}: {artifact['method_note']} "
        f"Последняя точка Brent — {last_month}, {level:.1f} {artifact['unit']}. "
        f"Коэффициенты оценены по {artifact['trained_through']}. "
        + shock_text
        + f"Через {horizon} мес. сценарий {end['forecast']:.1f}, интервал 95% {end['lower']:.1f}–{end['upper']:.1f}. "
        + slope
        + "Запасы США — прокси баланса, не мировая добыча. Это сценарий модели, не котировка и не рекомендация."
    )
    return _envelope(
        artifact,
        horizon,
        series,
        points,
        interpretation,
        supply_change_mbd=None if shock_omitted else shock,
        limits=(
            "Уравнение на месячных приростах. Эндогенность добычи не снята: "
            "добычу часто режут, когда цена уже низкая, поэтому наклон нельзя читать как чистый эффект квоты. "
            f"Окно оценки {artifact['trained_from']}—{artifact['trained_through']}."
        ),
    )


def _arima_result(artifact: dict):
    series = _model_series(artifact)
    model = ARIMA(series, order=tuple(artifact["order"]), trend=artifact["trend"])
    params = _aligned_params(model.param_names, artifact["params"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.filter(params)


def _ets_result(artifact: dict):
    series = _model_series(artifact)
    model = ExponentialSmoothing(series, trend=bool(artifact.get("trend", True)))
    params = _aligned_params(model.param_names, artifact["params"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.filter(params)


def _model_series(artifact: dict, until: date | None = None) -> pd.Series:
    price_id = artifact["inputs"][0]["id"]
    series = load_series(price_id)
    if until is None and artifact.get("series_until"):
        until = cutoff_gate.parse_cutoff(artifact.get("series_until"))
    if until is not None:
        series = cutoff_gate.clip_series_index(series, until)
    start = artifact.get("sample_start")
    if start:
        series = series[series.index >= pd.Timestamp(start)]
    # Срез иногда сбрасывает частоту, а сглаживанию без неё не посчитать интервал.
    series = series.asfreq("MS")
    if series.isna().any():
        raise ValueError("В окне модели есть пропуск. Обучите её на непрерывном ряде.")
    if len(series) < MIN_MONTHS:
        raise ValueError("В ряде меньше окна, на котором училась модель.")
    return series


def _aligned_params(names, saved: dict) -> pd.Series:
    params = pd.Series({name: saved.get(name) for name in names}, dtype=float)
    if params.isna().any():
        missing = [name for name in names if name not in saved]
        raise ValueError("В файле модели не хватает коэффициентов: " + ", ".join(missing))
    return params


def _points(last: pd.Timestamp, mean: list[float], lower: list[float], upper: list[float]) -> list[dict]:
    points = []
    for step, (center, low, high) in enumerate(zip(mean, lower, upper), start=1):
        if not all(math.isfinite(value) for value in (center, low, high)):
            raise ValueError("Модель вернула нечисловой прогноз.")
        if low > high:
            low, high = high, low
        month = (last + pd.DateOffset(months=step)).strftime("%Y-%m")
        points.append(
            {
                "date": month,
                "forecast": round(center, 1),
                "lower": round(low, 1),
                "upper": round(high, 1),
            }
        )
    return points


def _envelope(
    artifact: dict,
    horizon: int,
    series: pd.Series,
    points: list[dict],
    interpretation: str,
    supply_change_mbd: float | None,
    limits: str,
    interval: str = "95%",
) -> dict:
    price_id = artifact["inputs"][0]["id"]
    source = _dataset_record(price_id).get("source") or ""
    return {
        "model_id": artifact["id"],
        "title": artifact["title"],
        "method": artifact["method"],
        "unit": artifact["unit"],
        "horizon_months": horizon,
        "interval": interval,
        "last": {
            "date": series.index[-1].strftime("%Y-%m"),
            "price": round(float(series.iloc[-1]), 1),
        },
        "supply_change_mbd": supply_change_mbd,
        "source": source,
        "points": points,
        "knowledge_date": artifact.get("knowledge_date") or "",
        "interpretation": interpretation,
        "limits": limits,
    }


def _shock_argument(artifact: dict, raw) -> tuple[float | None, bool, str]:
    if raw is None or raw == "":
        if artifact["method"] == "regression":
            return 0.0, True, ""
        return None, False, ""
    try:
        shock = float(raw)
    except (TypeError, ValueError):
        return None, False, "Изменение добычи должно быть числом, млн барр./сут."
    if not math.isfinite(shock):
        return None, False, "Изменение добычи должно быть числом, млн барр./сут."
    if abs(shock) > MAX_SHOCK:
        return None, False, f"Изменение добычи по модулю больше {MAX_SHOCK:g} млн барр./сут. Проверьте единицу."
    if artifact["method"] != "regression" and shock != 0:
        return (
            None,
            False,
            (
                f"Модель «{artifact['title']}» не принимает изменение добычи. "
                "Для шока в млн барр./сут используйте brent-balance, если она загружена."
            ),
        )
    if artifact["method"] != "regression":
        return None, False, ""
    return shock, False, ""


def _check_inputs(artifact: dict) -> None:
    for item in artifact.get("inputs") or []:
        record = _dataset_record(item["id"])
        current = _sha(Path(record["path"]))
        if current != item.get("sha256"):
            raise ValueError(
                f"Ряд «{record['title']}» изменился после обучения модели «{artifact['title']}». "
                "Обучите её ещё раз."
            )


def _card(artifact: dict, loaded: bool) -> ModelCard:
    return ModelCard(
        id=artifact["id"],
        title=artifact["title"],
        method=artifact["method"],
        method_label=METHOD_LABELS.get(artifact["method"], artifact["method"]),
        pretrained=bool(artifact.get("pretrained")),
        loaded=loaded,
        summary=artifact.get("summary") or "",
        series_title=artifact.get("series_title") or "",
        unit=artifact.get("unit") or "",
        trained_from=artifact.get("trained_from") or "",
        trained_through=artifact.get("trained_through") or "",
        metric=_metric(artifact),
        source=_card_source(artifact),
        accepts_supply_shock=artifact["method"] == "regression",
        remote=artifact["method"] in NEURAL_METHODS,
    )


def _metric(artifact: dict) -> str:
    if artifact["method"] == "arima":
        order = tuple(artifact.get("order") or [])
        return f"AIC {artifact.get('aic')} · порядок {order}"
    if artifact["method"] == "ets":
        return f"AIC {artifact.get('aic')}"
    if artifact["method"] in NEURAL_METHODS:
        return f"{artifact.get('parameters')} параметров · {artifact.get('hf_id')}"
    r2 = artifact.get("rsquared")
    p_value = (artifact.get("pvalues") or {}).get("balance")
    beta = (artifact.get("params") or {}).get("balance")
    slope = f"{float(beta):.2f}" if isinstance(beta, (int, float)) else beta
    probability = f"{float(p_value):.2f}" if isinstance(p_value, (int, float)) else p_value
    return f"R² {r2} · наклон {slope} · p={probability}"


def _card_source(artifact: dict) -> str:
    try:
        record = _dataset_record(artifact["inputs"][0]["id"])
    except (KeyError, IndexError, ValueError):
        return ""
    return record.get("source") or ""


def _window_fields(series: pd.Series) -> dict:
    return {
        "nobs": int(len(series)),
        "trained_from": series.index.min().strftime("%Y-%m"),
        "trained_through": series.index.max().strftime("%Y-%m"),
    }


def _estimation_sample(series: pd.Series) -> pd.Series:
    sample = series[series.index >= pd.Timestamp(SAMPLE_START)]
    if len(sample) < MIN_MONTHS:
        raise ValueError(f"После {SAMPLE_START} осталось {len(sample)} месяцев, нужно хотя бы {MIN_MONTHS}.")
    return sample


def _iter_artifacts():
    files = []
    if PRETRAINED_DIR.is_dir():
        files.extend(PRETRAINED_DIR.glob("*.json"))
    if TRAINED_DIR.is_dir():
        files.extend(sorted(TRAINED_DIR.glob("*.json")))
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("id"):
            yield data


def _read_artifact(model_id: str) -> dict:
    for folder in (PRETRAINED_DIR, TRAINED_DIR):
        path = folder / f"{model_id}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise KeyError(model_id)


def _iter_datasets():
    if SERIES_CATALOG.is_file():
        catalog = json.loads(SERIES_CATALOG.read_text(encoding="utf-8"))
        for dataset_id, item in catalog.items():
            record = dict(item)
            record["id"] = dataset_id
            record["path"] = SERIES_DIR / item["filename"]
            record["meta_path"] = SERIES_CATALOG
            record["kind"] = "builtin"
            yield record
    for folder in (CACHE_DIR, UPLOADS_DIR):
        if not folder.is_dir():
            continue
        for meta_path in sorted(folder.glob("*.json")):
            item = json.loads(meta_path.read_text(encoding="utf-8"))
            item["path"] = folder / item["filename"]
            item["meta_path"] = meta_path
            yield item


def _dataset_record(dataset_id: str) -> dict:
    for record in _iter_datasets():
        if record["id"] == dataset_id:
            if not Path(record["path"]).is_file():
                raise ValueError(f"Файл ряда «{record['title']}» не найден.")
            return record
    raise ValueError(f"Ряда {dataset_id} нет.")


def _knowledge_iso(month_or_date: str) -> str:
    """Последний день окна обучения. `YYYY-MM` закрывает весь месяц."""
    end = cutoff_gate.knowledge_end(month_or_date)
    if end is None:
        raise ValueError(f"Не разобрать дату знаний: {month_or_date}")
    return end.isoformat()


def _write_dataset(
    dataset_id: str,
    title: str,
    series: pd.Series,
    unit: str,
    kind: str,
    source: str,
    folder: Path,
    as_of: str | None = None,
) -> dict:
    filename = dataset_id + ".csv"
    path = folder / filename
    _write_series_csv(path, series)
    record = {
        "id": dataset_id,
        "title": title,
        "filename": filename,
        "unit": unit,
        "kind": kind,
        "source": source,
        "rows": int(len(series)),
        "start": series.index.min().strftime("%Y-%m-%d"),
        "end": series.index.max().strftime("%Y-%m-%d"),
        "as_of": as_of or date.today().isoformat(),
    }
    _write_json(folder / f"{dataset_id}.json", record)
    record["path"] = path
    return record


def _write_series_csv(path: Path, series: pd.Series) -> None:
    frame = pd.DataFrame(
        {
            "date": series.index.strftime("%Y-%m-%d"),
            "value": [round(float(value), 6) for value in series.to_numpy()],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _download_eia(url: str) -> tuple[pd.Series, str]:
    try:
        response = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ValueError(f"Не удалось скачать ряд EIA: {exc}") from exc
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_DIR / "_eia.xls"
    tmp.write_bytes(response.content)
    try:
        return _parse_eia_xls(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def _parse_eia_xls(path: Path) -> tuple[pd.Series, str]:
    import xlrd  # noqa: F401  — engine для старого .xls, без него pandas не откроет файл EIA

    sheets = pd.read_excel(path, sheet_name=None, header=None, engine="xlrd")
    if "Data 1" not in sheets:
        raise ValueError("В файле EIA нет листа Data 1.")
    data = sheets["Data 1"]
    official = ""
    if "Contents" in sheets and sheets["Contents"].shape[1] > 1:
        official = str(sheets["Contents"].iloc[2, 1] or "").strip()
    sourcekey = ""
    if str(data.iloc[1, 0]).strip().lower() == "sourcekey":
        sourcekey = str(data.iloc[1, 1]).strip()
    frame = data.iloc[3:, :2].copy()
    frame.columns = ["date", "value"]
    description = "EIA"
    if official and official != "nan":
        description += f", {official}"
    if sourcekey and sourcekey != "nan":
        description += f", ряд {sourcekey}"
    description += ". Месячные значения из публичного файла Petroleum Navigator."
    return _series_from_frame(frame, "date", "value"), description


def _download_futures(ticker: str) -> pd.Series:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ValueError("Пакет yfinance не установлен.") from exc
    try:
        frame = yf.download(
            ticker,
            period="20y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            timeout=30,
        )
    except Exception as exc:
        raise ValueError(f"Не удалось скачать {ticker}: {exc}") from exc
    if frame is None or frame.empty:
        raise ValueError(
            f"По {ticker} не пришло котировок. Yahoo не ответил или тикер сейчас недоступен."
        )
    close = frame["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = pd.to_numeric(close, errors="coerce").dropna()
    if getattr(close.index, "tz", None) is not None:
        close.index = close.index.tz_convert(None)
    monthly = _to_monthly(close)
    if len(monthly) < MIN_MONTHS:
        raise ValueError(f"По {ticker} меньше {MIN_MONTHS} месяцев.")
    return monthly


def _read_table(data: bytes) -> pd.DataFrame:
    if not data:
        raise ValueError("Файл пустой.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Файл больше 5 МБ. Для месячного ряда это слишком много.")
    last_error = "не удалось разобрать CSV"
    for kwargs in (
        {"sep": None, "engine": "python"},
        {"sep": ";", "decimal": ","},
        {"sep": ",", "decimal": ","},
    ):
        try:
            frame = pd.read_csv(io.BytesIO(data), **kwargs)
        except Exception as exc:
            last_error = str(exc)
            continue
        if frame.shape[1] >= 2 and len(frame):
            return frame
    raise ValueError(f"Не удалось разобрать CSV: {last_error}")


def _series_from_frame(frame: pd.DataFrame, date_column: str, value_column: str) -> pd.Series:
    if date_column not in frame.columns or value_column not in frame.columns:
        raise ValueError("В файле нет выбранных колонок.")
    if date_column == value_column:
        raise ValueError("Колонка даты и колонка значения должны быть разными.")
    dates = _parse_dates(frame[date_column])
    values = pd.to_numeric(
        frame[value_column].astype(str).str.replace(" ", "", regex=False).str.replace(",", ".", regex=False),
        errors="coerce",
    )
    series = pd.Series(values.to_numpy(), index=dates).dropna().sort_index()
    if series.empty:
        raise ValueError("В выбранных колонках нет пар «дата — число».")
    monthly = _to_monthly(series)
    if len(monthly) < 2:
        raise ValueError("После сведения к месяцам в ряде меньше двух точек.")
    return monthly


def _parse_dates(column: pd.Series) -> pd.Series:
    text = column.astype(str)
    dayfirst = text.str.contains(r"\d{1,2}\.\d{1,2}\.\d{4}", regex=True).any()
    parsed = pd.to_datetime(column, errors="coerce", dayfirst=bool(dayfirst))
    if parsed.notna().mean() < 0.8:
        raise ValueError("Колонка даты не читается. Нужна колонка, где почти все ячейки — даты.")
    return parsed


def _guess_date_column(frame: pd.DataFrame) -> int:
    names = [str(column).strip().lower() for column in frame.columns]
    for hint in ("date", "дата", "month", "period", "время"):
        if hint in names:
            return names.index(hint)
    for index, column in enumerate(frame.columns):
        parsed = pd.to_datetime(frame[column], errors="coerce")
        if parsed.notna().mean() >= 0.8:
            return index
    return 0


def _guess_value_column(frame: pd.DataFrame) -> int:
    names = [str(column).strip().lower() for column in frame.columns]
    for hint in ("price", "close", "value", "brent", "wti", "цена", "значение"):
        if hint in names:
            return names.index(hint)
    best = 0
    best_score = -1.0
    for index, column in enumerate(frame.columns):
        numeric = pd.to_numeric(frame[column], errors="coerce")
        score = float(numeric.notna().mean())
        if score > best_score:
            best = index
            best_score = score
    return best


def _to_monthly(series: pd.Series) -> pd.Series:
    """Одна точка на месяц. Дневной ряд усредняется, дыра длиннее месяца не замазывается."""
    series = series.sort_index()
    series = series[~series.index.duplicated(keep="last")]
    deltas = series.index.to_series().diff().dt.days.dropna()
    if len(deltas) and float(deltas.median()) < 20:
        monthly = series.resample("MS").mean()
    else:
        monthly = series.copy()
        monthly.index = monthly.index.to_period("M").to_timestamp()
        monthly = monthly.groupby(level=0).mean()
    monthly = monthly.sort_index().asfreq("MS")
    missing = int(monthly.isna().sum())
    filled = monthly.interpolate(method="time", limit=1)
    if filled.isna().any():
        raise ValueError("В ряде пропуск длиннее одного месяца. Заполните его в CSV или отрежьте дыру.")
    filled = filled.astype(float)
    filled.index.freq = "MS"
    filled.attrs["filled"] = missing
    return filled


def _month_start(month: str) -> str:
    """`YYYY-MM` → первый день месяца. Уже полная дата остаётся как есть."""
    if len(month) == 7:
        return month + "-01"
    return month


def _dump_mapping(params) -> dict:
    return {str(name): round(float(value), 6) for name, value in params.items()}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _write_text(path: Path, text: str) -> None:
    """Как в documents.py: временный файл, чтобы оборванная запись не оставила пустой JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _fetch_url_allowed(url: str) -> None:
    """Пускает только публичный http(s). Внутренние адреса и редиректы запрещены."""
    import ipaddress
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Разрешены только ссылки http и https.")
    host = parsed.hostname.lower()
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(host, None)}
    except socket.gaierror as exc:
        raise ValueError(f"Адрес {host} не открывается.") from exc
    for raw in addresses:
        ip = ipaddress.ip_address(raw)
        if not ip.is_global:
            raise ValueError("Локальные и внутренние адреса запрещены.")


def _download_limited(url: str) -> bytes:
    """Качает не больше лимита и не следует редиректам: редирект мог бы увести внутрь сети."""
    _fetch_url_allowed(url)
    try:
        response = requests.get(
            url,
            timeout=60,
            stream=True,
            allow_redirects=False,
            headers={"User-Agent": "Mozilla/5.0"},
        )
    except requests.RequestException as exc:
        raise ValueError(f"Не удалось скачать {url}: {exc}") from exc
    if 300 <= response.status_code < 400:
        response.close()
        raise ValueError("Ссылка с редиректом не скачивается.")
    try:
        response.raise_for_status()
        chunks = []
        total = 0
        for chunk in response.iter_content(64 * 1024):
            total += len(chunk)
            if total > AGENT_FETCH_MAX_BYTES:
                raise ValueError("Файл больше 20 МБ.")
            chunks.append(chunk)
    finally:
        response.close()
    return b"".join(chunks)


def agent_fetch_dataset(
    source: str,
    identifier: str,
    title: str,
    unit: str,
    until: date,
) -> dict:
    """Скачивает ряд для агента в проверочном режиме. Обрезка — по `until`."""
    source = (source or "").strip().lower()
    identifier = (identifier or "").strip()
    title = (title or "").strip() or identifier or "Ряд агента"
    unit = (unit or "").strip() or "ед."
    if not identifier and source != "csv_url":
        return {"error": "Не указан id, тикер или ссылка."}
    try:
        if source == "eia":
            code = identifier[:-4] if identifier.lower().endswith(".xls") else identifier
            if not code.lower().endswith("m"):
                code += "m"
            url = f"https://www.eia.gov/dnav/pet/hist_xls/{code}.xls"
            raw = _download_limited(url)
            tmp = CACHE_DIR / "_agent_eia.xls"
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(raw)
            try:
                series, _ = _parse_eia_xls(tmp)
            finally:
                tmp.unlink(missing_ok=True)
        elif source == "fred":
            frame = _read_table(
                _download_limited(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={identifier}")
            )
            series = _series_from_frame(
                frame,
                frame.columns[_guess_date_column(frame)],
                frame.columns[_guess_value_column(frame)],
            )
        elif source == "yahoo":
            series = _download_futures(identifier)
        elif source == "csv_url":
            frame = _read_table(_download_limited(identifier))
            series = _series_from_frame(
                frame,
                frame.columns[_guess_date_column(frame)],
                frame.columns[_guess_value_column(frame)],
            )
        else:
            return {"error": f"Источник «{source}» не поддерживается: eia, fred, yahoo, csv_url."}
    except Exception as exc:
        return {"error": str(exc)}
    series = cutoff_gate.clip_series_index(_to_monthly(series), until)
    if series.empty:
        return {"error": "После обрезки по отсечке ряд пуст."}
    dataset_id = "agent-" + uuid.uuid4().hex[:8]
    _write_dataset(
        dataset_id=dataset_id,
        title=title,
        series=series,
        unit=unit,
        kind="agent",
        source=f"Скачано агентом ({source}) на отсечку {until.isoformat()}.",
        folder=UPLOADS_DIR,
        as_of=until.isoformat(),
    )
    months = min(SERIES_WINDOW_DEFAULT, len(series))
    window = _window(dataset_id, max(2, months), until=until)
    return {
        "dataset_id": dataset_id,
        "title": title,
        "unit": unit,
        "rows": window["rows"],
        "start": window["start"],
        "end": window["end"],
        "points": window["points"],
        "as_of": until.isoformat(),
        "note": "Ряд сохранён. Для графика вызови draw_chart с этим dataset_id.",
    }


def main(argv: list[str]) -> None:
    if "--download" in argv:
        download_builtin()
        print("снимки EIA записаны")
    if "--fit" in argv:
        ids = build_pretrained()
        print("обучено:", ", ".join(ids))
    if "--check" in argv:
        for spec in PRETRAINED_SPECS:
            artifact = _read_artifact(spec["id"])
            shock = -1.0 if spec["method"] == "regression" else None
            result = compute(artifact, 3, shock, shock_omitted=False)
            end = result["points"][-1]
            print(
                spec["id"],
                result["last"]["date"],
                result["last"]["price"],
                "->",
                end["date"],
                end["forecast"],
                f"[{end['lower']}, {end['upper']}]",
            )


if __name__ == "__main__":
    import sys

    main(sys.argv)
