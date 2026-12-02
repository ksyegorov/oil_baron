"""Векторный график в ответе чата.

Модель не присылает ни SVG, ни спецификацию ECharts. И то и другое легко
сломать, а цвета текста модели не знают, светлая сейчас тема или тёмная.
Она передаёт ряды чисел. Здесь они проверяются и становятся option для
``st.echarts_chart(..., renderer="svg")``: это настоящий SVG, с осью,
легендой и подсказкой у точки.

Цифры функция не ищет и не дополняет. На графике только готовый ряд:
его прислала модель или, если она назвала dataset_id, подставил
`forecast.attach_chart_series` из уже сохранённого CSV. Файл здесь не открывается.
"""

import math

# Три картинки на ответ хватает для разбора и не превращает чат в простыню.
MAX_CHARTS = 3
# Четыре ряда ещё читаются. Пятый — уже другой график.
MAX_SERIES = 4
# Помесячно на шесть лет. Дневной ряд сюда не влезает: его просят сжать.
MAX_POINTS = 72

# Цвета одни и те же в светлой и тёмной теме: не слишком тёмные для чёрного
# фона и не слишком бледные для белого. Полоса интервала берёт тот же цвет.
SERIES_COLORS = ("#4c8dff", "#ff6b5a", "#2fbf9b", "#f0b429", "#c792ea")


def chart_tool(dataset_listing: str = "") -> dict:
    """Описание ``draw_chart`` для модели в формате OpenAI tools.

    ``dataset_listing`` — какие CSV уже лежат на диске. Пустая строка значит,
    что список рядов в этот вызов не передали: рисовать по ``dataset_id`` тогда нечем.
    """
    saved = (
        f" Сохранённые ряды, их можно рисовать по dataset_id без копирования точек: {dataset_listing}"
        if dataset_listing
        else ""
    )
    return {
        "type": "function",
        "function": {
            "name": "draw_chart",
            "description": (
                "Рисует пользователю векторный график. "
                "Вызывай только если пользователь просит график или показать динамику: "
                "цена нефти или газа во времени, добыча, экспорт, загрузка, путь прогноза. "
                "По своей инициативе график не рисуй: если пользователь его не просил, "
                "вызов вернёт ошибку и ничего не нарисует. "
                "Один вызов — один график и одна единица измерения. "
                "Несколько рядов — только с общей осью и той же единицей, "
                "например Brent и WTI в долларах за баррель. Разные единицы — разные графики. "
                "kind=line — динамика, ось Y подстраивается под размах, а не под ноль. "
                "kind=bar — сравнение категорий, столбцы от нуля. "
                "Не выдумывай точки и не продлевай ряд по памяти. "
                "Сохранённый CSV (спот Brent, WTI, запасы, свой файл) рисуй так: "
                "у ряда укажи dataset_id и last_months, массив points не передавай. "
                "Точки прочитаются из файла. В новостях такой ряд не ищи. "
                "Чужие числа бери только из read_series, forecast_price, фрагмента отчёта, "
                "новости или сообщения пользователя. "
                f"Не больше {MAX_CHARTS} графиков на ответ и {MAX_POINTS} точек в ряду. "
                "График пользователь видит сам: в текст не копируй таблицу точек."
                f"{saved}"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Короткое название, например «Спот Brent и WTI».",
                    },
                    "unit": {
                        "type": "string",
                        "description": "Единица оси Y: USD/барр., млн барр./сут, млрд м³.",
                    },
                    "source": {
                        "type": "string",
                        "description": (
                            "Откуда числа: издание или модель, период. "
                            "Если ряд продиктовал пользователь — так и напиши."
                        ),
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["line", "bar"],
                        "description": "line — динамика, bar — сравнение категорий. По умолчанию line.",
                    },
                    "last_months": {
                        "type": "integer",
                        "description": (
                            "Сколько последних месяцев взять из dataset_id. "
                            "Для «последний год» — 12. От 2 до 72. "
                            "Для ряда, который передан точками, поле не нужно."
                        ),
                    },
                    "series": {
                        "type": "array",
                        "description": f"От 1 до {MAX_SERIES} рядов с общей осью X.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "Имя в легенде: Brent, WTI, Саудовская Аравия.",
                                },
                                "dataset_id": {
                                    "type": "string",
                                    "description": (
                                        "id сохранённого CSV, например brent-spot. "
                                        "Тогда points не передавай."
                                    ),
                                },
                                "last_months": {
                                    "type": "integer",
                                    "description": "Хвост этого ряда, если он короче общего last_months.",
                                },
                                "points": {
                                    "type": "array",
                                    "description": (
                                        "Точки по порядку оси X, если ряда нет в CSV. "
                                        'Пример: {"x": "2024-01", "y": 80.1}. '
                                        "Для полосы прогноза добавь lower и upper — "
                                        "границы, как их вернула функция, без своего интервала. "
                                        "При dataset_id это поле не передавай."
                                    ),
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "x": {
                                                "type": "string",
                                                "description": "Подпись оси: 2024-01, 2025 или страна.",
                                            },
                                            "y": {"type": "number"},
                                            "lower": {"type": "number"},
                                            "upper": {"type": "number"},
                                        },
                                        "required": ["x", "y"],
                                    },
                                },
                            },
                            "required": ["name"],
                        },
                    },
                },
                "required": ["title", "unit", "source", "series"],
            },
        },
    }


def prepare(arguments: dict) -> dict:
    """Проверяет аргументы вызова.

    Успех — ``chart`` для экрана и короткий ``message`` для модели.
    Ошибка — ``error``: график не рисуем, модель может исправить вызов.
    """
    if not isinstance(arguments, dict) or arguments.get("_broken"):
        return _fail("Аргументы не JSON. Нужен объект с title, unit, source и series.")
    title = _text(arguments.get("title"), 140)
    if not title:
        return _fail("Нужен заголовок графика.")
    unit = _text(arguments.get("unit"), 40)
    if not unit:
        return _fail("Нужна единица измерения, например USD/барр. или млн барр./сут.")
    source = _text(arguments.get("source"), 300)
    if not source:
        return _fail("Нужен источник чисел: кто опубликовал ряд и за какой период.")
    kind, kind_error = _kind(arguments.get("kind"))
    if kind_error:
        return _fail(kind_error)
    series, series_error = _series(arguments, title, kind)
    if series_error:
        return _fail(series_error)
    chart = {"title": title, "unit": unit, "source": source, "kind": kind, "series": series}
    return {"chart": chart, "message": _ack(chart)}


def caption(chart: dict) -> str:
    """Одна строка в ход работы: что именно попросили нарисовать."""
    kind = "линия" if chart["kind"] == "line" else "столбцы"
    names = ", ".join(f"{item['name']} · {len(item['points'])}" for item in chart["series"])
    return f"{chart['title']} · {kind} · {chart['unit']} · {names}"


def alt_text(chart: dict) -> str:
    """Короткое описание для чтения с экрана. Не пересказ всех точек."""
    names = ", ".join(item["name"] for item in chart["series"])
    return f"{chart['title']}. {chart['unit']}. {names}. {chart['source']}"


def chart_height(chart: dict) -> int:
    """Высота блока: снизу место под ползунок, если точек много, и под длинные подписи столбцов."""
    categories = _categories(chart["series"])
    height = 400
    if len(categories) > 24:
        height += 36
    if chart["kind"] == "bar" and any(len(label) > 10 for label in categories):
        height += 36
    return height


def option(chart: dict) -> dict:
    """Собирает option ECharts из уже проверенного графика.

    Ось цены не начинается с нуля: иначе линия Brent в диапазоне 70–90
    превращается в почти ровную черту у верхнего края. Столбцы, наоборот,
    растут от нуля, чтобы страны с добычей 2 и 9 не выглядели близкими.
    """
    categories = _categories(chart["series"])
    columns = _columns(chart["series"], categories)
    series, tooltip = _echart_series(chart["kind"], columns)
    show_legend = len(columns) > 1
    # Ползунок нужен длинному ряду. Полтора года помесячно и так читаются.
    zoom = len(categories) > 24
    rotate = chart["kind"] == "bar" and any(len(label) > 10 for label in categories)
    # Заголовок и легенда слева, сетка ниже них. Иначе подпись ряда
    # садится на единицу измерения, а последняя дата обрезается краем.
    top = 104 if show_legend else 72
    bottom = 58 if zoom else 18
    if rotate:
        bottom += 28
    spec = {
        "title": {
            "text": chart["title"],
            "subtext": chart["unit"],
            "left": 8,
            "top": 6,
            "itemGap": 6,
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": tooltip,
            "confine": True,
            "axisPointer": {"type": "line" if chart["kind"] == "line" else "shadow"},
        },
        "legend": {
            "show": show_legend,
            "data": [item["name"] for item in columns],
            "top": 58,
            "left": 8,
            "icon": "circle",
            "itemWidth": 8,
            "itemHeight": 8,
        },
        "grid": {"left": 12, "right": 28, "top": top, "bottom": bottom, "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": categories,
            "boundaryGap": True,
            "axisLabel": {"hideOverlap": True, "rotate": 30 if rotate else 0},
        },
        "yAxis": {
            "type": "value",
            "scale": chart["kind"] == "line",
            "splitNumber": 4,
            "splitLine": {"lineStyle": {"type": "dashed"}},
        },
        "series": series,
        "animationDuration": 450,
    }
    if zoom:
        spec["dataZoom"] = [
            {"type": "inside"},
            {"type": "slider", "height": 18, "bottom": 8},
        ]
    return spec


def _fail(text: str) -> dict:
    return {"error": text}


def _ack(chart: dict) -> dict:
    band = any(
        point.get("lower") is not None
        for item in chart["series"]
        for point in item["points"]
    )
    return {
        "shown": True,
        "title": chart["title"],
        "kind": chart["kind"],
        "unit": chart["unit"],
        "series": [item["name"] for item in chart["series"]],
        "point_count": max(len(item["points"]) for item in chart["series"]),
        "band": band,
        "note": (
            "График уже показан пользователю. Не перечисляй все точки. "
            "Напиши, что на нём видно, и назови единицу, период и источник."
        ),
    }


def _kind(value) -> tuple[str, str]:
    if value is None or value == "":
        return "line", ""
    kind = str(value).strip().lower()
    if kind in ("line", "bar"):
        return kind, ""
    return "", "kind должен быть line или bar."


def _series(arguments: dict, title: str, kind: str) -> tuple[list[dict], str]:
    raw = arguments.get("series")
    if raw is None and (arguments.get("points") is not None or arguments.get("x") is not None):
        # Один ряд модель иногда кладёт рядом с заголовком, без обёртки series.
        raw = [
            {
                "name": title,
                "points": arguments.get("points"),
                "x": arguments.get("x"),
                "y": arguments.get("y"),
                "lower": arguments.get("lower"),
                "upper": arguments.get("upper"),
            }
        ]
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        return [], "Нужен хотя бы один ряд в series."
    if len(raw) > MAX_SERIES:
        return [], f"Рядов больше {MAX_SERIES}. Разнеси их по разным графикам."
    series: list[dict] = []
    for index, item in enumerate(raw):
        parsed, error = _one_series(item, index, title if len(raw) == 1 else "", kind)
        if error:
            return [], error
        series.append(parsed)
    names = [item["name"] for item in series]
    if len(names) != len(set(names)):
        return [], "Имена рядов на одном графике должны различаться."
    categories = _categories(series)
    if len(categories) > MAX_POINTS:
        return [], (
            f"Слишком много точек ({len(categories)}). "
            f"Оставь не больше {MAX_POINTS}: помесячно или по кварталам."
        )
    return series, ""


def _one_series(raw, index: int, fallback_name: str, kind: str) -> tuple[dict, str]:
    place = f"Ряд {index + 1}"
    if not isinstance(raw, dict):
        return {}, f"{place} должен быть объектом с name и points."
    name = _text(raw.get("name"), 60) or fallback_name
    if not name:
        return {}, f"У ряда {index + 1} нет имени."
    place = f"Ряд «{name}»"
    points, error = _points(raw, place)
    if error:
        return {}, error
    if kind == "line" and len(points) < 2:
        return {}, f"Для линии у ряда «{name}» нужно минимум две точки."
    band = any(point.get("lower") is not None or point.get("upper") is not None for point in points)
    if band and kind != "line":
        return {}, "Интервал lower/upper рисуется только на линейном графике."
    if band:
        for point in points:
            lower, upper = point.get("lower"), point.get("upper")
            if (lower is None) != (upper is None):
                return {}, (
                    f"У ряда «{name}» в точке «{point['x']}» указана только одна граница интервала."
                )
            if lower is not None and upper is not None and lower > upper:
                return {}, (
                    f"У ряда «{name}» в точке «{point['x']}» нижняя граница выше верхней."
                )
    cleaned = []
    for point in points:
        item = {"x": point["x"], "y": point["y"]}
        if band:
            item["lower"] = point.get("lower")
            item["upper"] = point.get("upper")
        cleaned.append(item)
    return {"name": name, "points": cleaned}, ""


def _points(raw: dict, place: str) -> tuple[list[dict], str]:
    has_objects = raw.get("points") is not None
    has_columns = raw.get("x") is not None or raw.get("y") is not None
    if has_objects and has_columns:
        return [], f"{place}: передай либо points, либо массивы x и y."
    if has_objects:
        return _object_points(raw.get("points"), place)
    if has_columns:
        return _column_points(raw, place)
    return [], f"{place}: нет точек."


def _object_points(raw, place: str) -> tuple[list[dict], str]:
    if not isinstance(raw, list) or not raw:
        return [], f"{place}: нет точек."
    if len(raw) > MAX_POINTS:
        return [], _too_many(len(raw))
    points = []
    seen: set[str] = set()
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            return [], f"{place}: точка {index} должна быть объектом с x и y."
        try:
            label = _label(item.get("x"))
        except ValueError:
            return [], f"{place}: у точки {index} нет подписи оси X."
        if label in seen:
            return [], f"{place}: подпись «{label}» повторяется."
        seen.add(label)
        try:
            value = _number(item.get("y"))
        except ValueError:
            return [], f"{place}: значение «{item.get('y')}» не число."
        point = {"x": label, "y": value}
        if "lower" in item or "upper" in item:
            try:
                point["lower"] = None if item.get("lower") is None else _number(item.get("lower"))
                point["upper"] = None if item.get("upper") is None else _number(item.get("upper"))
            except ValueError:
                return [], f"{place}: граница интервала в точке «{label}» не число."
        points.append(point)
    return points, ""


def _column_points(raw: dict, place: str) -> tuple[list[dict], str]:
    labels = raw.get("x")
    values = raw.get("y")
    if not isinstance(labels, list) or not isinstance(values, list) or not labels:
        return [], f"{place}: нужны массивы x и y одной длины."
    if len(labels) != len(values):
        return [], f"{place}: длина x и y не совпадает."
    if len(labels) > MAX_POINTS:
        return [], _too_many(len(labels))
    lowers = raw.get("lower")
    uppers = raw.get("upper")
    if (lowers is None) != (uppers is None):
        return [], f"{place}: для интервала нужны оба массива, lower и upper."
    if lowers is not None and (
        not isinstance(lowers, list)
        or not isinstance(uppers, list)
        or len(lowers) != len(labels)
        or len(uppers) != len(labels)
    ):
        return [], f"{place}: lower и upper должны быть той же длины, что и x."
    points = []
    for index, label_raw in enumerate(labels):
        item = {"x": label_raw, "y": values[index]}
        if lowers is not None:
            item["lower"] = lowers[index]
            item["upper"] = uppers[index]
        points.append(item)
    return _object_points(points, place)


def _too_many(count: int) -> str:
    return (
        f"Слишком много точек ({count}). "
        f"Оставь не больше {MAX_POINTS}: помесячно или по кварталам."
    )


def _categories(series: list[dict]) -> list[str]:
    """Порядок оси — порядок первого появления подписи, без сортировки.

    «Саудовская Аравия, Россия, США» нельзя упорядочивать по алфавиту,
    а даты модель и так присылает по времени. Чужой порядок мы не угадываем.
    """
    ordered: list[str] = []
    seen: set[str] = set()
    for item in series:
        for point in item["points"]:
            if point["x"] not in seen:
                seen.add(point["x"])
                ordered.append(point["x"])
    return ordered


def _columns(series: list[dict], categories: list[str]) -> list[dict]:
    columns = []
    for item in series:
        by_x = {point["x"]: point for point in item["points"]}
        band = any(point.get("lower") is not None for point in item["points"])
        values, lowers, uppers = [], [], []
        for label in categories:
            point = by_x.get(label)
            values.append(None if point is None else point["y"])
            if not band:
                continue
            lowers.append(None if point is None else point.get("lower"))
            uppers.append(None if point is None else point.get("upper"))
        columns.append(
            {"name": item["name"], "y": values, "lower": lowers, "upper": uppers, "band": band}
        )
    return columns


def _echart_series(kind: str, columns: list[dict]) -> tuple[list[dict], str]:
    """Видимые ряды идут первыми: подсказка ссылается на них по номеру.

    Полоса — два служебных ряда без подписи. В строке подсказки их нет,
    иначе вместо границы пользователь увидел бы ширину полосы.
    """
    visible: list[dict] = []
    bands: list[dict] = []
    lines = ["{b}"]
    cursor = 0
    symbols = _show_symbols(columns)
    for index, column in enumerate(columns):
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        visible.append(_value_series(kind, column["name"], column["y"], color, symbols))
        lines.append(f"{_tooltip_name(column['name'])}: {{c{cursor}}}")
        cursor += 1
        if column["band"]:
            visible.append(_bound_series(column["name"], "нижняя", column["lower"], color))
            visible.append(_bound_series(column["name"], "верхняя", column["upper"], color))
            lines.append(
                f"{_tooltip_name(column['name'])}, интервал: {{c{cursor}}}–{{c{cursor + 1}}}"
            )
            cursor += 2
            bands.extend(_band_series(index, column["lower"], column["upper"], color))
    return visible + bands, "<br/>".join(lines)


def _show_symbols(columns: list[dict]) -> bool:
    longest = max(len(column["y"]) for column in columns)
    return longest <= 24


def _value_series(kind: str, name: str, values: list, color: str, symbols: bool) -> dict:
    if kind == "bar":
        return {
            "name": name,
            "type": "bar",
            "data": values,
            "barMaxWidth": 42,
            "itemStyle": {"color": color, "borderRadius": [4, 4, 0, 0]},
            "emphasis": {"focus": "series"},
            "z": 3,
        }
    return {
        "name": name,
        "type": "line",
        "data": values,
        "showSymbol": symbols,
        "symbol": "circle",
        "symbolSize": 7,
        "connectNulls": False,
        "lineStyle": {"color": color, "width": 2.5},
        "itemStyle": {"color": color},
        "emphasis": {"focus": "series"},
        "z": 3,
    }


def _bound_series(name: str, edge: str, values: list, color: str) -> dict:
    """Пунктир границы. В легенде его нет: туда попадают только основные имена."""
    return {
        "name": f"{name} · {edge}",
        "type": "line",
        "data": values,
        "showSymbol": False,
        "connectNulls": False,
        "lineStyle": {"color": color, "width": 1.25, "type": "dashed", "opacity": 0.85},
        "itemStyle": {"color": color},
        "emphasis": {"disabled": True},
        "z": 2,
    }


def _band_series(index: int, lowers: list, uppers: list, color: str) -> list[dict]:
    """Заливка между нижней границей и верхней.

    Нижний ряд невидимый и задаёт основание. Верхний кладётся на него
    стопкой, поэтому в данных у него не сама верхняя цена, а ширина полосы.
    """
    widths = [
        None if lower is None or upper is None else upper - lower
        for lower, upper in zip(lowers, uppers)
    ]
    stack = f"band{index}"
    hidden = {
        "type": "line",
        "stack": stack,
        "symbol": "none",
        "connectNulls": False,
        "silent": True,
        "lineStyle": {"width": 0, "opacity": 0},
        "emphasis": {"disabled": True},
        "tooltip": {"show": False},
        "z": 1,
    }
    return [
        {**hidden, "name": f"band-base-{index}", "data": lowers, "areaStyle": {"opacity": 0}},
        {
            **hidden,
            "name": f"band-width-{index}",
            "data": widths,
            "areaStyle": {"color": _rgba(color, 0.18), "opacity": 1},
        },
    ]


def _tooltip_name(name: str) -> str:
    """Имя попадает в HTML подсказки. Скобки шаблона и теги из текста убираем."""
    safe = (
        name.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("{", "(")
        .replace("}", ")")
    )
    return safe


def _rgba(color: str, alpha: float) -> str:
    red = int(color[1:3], 16)
    green = int(color[3:5], 16)
    blue = int(color[5:7], 16)
    return f"rgba({red},{green},{blue},{alpha})"


def _text(value, limit: int) -> str:
    if value is None:
        return ""
    compact = " ".join(str(value).split())
    if len(compact) > limit:
        return compact[: limit - 1].rstrip() + "…"
    return compact


def _label(value) -> str:
    if isinstance(value, bool) or value is None:
        raise ValueError
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        value = int(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    text = _text(value, 48)
    if not text:
        raise ValueError
    return text


def _number(value):
    """Число из int, float или строки. bool — не число: иначе True стало бы 1."""
    if isinstance(value, bool) or value is None:
        raise ValueError
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip().replace("\u00a0", "").replace(" ", "").replace(",", ".")
        if not text:
            raise ValueError
        number = float(text)
    if not math.isfinite(number) or abs(number) > 1e15:
        raise ValueError
    rounded = round(number, 6)
    if rounded.is_integer() and abs(rounded) < 10**12:
        return int(rounded)
    return rounded
