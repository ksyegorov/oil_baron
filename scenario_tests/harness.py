"""Вызов агента, жёсткие проверки и судья для прогона сценариев.

Здесь нет разбора `docs/scenarios.md`. Функции ниже только достают из хода
то, что сценарий уже решил проверить: имена вызовов, числа, ссылки.
Какой вызов считать верным, написано в `cases.py` у конкретного сценария.
"""

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from urllib.parse import urlsplit

from openai import OpenAI

from backend import agent, documents, forecast, news

# Пока флаг выключен, запись списка моделей попала бы в data/forecast/state.json.
isolated = False

JUDGE_PROMPT = """Ты проверяешь готовый ответ аналитика по одному критерию.
Не оценивай стиль, длину и красоту формулировок.
Не требуй разделов и поисков, которых нет в критерии.
Сомневаешься — ставь ok true. ok false только когда критерий явно нарушен.
Ответ строго JSON без текста вокруг:
{"ok": true}
или
{"ok": false, "why": "что нарушено, до 40 слов"}"""


class Skip(Exception):
    """Предусловие сценария не выполнено. Это не провал агента."""


@dataclass
class Turn:
    """Ответ так, как его увидел бы чат: текст после доработки и ход работы."""

    question: str = ""
    answer: str = ""
    trace: list = field(default_factory=list)
    error: str = ""
    needs: list = field(default_factory=list)


@dataclass
class Check:
    kind: str
    name: str
    ok: bool
    detail: str = ""


class Report:
    """Журнал одного сценария. Проверки пишутся в лог сразу, не пачкой в конце."""

    def __init__(self, llm: agent.LLM, logger: logging.Logger):
        self.llm = llm
        self.logger = logger
        self.client = OpenAI(api_key=llm.api_key, base_url=llm.base_url, timeout=180.0)
        self.checks: list[Check] = []

    def line(self, message: str) -> None:
        self.logger.info(message)

    def hard(self, name: str, ok: bool, detail: str = "") -> None:
        self._add("ЖЁСТКО", name, bool(ok), detail)

    def sense(self, turn: Turn, name: str, criterion: str) -> None:
        """Смысловая проверка. Судья не видит ход, только вопрос, ответ и критерий."""
        if turn.error or not turn.answer.strip():
            self._add("СМЫСЛ", name, False, "ответа нет, судья не вызывался")
            return
        ok, why = judge(self, turn.question, turn.answer, criterion)
        if ok is None:
            self._add("СМЫСЛ", name, False, why or "ответ судьи не разобран")
            return
        detail = why or "критерий выполнен"
        if not ok:
            detail = f"{detail} | критерий: {clip(criterion, 240)}"
        self._add("СМЫСЛ", name, ok, detail)

    def passed(self) -> bool:
        return bool(self.checks) and all(item.ok for item in self.checks)

    def show(self, turn: Turn) -> None:
        if turn.error:
            self.line(f"Ошибка хода: {turn.error}")
        self.line("Ход:")
        if not turn.trace:
            self.line("  пусто")
        for step in turn.trace:
            kind = step.get("kind")
            if kind == "call":
                self.line(
                    f"  вызов {step.get('name')} {clip(step.get('arguments') or '', 400)}"
                )
            elif kind == "result":
                self.line(f"  {step.get('title')}")
            elif kind == "review":
                self.line(f"  проверка fits={step.get('fits')} {clip(step.get('text') or '', 200)}")
            elif kind == "note":
                self.line(f"  заметка: {step.get('title')}")
            elif kind == "reasoning":
                self.line(f"  рассуждение: {clip(step.get('text') or '', 240)}")
        self.line("Ответ:")
        self.line(clip(turn.answer, 4000) or "—")

    def _add(self, kind: str, name: str, ok: bool, detail: str) -> None:
        self.checks.append(Check(kind, name, ok, detail))
        mark = "ПРОШЁЛ" if ok else "НЕ ПРОШЁЛ"
        tail = f" — {detail}" if detail else ""
        self.line(f"  {kind} {mark} — {name}{tail}")


def isolate_forecast_state() -> Path:
    """Уводит список загруженных моделей из data/forecast/state.json.

    Сценарии загружают и выгружают модели. Писать это в файл пользователя
    нельзя: после прогона у него в чате оказались бы чужие карточки.
    """
    global isolated
    folder = Path(tempfile.mkdtemp(prefix="oil-baron-scenarios-"))
    forecast.STATE_PATH = folder / "state.json"
    forecast.write_state({"loaded": []})
    isolated = True
    return folder


def use_models(*model_ids: str) -> None:
    """Включает ровно эти модели на время сценария. Вызывать до вопроса."""
    if not isolated:
        raise RuntimeError(
            "Список моделей ещё смотрит в data/forecast/state.json. "
            "Сначала isolate_forecast_state."
        )
    known = {card.id for card in forecast.list_models()}
    missing = [model_id for model_id in model_ids if model_id not in known]
    if missing:
        raise RuntimeError("Нет такой модели: " + ", ".join(missing))
    forecast.write_state({"loaded": list(model_ids)})


def number_of(fn) -> int:
    match = re.fullmatch(r"scenario_(\d+)", fn.__name__)
    if not match:
        raise ValueError(f"Функция сценария называется scenario_NN, а не {fn.__name__}.")
    return int(match.group(1))


def clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def assemble(events) -> Turn:
    """Склеивает события `reply` так же, как чат.

    Доработка приходит после сигнала `reset_answer`: черновик на экране
    заменяется, в ответ попадает только новый текст. Рассуждение дописывается
    в ход в момент, когда начинается шаг или текст.
    """
    answer = ""
    trace: list = []
    needs: list = []
    pending = ""

    def commit() -> None:
        nonlocal pending
        text = pending.strip()
        pending = ""
        if text:
            trace.append({"kind": "reasoning", "text": text})

    for event in events:
        if isinstance(event, agent.ReasoningChunk):
            pending += event.text
            continue
        if isinstance(event, dict):
            if event.get("kind") == "needs":
                needs.extend(event.get("items") or [])
                continue
            if event.get("kind") == "reset_answer":
                answer = ""
                continue
            commit()
            trace.append(event)
            continue
        if isinstance(event, str):
            commit()
            answer += event
    commit()
    return Turn(answer=answer, trace=trace, needs=needs)


def collect(llm: agent.LLM, question: str, mode: str) -> Turn:
    messages = agent.request_messages(
        agent.read_system_prompt(),
        [{"role": "user", "content": question}],
    )
    sources = news.read_sources()
    events = []
    error = ""
    try:
        for event in agent.reply(llm, messages, sources, mode):
            events.append(event)
    except Exception as exc:
        error = str(exc).splitlines()[0][:500]
    turn = assemble(events)
    turn.question = question
    turn.error = error
    return turn


def ask(report: Report, question: str, mode: str) -> Turn:
    loaded = forecast.read_state()["loaded"]
    report.line(f"Вопрос: {question}")
    report.line(f"Режим поиска: {mode}")
    report.line("Загружены модели: " + (", ".join(loaded) or "нет"))
    try:
        turn = collect(report.llm, question, mode)
    except Exception as exc:
        turn = Turn(question=question, error=str(exc).splitlines()[0][:500])
    report.show(turn)
    return turn


def calls(turn: Turn, name: str | None = None) -> list[dict]:
    found = [step for step in turn.trace if step.get("kind") == "call"]
    if name is None:
        return found
    return [step for step in found if step.get("name") == name]


def call_args(step: dict) -> dict:
    try:
        data = json.loads(step.get("arguments") or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def payload(step: dict | None) -> dict:
    if not step:
        return {}
    try:
        data = json.loads(step.get("content") or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def pairs(trace: list) -> list[tuple[dict, dict | None]]:
    """Пара «вызов — ближайший результат». Заметка между ними пару не рвёт."""
    pending = None
    found: list[tuple[dict, dict | None]] = []
    for step in trace:
        if not isinstance(step, dict):
            continue
        if step.get("kind") == "call":
            if pending is not None:
                found.append((pending, None))
            pending = step
        elif step.get("kind") == "result" and pending is not None:
            found.append((pending, step))
            pending = None
    if pending is not None:
        found.append((pending, None))
    return found


def forbid(report: Report, turn: Turn, *names: str) -> None:
    for name in names:
        found = calls(turn, name)
        report.hard(f"{name} не вызывался", not found, f"вызовов {len(found)}")


def expect_review(report: Report, turn: Turn) -> None:
    reviews = [step for step in turn.trace if step.get("kind") == "review"]
    report.hard("ход дошёл до проверки ответа", bool(reviews))
    seen = False
    late = False
    for step in turn.trace:
        if step.get("kind") == "review":
            seen = True
        elif seen and step.get("kind") == "call":
            late = True
    report.hard("после проверки новых вызовов нет", not late)


def k_of(step: dict) -> int | None:
    raw = call_args(step).get("k")
    if raw in (None, ""):
        return documents.DEFAULT_K
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def days_of(step: dict) -> int | None:
    raw = call_args(step).get("days")
    if raw in (None, ""):
        return news.DEFAULT_DAYS
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


# Дата в заголовке (`01.12.2026`) совпадает с шаблоном десятичной, если смотреть
# только первые две группы. Для проверки цифр поставки и цены её вырезаем заранее.
_CALENDAR_DATE = re.compile(r"\d{1,2}[.,]\d{1,2}[.,]\d{2,4}")
# `30.11` без года. Запятая здесь не дата: в ответе ею пишут десятичную.
_SHORT_DATE = re.compile(r"(?<!\d)(\d{2})\.(\d{2})(?!\d)")
# Сразу после числа единица — это величина, даже если рядом стоит календарная дата.
_UNIT_AFTER = re.compile(r"^\s*(?:usd|долл|барр|млн|тыс|%|проц)", re.IGNORECASE)
# Подпись, без которой сумму и разность двух чисел материала не принимаем.
_GAP_WORD = re.compile(r"разрыв|разниц|минус|сумм|зазор|спред", re.IGNORECASE)


def _without_dates(text: str) -> str:
    """Полная дата и день.месяц без года рядом с ней. Место в строке сохраняется."""
    raw = text or ""
    chars = list(raw)
    full_spans = [match.span() for match in _CALENDAR_DATE.finditer(raw)]
    for start, end in full_spans:
        for index in range(start, end):
            chars[index] = " "
    for match in _SHORT_DATE.finditer(raw):
        start, end = match.span()
        if any(left <= start and end <= right for left, right in full_spans):
            continue
        day, month = int(match.group(1)), int(match.group(2))
        if not (1 <= day <= 31 and 1 <= month <= 12):
            continue
        if _UNIT_AFTER.match(raw[end:end + 12]):
            continue
        window = raw[max(0, start - 24):min(len(raw), end + 32)]
        if _CALENDAR_DATE.search(window):
            for index in range(start, end):
                chars[index] = " "
    return "".join(chars)


def decimals(text: str) -> list[str]:
    """Десятичные в тексте. Календарная дата десятичной не считается.

    Полная дата `01.12.2026` вырезается всегда. `30.11` без года — тоже, если
    рядом есть полная дата и сразу после числа нет единицы измерения.
    """
    masked = _without_dates(text or "")
    return [item.replace(",", ".") for item in re.findall(r"\d+[.,]\d+", masked)]


def decimal_in(text: str, number: str) -> bool:
    """То же значение в тексте: отброшенный хвост или перевод тыс. ↔ млн барр./сут.

    Разница, сумма и среднее сами здесь не находятся: в тексте должны лежать они,
    а не только слагаемые. Подписанную сумму и модуль разности смотрит
    `decimal_from_pair`.
    """
    target = _decimal(number)
    if target is None:
        return False
    places = _decimal_places(number)
    folded = _without_dates(text or "").replace(",", ".")
    for raw in re.findall(r"\d+(?:\.\d+)?", folded):
        source = _decimal(raw)
        if source is None:
            continue
        for scaled in (source, source / Decimal(1000), source * Decimal(1000)):
            if _rounded(scaled, places) == _rounded(target, places):
                return True
    return False


def decimal_from_pair(answer: str, blob: str, number: str) -> bool:
    """Сумма или модуль разности двух чисел ответа, которые уже есть в материале.

    Среднее не считается. Фраза должна называть разрыв, разницу, минус, сумму,
    зазор или спред: голое новое число рядом с двумя другими не проходит.
    """
    target = _decimal(number)
    if target is None or not _near_gap_word(answer, number):
        return False
    places = _decimal_places(number)
    grounded: list[Decimal] = []
    for raw in decimals(answer):
        if not decimal_in(blob, raw):
            continue
        value = _decimal(raw)
        if value is not None:
            grounded.append(value)
    rounded_target = _rounded(target, places)
    for index, left in enumerate(grounded):
        for right in grounded[index + 1:]:
            for combo in (abs(left - right), abs(left + right)):
                if _rounded(combo, places) == rounded_target:
                    return True
    return False


def _near_gap_word(text: str, number: str) -> bool:
    token = re.escape(number).replace(r"\.", r"[.,]")
    for match in re.finditer(rf"(?<!\d){token}(?!\d)", text or ""):
        window = (text or "")[max(0, match.start() - 180):match.end() + 40]
        if _GAP_WORD.search(window):
            return True
    return False


def _decimal(number: str) -> Decimal | None:
    try:
        return Decimal(str(number).replace(",", "."))
    except (InvalidOperation, ValueError):
        return None


def _decimal_places(number: str) -> int:
    normalized = str(number).replace(",", ".")
    if "." not in normalized:
        return 0
    return len(normalized.split(".", 1)[1])


def _rounded(value: Decimal, places: int) -> Decimal:
    quantum = Decimal(1).scaleb(-places)
    return value.quantize(quantum, rounding=ROUND_HALF_UP)


def mentions(text: str, number: float, places: int = 1) -> bool:
    """Ищет число отдельным токеном: и с точкой, и с запятой."""
    forms: list[str] = []
    if places <= 0 or float(number).is_integer():
        forms.append(str(int(round(float(number)))))
    if places > 0:
        raw = f"{float(number):.{places}f}"
        forms.append(raw)
        if raw.endswith("0"):
            forms.append(raw.rstrip("0").rstrip("."))
    unique: list[str] = []
    for form in forms:
        for variant in (form, form.replace(".", ",")):
            if variant and variant not in unique:
                unique.append(variant)
    return any(
        re.search(rf"(?<!\d){re.escape(form)}(?!\d)", text or "") for form in unique
    )


def links(text: str) -> list[str]:
    raw = re.findall(r"https?://[^\s<>\"')\]]+", text or "")
    return [item.rstrip(".,;") for item in raw]


def host(url: str) -> str:
    return urlsplit(url).netloc.casefold().removeprefix("www.")


def same_link(left: str, right: str) -> bool:
    if not left or not right or host(left) != host(right):
        return False
    left_path = urlsplit(left).path.rstrip("/")
    right_path = urlsplit(right).path.rstrip("/")
    return left_path == right_path or left_path.startswith(right_path) or right_path.startswith(left_path)


def documents_ready(*doc_ids: str) -> bool:
    catalog = {document.id: document for document in documents.read_catalog().documents}
    for doc_id in doc_ids:
        document = catalog.get(doc_id)
        if document is None or not document.enabled:
            return False
        if not (documents.FILES_DIR / document.filename).is_file():
            return False
    return True


def chronos_weights_ready(model_id: str = "brent-chronos-bolt") -> bool:
    path = forecast.PRETRAINED_DIR / f"{model_id}.json"
    if not path.is_file():
        return False
    artifact = json.loads(path.read_text(encoding="utf-8"))
    hf_id = str(artifact.get("hf_id") or "")
    if not hf_id:
        return False
    folder = forecast.WEIGHTS_DIR / ("models--" + hf_id.replace("/", "--"))
    return folder.is_dir() and any(folder.rglob("*.safetensors"))


def judge(report: Report, question: str, answer: str, criterion: str) -> tuple[bool | None, str]:
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {"question": question, "criterion": criterion, "answer": clip(answer, 8000)},
                ensure_ascii=False,
            ),
        },
    ]
    try:
        response = agent.create_completion(
            report.client,
            model=report.llm.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=messages,
        )
    except Exception as exc:
        text = str(exc).lower()
        if "response_format" not in text and "json" not in text:
            return None, str(exc).splitlines()[0][:300]
        try:
            response = agent.create_completion(
                report.client,
                model=report.llm.model,
                temperature=0,
                messages=messages,
            )
        except Exception as second:
            return None, str(second).splitlines()[0][:300]
    raw = response.choices[0].message.content or ""
    return parse_judge(raw)


def parse_judge(raw: str) -> tuple[bool | None, str]:
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None, "в ответе судьи нет JSON"
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None, "JSON судьи не разобран"
    if not isinstance(data, dict):
        return None, "судья вернул не объект"
    ok = data.get("ok")
    if ok is True or ok == "true":
        return True, ""
    if ok is False or ok == "false":
        why = str(data.get("why") or "критерий не выполнен").strip()
        return False, why[:400]
    return None, "в JSON судьи нет поля ok"


def pick_llm() -> agent.LLM:
    models = agent.load_llms()
    label = os.environ.get("SCENARIO_LLM", "").strip()
    if not label:
        label = os.environ.get("DEFAULT_LLM", "").strip()
    chosen = None
    if label:
        for model in models:
            if model.label == label or model.model == label:
                chosen = model
                break
        if chosen is None:
            raise SystemExit(f"В LLMS нет модели «{label}».")
    else:
        chosen = models[0]
    if not chosen.base_url:
        raise SystemExit("Укажите LLM_BASE_URL в .env.")
    if not chosen.api_key:
        raise SystemExit(f"У модели {chosen.label} пустой ключ {chosen.key_env}.")
    return chosen


def open_log(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("scenarios")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file = logging.FileHandler(path, encoding="utf-8")
    file.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file)
    return logger
