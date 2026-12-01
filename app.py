import html
import json
import os
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

import charts
import cutoff_gate
import documents
import forecast
import news
import tool_markup

load_dotenv()

ROOT = Path(__file__).resolve().parent
PROMPT_PATH = ROOT / "data" / "system_prompt.md"
BACKTEST_PROMPT_PATH = ROOT / "data" / "backtest_prompt.md"
SESSIONS_PATH = ROOT / "data" / "sessions.json"
UI_CSS_PATH = ROOT / "ui.css"


@dataclass
class LLM:
    label: str
    base_url: str
    key_env: str
    api_key: str
    model: str
    knowledge_cutoff: str = ""


def load_llms() -> list[LLM]:
    raw = os.environ.get("LLMS", "")
    models: list[LLM] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) not in (4, 5):
            raise ValueError(
                "Каждая строка LLMS: название | base_url | переменная с ключом | модель [| cut-off]"
            )
        label, base_url, key_env, model = parts[:4]
        knowledge_cutoff = parts[4] if len(parts) > 4 else ""
        models.append(
            LLM(
                label=label,
                base_url=base_url,
                key_env=key_env,
                api_key=os.environ.get(key_env, ""),
                model=model,
                knowledge_cutoff=knowledge_cutoff,
            )
        )
    if not models:
        raise ValueError("Список LLMS пуст. Добавьте хотя бы одну модель в .env.")
    return models


def llm_cutoff_date(llm: LLM) -> date | None:
    if not llm.knowledge_cutoff.strip():
        return None
    return cutoff_gate.parse_llm_cutoff(llm.knowledge_cutoff)


def read_backtest_prompt(cutoff: date) -> str:
    if not BACKTEST_PROMPT_PATH.is_file():
        return f"Проверочный режим: сегодня {cutoff.isoformat()}."
    return BACKTEST_PROMPT_PATH.read_text(encoding="utf-8").replace("{cutoff}", cutoff.isoformat())


def read_system_prompt() -> str:
    if not PROMPT_PATH.exists():
        return ""
    return PROMPT_PATH.read_text(encoding="utf-8")


def write_system_prompt(text: str) -> None:
    PROMPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if PROMPT_PATH.exists() and PROMPT_PATH.read_text(encoding="utf-8") == text:
        return
    PROMPT_PATH.write_text(text, encoding="utf-8")


def read_store() -> dict:
    if not SESSIONS_PATH.exists():
        return {"active_id": None, "sessions": []}
    data = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("sessions"), list):
        return {"active_id": None, "sessions": []}
    return data


def write_store(store: dict) -> None:
    SESSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SESSIONS_PATH.write_text(
        json.dumps(store, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def default_session_name(names: list[str]) -> str:
    now = datetime.now()
    name = now.strftime("%d.%m.%Y %H:%M")
    if name not in names:
        return name
    name = now.strftime("%d.%m.%Y %H:%M:%S")
    if name not in names:
        return name
    return f"{name} {uuid.uuid4().hex[:4]}"


def add_session(store: dict) -> dict:
    session = {
        "id": uuid.uuid4().hex,
        "name": default_session_name([item["name"] for item in store["sessions"]]),
        "messages": [],
        "cutoff": None,
    }
    store["sessions"].insert(0, session)
    store["active_id"] = session["id"]
    return session


def active_session(store: dict) -> dict:
    for session in store["sessions"]:
        if session["id"] == store["active_id"]:
            return session
    session = store["sessions"][0]
    store["active_id"] = session["id"]
    return session


def delete_session(store: dict, session_id: str) -> None:
    store["sessions"] = [item for item in store["sessions"] if item["id"] != session_id]
    if not store["sessions"]:
        add_session(store)
        return
    if store["active_id"] == session_id:
        store["active_id"] = store["sessions"][0]["id"]


def request_messages(
    system_prompt: str, history: list[dict], cutoff: date | None = None
) -> list[dict]:
    """Собирает запрос к API: системный промпт и реплики чата.

    Из истории берётся только роль и текст. Поле `trace` нужно человеку,
    чтобы разобрать ход работы. Модели его не шлём: иначе каждый следующий
    вопрос повторял бы все JSON поиска, хотя факты уже есть в тексте ответа.
    Служебные теги вызова из старого ответа тоже не шлём: по ним модель
    учится повторять разметку вместо отчёта.
    """
    messages: list[dict] = []
    text = system_prompt.strip()
    if cutoff is not None:
        text = f"{text}\n\n{read_backtest_prompt(cutoff)}".strip() if text else read_backtest_prompt(cutoff)
    if text:
        messages.append({"role": "system", "content": text})
    for message in history:
        content = message.get("content") or ""
        if message.get("role") == "assistant" and ("DSML" in content or "｜" in content):
            content = tool_markup.strip_markup(content).strip()
        messages.append({"role": message["role"], "content": content})
    return messages


# Сколько раз подряд модель может вызвать поиск, прежде чем её попросят ответить.
MAX_TOOL_ROUNDS = 3
# Когда лимит раундов выбран, функции из запроса убираются. Без этой просьбы
# модель пишет вызов своими тегами прямо в текст, и пользователь видит разметку.
REPORT_REQUEST = (
    "Функции больше недоступны. "
    "Напиши ответ на вопрос пользователя только по уже полученным материалам и расчётам. "
    "Сначала прямой ответ. У каждой нетривиальной цифры — единица, период и источник: "
    "имя и дата новости, страница отчёта или имя модели и горизонт прогноза. "
    "Узкий вопрос не разворачивай в обзор рынка. "
    "Не вызывай функции и не пиши служебную разметку."
)
REPORT_RETRY = (
    "Это был служебный вызов функции, а не ответ. Функции выключены. "
    "Сразу напиши ответ на вопрос пользователя по уже найденному, без разметки вызова."
)
# Отдельный вызов после черновика. Узкий вопрос: закрыт ли запрос.
# Сомнение — «да», иначе короткий верный текст будет переписан в обзор.
REVIEW_PROMPT = """Ты проверяешь, отвечает ли готовый текст на запрос пользователя.

Критерий один: закрыт ли запрос.
- Есть прямой ответ на то, что спросили.
- Если пользователь задал формат (коротко, таблица, один показатель, список), формат соблюдён.
- Текст не уходит в другую тему вместо ответа.

Узкий вопрос, закрытый коротко, — это ответ. Не требуй обзора рынка и разделов, которых не просили.
Не оценивай стиль. Не предлагай новые поиски и расчёты: доработка идёт только по уже написанному.
Сомневаешься — ставь fits true. fits false только когда текст явно мимо: ответил не на тот вопрос, не дал то, что прямо попросили, или проигнорировал заданный формат.

Ответ строго JSON без пояснений вокруг:
{"fits": true}
или
{"fits": false, "comments": "что не так и как переписать, до 60 слов"}"""
# За один раунд модель часто просит несколько поисков сразу, а каждый поиск
# новостей — это больше десятка платных запросов к Search API. Поэтому лимит
# на весь ответ. Поиск по PDF и прогноз цены локальные и в этот счётчик не входят.
MAX_SEARCHES = 6
MAX_AGENT_FETCHES = 2
SEARCH_LIMIT_NOTE = json.dumps(
    {"error": "Лимит поисков на один ответ исчерпан. Отвечай по уже найденному."},
    ensure_ascii=False,
)


# Режимы поиска в чате: ключ — значение `scope` для `news.search`, `off` — без поиска.
SEARCH_MODES = {
    "off": "Без поиска",
    "sources": "Сохранённые источники",
    "internet": "Весь интернет",
}
SEARCH_LABELS = {"sources": "в источниках", "internet": "в интернете"}


@dataclass(frozen=True)
class ReasoningChunk:
    """Кусок рассуждения, пока модель ещё думает.

    В сессию пишется не он, а весь текст шага `reasoning` целиком: интерфейс
    склеивает куски, чтобы блок «Ход работы» обновлялся по мере генерации.
    """

    text: str


@dataclass
class TurnResult:
    answer: str
    trace: list[dict]
    error: str = ""
    needs: list[dict] | None = None


# Шаг в `trace` — обычный dict, он же пишется в sessions.json.
# reasoning: text
# call: title, name, arguments, query, days, text (режим поиска или подпись графика)
# result: title, content (JSON, который получила модель), rejected, chart
# note: title, text
# review: fits, title, text, comments, draft — проверка, закрывает ли черновик запрос
# Причины отбраковки в `rejected` модель не видит: в её JSON только список доменов.
# `chart` — уже проверенные ряды. Картинку из них собирает экран, не модель.


def call_step(call: dict, mode: str, query: str, days: int) -> dict:
    return {
        "kind": "call",
        "title": f"Вызов {call['name'] or 'search_news'}",
        "name": call["name"] or "search_news",
        "arguments": call.get("arguments") or "",
        "query": query,
        "days": days,
        "text": SEARCH_MODES.get(mode, mode),
    }


def result_step(result: dict, content: str) -> dict:
    parts = [f"найдено {len(result['items'])}"]
    if result["errors"]:
        parts.append(f"ошибок {len(result['errors'])}")
    if result["rejected"]:
        parts.append(f"отброшено {len(result['rejected'])}")
    step = {
        "kind": "result",
        "title": "Результат поиска: " + ", ".join(parts),
        "content": content,
    }
    if result["rejected"]:
        step["rejected"] = result["rejected"]
    return step


def reply(
    llm: LLM,
    messages: list[dict],
    sources: list[news.Source],
    mode: str,
    cutoff: date | None = None,
):
    """Отдаёт события одного ответа: текст, куски рассуждения и шаги хода работы.

    Три вида событий нельзя склеивать в одну строку, иначе ход работы снова
    окажется внутри ответа и его не свернуть:
    - `str` — кусок итогового текста;
    - `ReasoningChunk` — кусок рассуждения;
    - `dict` — готовый шаг (`call`, `result`, `note`, `review`) или сигнал
      `reset_answer`: черновик в чате заменяется доработкой.

    Если модель просит `search_news`, ищем с охватом `mode`. Если просит
    `search_documents`, ищем фрагменты загруженных PDF: сколько штук вернуть,
    она задаёт параметром `k`.     `forecast_price` считает сценарий цены, `read_series` читает сохранённый
    CSV, `draw_chart` рисует переданные ряды или этот CSV по `dataset_id`.
    Результат кладётся в историю запроса как сообщение `tool`, и модель
    отвечает снова. В режиме `off` нет только поиска новостей. Отчёты,
    ряды, прогноз и график доступны в любом режиме.

    Когда текст готов, `guard_answer` отдельно спрашивает, закрывает ли он
    запрос. Если нет — один раз переписывает его без функций.
    """
    client = OpenAI(api_key=llm.api_key, base_url=llm.base_url)
    enabled = [source for source in sources if source.enabled]
    tools = agent_tools(enabled, mode, cutoff)
    searches = 0
    fetches = 0
    needs: list[dict] = []
    charts_drawn = 0
    retried = False
    # Текст раундов в том виде, в каком его видит чат. Нужен проверке.
    parts: list[str] = []
    for round_number in range(MAX_TOOL_ROUNDS + 1):
        if round_number == MAX_TOOL_ROUNDS and tools:
            yield {
                "kind": "note",
                "title": "Лимит раундов с функциями",
                "text": (
                    f"Лимит раундов с функциями — {MAX_TOOL_ROUNDS}. "
                    "Функции отключены, модель отвечает по уже полученному."
                ),
            }
            messages.append({"role": "user", "content": REPORT_REQUEST})
        round_tools = tools if round_number < MAX_TOOL_ROUNDS else None
        calls, reasoning, prose = yield from stream_round(client, llm, messages, round_tools)
        if prose.strip():
            parts.append(prose)
        if calls and round_tools:
            messages.append(tool_call_message(calls, reasoning))
            for call in calls:
                # Ответ нужен на каждый вызов, иначе API отклонит следующий запрос.
                tool_name = call.get("name") or "search_news"
                content = yield from run_tool(
                    call,
                    enabled,
                    mode,
                    searches,
                    charts_drawn,
                    cutoff=cutoff,
                    fetches=fetches,
                    needs=needs,
                )
                # Прогноз, поиск по PDF и график не ходят в платный Search API.
                if tool_name == "search_news":
                    searches += 1
                if tool_name == "fetch_dataset" and cutoff is not None:
                    fetches += 1
                if tool_name == "draw_chart" and _chart_was_shown(content):
                    charts_drawn += 1
                gate = cutoff_gate.admit(
                    tool_name,
                    content,
                    cutoff,
                    published_by_doc=documents.published_map(),
                )
                if gate.trace:
                    yield gate.trace
                content = gate.content
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
            continue
        # Вызов пришёл текстом, когда функции уже выключены. Поиск не повторяем:
        # данных хватает, не хватает самого ответа.
        if calls and not prose.strip() and not retried:
            retried = True
            yield {
                "kind": "note",
                "title": "В текст попал вызов функции",
                "text": "Модель написала служебный вызов вместо ответа. Прошу ответить по уже найденному.",
            }
            messages.append({"role": "user", "content": REPORT_RETRY})
            _, _, prose = yield from stream_round(client, llm, messages, None)
            if not prose.strip():
                yield tool_markup.LEAKED_NOTE
                return
            parts.append(prose)
        yield from guard_answer(client, llm, messages, parts)
        if needs:
            yield {"kind": "needs", "items": needs}
        return


def agent_tools(
    enabled: list[news.Source], mode: str, cutoff: date | None = None
) -> list[dict]:
    """Новости, отчёты, ряды, прогноз и график. Пустой список значит «инструментов нет»."""
    tools: list[dict] = []
    news_tool = search_tools(enabled, mode)
    if news_tool:
        tools.extend(news_tool)
    if documents.tool_enabled():
        tools.append(documents.search_tool())
    # Список рядов один на оба описания: id могли появиться, пока вкладка открыта.
    listing = forecast.dataset_listing()
    tools.append(forecast.series_tool(listing))
    # Прогноз в списке всегда. Если ничего не загружено, функция сама
    # возвращает эту ошибку — иначе модель выдумает ценовой путь.
    tools.append(forecast.forecast_tool())
    # График тоже всегда. Свои точки рисуются как есть. dataset_id читает
    # уже сохранённый CSV и ничего не скачивает.
    tools.append(charts.chart_tool(listing))
    if cutoff is not None:
        tools.append(_fetch_dataset_tool())
        tools.append(_request_resource_tool())
    return tools


def _fetch_dataset_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "fetch_dataset",
            "description": (
                "Скачать ряд для проверочного режима. source: eia (код RBRTEm и т.п.), "
                "fred (id ряда), yahoo (тикер CL=F), csv_url (полная ссылка на CSV). "
                "Не больше двух раз за ответ."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "enum": ["eia", "fred", "yahoo", "csv_url"]},
                    "id": {"type": "string", "description": "Код EIA, id FRED, тикер или URL CSV"},
                    "title": {"type": "string"},
                    "unit": {"type": "string"},
                },
                "required": ["source", "id"],
            },
        },
    }


def _request_resource_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "request_resource",
            "description": (
                "Сообщить, чего не хватает для честного ответа в проверочном режиме."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["llm", "data", "model", "document", "source"],
                    },
                    "what": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["kind", "what", "why"],
            },
        },
    }


def fetch_dataset_call(call: dict, cutoff: date, fetches: int):
    yield {
        "kind": "call",
        "title": "Вызов fetch_dataset",
        "name": "fetch_dataset",
        "arguments": call.get("arguments") or "",
        "text": "Скачивание ряда",
    }
    if fetches >= MAX_AGENT_FETCHES:
        content = json.dumps(
            {"error": f"Лимит скачиваний на ответ — {MAX_AGENT_FETCHES}."},
            ensure_ascii=False,
        )
        yield {"kind": "result", "title": "Ряд не скачан: лимит", "content": content}
        return content
    try:
        arguments = json.loads(call.get("arguments") or "{}")
    except json.JSONDecodeError:
        arguments = {}
    result = forecast.agent_fetch_dataset(
        str(arguments.get("source") or ""),
        str(arguments.get("id") or ""),
        str(arguments.get("title") or ""),
        str(arguments.get("unit") or ""),
        cutoff,
    )
    content = json.dumps(result, ensure_ascii=False)
    title = "Ряд скачан" if not result.get("error") else "Ряд не скачан"
    yield {"kind": "result", "title": title, "content": content}
    return content


def request_resource_call(call: dict, needs: list[dict]):
    try:
        arguments = json.loads(call.get("arguments") or "{}")
    except json.JSONDecodeError:
        arguments = {}
    item = {
        "kind": str(arguments.get("kind") or "").strip(),
        "what": str(arguments.get("what") or "").strip(),
        "why": str(arguments.get("why") or "").strip(),
    }
    yield {
        "kind": "call",
        "title": "Вызов request_resource",
        "name": "request_resource",
        "arguments": call.get("arguments") or "",
        "text": item.get("what") or "Запрос ресурса",
    }
    needs.append(item)
    content = json.dumps({"recorded": True, **item}, ensure_ascii=False)
    yield {"kind": "result", "title": "Запрос записан", "content": content}
    return content


def _chart_was_shown(content: str) -> bool:
    """Лимит считается по нарисованным графикам. Ошибочный вызов можно повторить."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return False
    return isinstance(data, dict) and bool(data.get("shown"))


def run_tool(
    call: dict,
    enabled: list[news.Source],
    mode: str,
    searches: int,
    charts_drawn: int = 0,
    *,
    cutoff: date | None = None,
    fetches: int = 0,
    needs: list[dict] | None = None,
):
    """Выполняет один вызов и отдаёт шаги хода работы. Возвращает JSON для модели."""
    name = call["name"]
    if name == "search_documents":
        return (yield from document_tool(call, cutoff=cutoff))
    if name == "forecast_price":
        return (yield from forecast_call(call, cutoff=cutoff))
    if name == "read_series":
        return (yield from series_call(call, cutoff=cutoff))
    if name == "draw_chart":
        return (yield from chart_call(call, charts_drawn, cutoff=cutoff))
    if name == "fetch_dataset" and cutoff is not None:
        return (yield from fetch_dataset_call(call, cutoff, fetches))
    if name == "request_resource" and cutoff is not None:
        return (yield from request_resource_call(call, needs or []))
    if name and name != "search_news":
        yield {
            "kind": "note",
            "title": "Неизвестная функция",
            "text": (
                f"Модель вызвала `{name}`. "
                "Такой функции нет, поэтому выполнен поиск новостей."
            ),
        }
    query, days = search_arguments(call)
    yield call_step(call, mode, query, days)
    if searches < MAX_SEARCHES and mode != "off":
        result = news.search(
            enabled,
            query,
            days,
            mode,
            until=cutoff,
            backtest=cutoff is not None,
        )
        content = news.search_result_json(result)
        yield result_step(result, content)
        return content
    content = SEARCH_LIMIT_NOTE
    yield {
        "kind": "result",
        "title": "Ответ функции: лимит поисков",
        "content": content,
    }
    return content


def document_tool(call: dict, cutoff: date | None = None):
    query, k = document_arguments(call)
    yield {
        "kind": "call",
        "title": "Вызов search_documents",
        "name": "search_documents",
        "arguments": call.get("arguments") or "",
        "query": query,
        "k": k,
        "text": "Дополнительные источники",
    }
    try:
        if documents.index_is_stale():
            yield {
                "kind": "note",
                "title": "База отчётов",
                "text": "Размер чанка или состав файлов изменился. База пересчитывается локально.",
            }
        result = documents.search(query, k, until=cutoff)
        content = documents.search_result_json(result)
    except Exception as exc:
        content = json.dumps({"error": str(exc)}, ensure_ascii=False)
        result = {"fragments": []}
    count = len(result.get("fragments") or [])
    yield {
        "kind": "result",
        "title": f"Фрагменты отчётов: {count}",
        "content": content,
    }
    return content


def search_tools(enabled: list[news.Source], mode: str) -> list[dict] | None:
    if mode == "internet":
        return [news.search_tool(enabled, "internet")]
    if mode == "sources" and enabled:
        return [news.search_tool(enabled, "sources")]
    return None


def create_completion(client: OpenAI, **kwargs):
    """Запрос без цепочки рассуждений.

    У DeepSeek режим thinking включён по умолчанию, усилие высокое. Пока в
    запросе есть инструменты, рассуждение каждого шага дописывается в следующий
    вызов и перебивает системный промпт. Поэтому выключаем его. Если модель
    параметр не принимает, повторяем тот же запрос без него.
    """
    try:
        return client.chat.completions.create(
            **kwargs,
            extra_body={"thinking": {"type": "disabled"}},
        )
    except Exception as exc:
        if "thinking" not in str(exc).lower():
            raise
        return client.chat.completions.create(**kwargs)


def stream_round(client: OpenAI, llm: LLM, messages: list[dict], tools: list[dict] | None):
    """Один запрос к модели.

    Текст ответа и куски рассуждения отдаются сразу. Вызов функции приходит
    частями (имя, потом аргументы по нескольку символов), поэтому склеиваем
    их по `index`. Если модель написала вызов тегами DSML прямо в текст,
    теги в чат не попадают: из них собирается такой же вызов.

    Возвращает вызовы, полное рассуждение и текст ответа.
    Рассуждение нужно вернуть API вместе с вызовом, если модель всё же
    прислала его: иначе следующий запрос с инструментами она отклонит.
    """
    options = {"tools": tools} if tools else {}
    stream = create_completion(
        client,
        model=llm.model,
        messages=messages,
        stream=True,
        **options,
    )
    calls: dict[int, dict] = {}
    reasoning = ""
    prose = ""
    leaked = tool_markup.Stream()
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        piece = getattr(delta, "reasoning_content", None) or ""
        if piece:
            reasoning += piece
            yield ReasoningChunk(piece)
        if delta.content:
            visible = leaked.feed(delta.content)
            # Пустые строки перед тегом не считаются текстом отчёта.
            if visible and (visible.strip() or prose.strip()):
                prose += visible
                yield visible
        for part in delta.tool_calls or []:
            call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
            call["id"] = part.id or call["id"]
            if part.function:
                call["name"] += part.function.name or ""
                call["arguments"] += part.function.arguments or ""
    tail = leaked.finish()
    if tail:
        prose += tail
        yield tail
    # Поле `tool_calls` важнее текста: это тот же вызов, уже разобранный API.
    # Теги используем только когда API прислал их как обычный текст.
    parsed = list(calls.values()) or leaked.calls
    return parsed, reasoning, prose


def tool_call_message(calls: list[dict], reasoning: str) -> dict:
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            for call in calls
        ],
    }
    # Модели DeepSeek в режиме рассуждений требуют вернуть рассуждение вместе с вызовом функции.
    if reasoning:
        message["reasoning_content"] = reasoning
    return message


def clip(text: str, limit: int) -> str:
    """Оставляет начало и конец: проверка должна видеть и вопрос, и вывод."""
    text = text.strip()
    if len(text) <= limit:
        return text
    head = limit // 2
    return text[:head] + "\n…\n" + text[-(limit - head) :]


def dialogue_excerpt(messages: list[dict]) -> str:
    """Реплики пользователя и агента без результатов функций.

    Служебные просьбы («напиши ответ», «перепиши») — не запрос пользователя,
    их в проверку не кладём.
    """
    lines = []
    for message in messages:
        role = message.get("role")
        if role not in ("user", "assistant"):
            continue
        content = (message.get("content") or "").strip()
        if not content or content in (REPORT_REQUEST, REPORT_RETRY):
            continue
        if content.startswith("Проверка:"):
            continue
        who = "Пользователь" if role == "user" else "Агент"
        lines.append(f"{who}: {content}")
    return "\n\n".join(lines)


def parse_review(raw: str) -> tuple[bool | None, str]:
    """Достаёт fits и замечания. Кривой JSON — проверка не читается, черновик остаётся."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None, ""
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None, ""
    if not isinstance(data, dict):
        return None, ""
    fits = data.get("fits")
    if fits is True or fits == "true":
        return True, ""
    if fits is False or fits == "false":
        comments = str(data.get("comments") or "").strip()
        if len(comments) > 1000:
            comments = comments[:1000].rstrip()
        return False, comments or "Текст не отвечает на запрос пользователя."
    return None, ""


def review_trace(fits: bool | None, comments: str, error: str = "") -> dict:
    if fits is True:
        text = "Текст отвечает на запрос пользователя."
    elif fits is False:
        text = comments
    else:
        text = "Проверку не удалось выполнить. Показан исходный текст."
        if error:
            text += " " + error
    step = {"kind": "review", "title": "Проверка ответа", "text": text}
    if fits is not None:
        step["fits"] = fits
    if comments:
        step["comments"] = comments
    return step


def review_answer(
    client: OpenAI, llm: LLM, messages: list[dict], answer: str
) -> tuple[bool | None, str, str]:
    """Спрашивает модель, закрывает ли текст запрос.

    Возвращает fits, замечания и текст ошибки. fits is None — проверку не
    прочитали, ответ не переписываем.
    """
    excerpt = dialogue_excerpt(messages)
    if not excerpt:
        return None, "", "в диалоге нет реплики пользователя"
    payload = json.dumps(
        {"dialogue": clip(excerpt, 8000), "answer": clip(answer, 12000)},
        ensure_ascii=False,
    )
    try:
        response = create_completion(
            client,
            model=llm.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": REVIEW_PROMPT},
                {"role": "user", "content": payload},
            ],
        )
        raw = response.choices[0].message.content or ""
    except Exception as exc:
        return None, "", str(exc)[:200]
    fits, comments = parse_review(raw)
    if fits is None and raw.strip():
        return None, "", "ответ проверки не разобран"
    return fits, comments, ""


def revise_request(comments: str) -> str:
    return (
        "Проверка: текст не отвечает на запрос пользователя.\n"
        f"Замечания: {comments}\n\n"
        "Перепиши ответ так, чтобы замечания были закрыты. "
        "Функции недоступны: не вызывай их и не пиши служебную разметку. "
        "Опирайся только на уже полученные материалы и на диалог. "
        "Не добавляй цифр, которых в них нет. "
        "Если запрошенного факта нет, так и напиши."
    )


def guard_answer(client: OpenAI, llm: LLM, messages: list[dict], parts: list[str]):
    """Один проход проверки. Второй круг не запускаем: он снова раздувает вызовы.

    Доработка идёт без инструментов. Пустой повторный текст не подменяет черновик.
    """
    draft = "".join(parts).strip()
    if not draft:
        return
    fits, comments, error = review_answer(client, llm, messages, draft)
    step = review_trace(fits, comments, error)
    if fits is False:
        step["draft"] = draft
    yield step
    if fits is not False:
        return
    yield {"kind": "reset_answer"}
    messages.append({"role": "assistant", "content": draft})
    messages.append({"role": "user", "content": revise_request(comments)})
    _, _, revised = yield from stream_round(client, llm, messages, None)
    if revised.strip():
        return
    yield {
        "kind": "note",
        "title": "Доработка пустая",
        "text": "Повторный текст не получился. Показан черновик.",
    }
    yield draft


def search_arguments(call: dict) -> tuple[str, int]:
    """Достаёт `query` и `days` из вызова; модель иногда присылает кривой JSON или строку вместо числа."""
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        arguments = {}
    query = str(arguments.get("query", "")).strip()
    try:
        days = int(arguments.get("days") or news.DEFAULT_DAYS)
    except (TypeError, ValueError):
        days = news.DEFAULT_DAYS
    return query, max(1, days)


def forecast_arguments(call: dict) -> tuple[str, int, float | str | None]:
    """Достаёт модель, горизонт и шок добычи. Кривой JSON не роняет ответ."""
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    model_id = str(arguments.get("model_id") or "").strip()
    try:
        horizon = int(arguments.get("horizon_months") or 3)
    except (TypeError, ValueError):
        horizon = 3
    raw = arguments.get("supply_change_mbd", None)
    if raw is None or raw == "":
        return model_id, horizon, None
    try:
        return model_id, horizon, float(raw)
    except (TypeError, ValueError):
        # Нечисловой шок нельзя молча заменить нулём: модель баланса тогда
        # посчитает «без изменений», хотя агент что-то передал.
        return model_id, horizon, raw


def forecast_call(call: dict, cutoff: date | None = None):
    model_id, horizon, shock = forecast_arguments(call)
    yield {
        "kind": "call",
        "title": "Вызов forecast_price",
        "name": "forecast_price",
        "arguments": call.get("arguments") or "",
        "model_id": model_id,
        "horizon_months": horizon,
        "supply_change_mbd": shock,
        "text": "Прогноз цены",
    }
    try:
        result = forecast.forecast_price(model_id, horizon, shock, until=cutoff)
    except Exception as exc:
        result = {"error": str(exc)}
    content = forecast.result_json(result)
    if result.get("error"):
        title = "Прогноз не посчитан"
    else:
        end = result["points"][-1]
        title = f"Прогноз {end['date']}: {end['forecast']} ({end['lower']}–{end['upper']})"
    yield {"kind": "result", "title": title, "content": content}
    return content


def chart_arguments(call: dict) -> dict:
    """Достаёт объект аргументов. Кривой JSON не роняет ответ: график просто не строится."""
    try:
        arguments = json.loads(call.get("arguments") or "{}")
    except json.JSONDecodeError:
        return {"_broken": True}
    if not isinstance(arguments, dict):
        return {"_broken": True}
    return arguments


def chart_call(call: dict, drawn: int, cutoff: date | None = None):
    arguments = chart_arguments(call)
    arguments, windows = forecast.attach_chart_series(arguments, until=cutoff)
    step = {
        "kind": "call",
        "title": "Вызов draw_chart",
        "name": "draw_chart",
        "arguments": call.get("arguments") or "",
    }
    if arguments.get("error"):
        step["text"] = "Ряд не прочитан"
        yield step
        content = json.dumps({"error": arguments["error"]}, ensure_ascii=False)
        yield {"kind": "result", "title": "График не построен", "content": content}
        return content
    if drawn >= charts.MAX_CHARTS:
        step["text"] = "Лимит графиков на ответ"
        yield step
        content = json.dumps(
            {
                "error": (
                    f"Лимит графиков на один ответ — {charts.MAX_CHARTS}. "
                    "Остальное опиши словами."
                )
            },
            ensure_ascii=False,
        )
        yield {"kind": "result", "title": "График не построен: лимит", "content": content}
        return content
    prepared = charts.prepare(arguments)
    chart = prepared.get("chart")
    if chart:
        step["text"] = charts.caption(chart)
    yield step
    if prepared.get("error"):
        content = json.dumps({"error": prepared["error"]}, ensure_ascii=False)
        yield {"kind": "result", "title": "График не построен", "content": content}
        return content
    message = dict(prepared["message"])
    if windows:
        message["datasets"] = [
            {
                "id": item["id"],
                "title": item["title"],
                "unit": item["unit"],
                "source": item["source"],
                "as_of": item.get("as_of") or "",
                "start": item["start"],
                "end": item["end"],
                "points": item["points"],
            }
            for item in windows
        ]
        message["note"] = (
            message["note"]
            + " Точки взяты из сохранённого CSV и заново не скачивались. "
            "Конец ряда — последняя точка файла, не сегодняшний день. "
            "Не добавляй месяцы из новостей. Источник для текста — поле source."
        )
    content = json.dumps(message, ensure_ascii=False)
    yield {
        "kind": "result",
        "title": f"График «{chart['title']}»",
        "content": content,
        "chart": chart,
    }
    return content


def series_arguments(call: dict) -> tuple[object, object]:
    """Достаёт id рядов и длину окна. Кривой JSON не роняет ответ."""
    try:
        arguments = json.loads(call.get("arguments") or "{}")
    except json.JSONDecodeError:
        return None, "broken"
    if not isinstance(arguments, dict):
        return None, "broken"
    dataset_ids = arguments.get("dataset_ids")
    if dataset_ids is None and arguments.get("dataset_id"):
        dataset_ids = [arguments.get("dataset_id")]
    return dataset_ids, arguments.get("last_months", forecast.SERIES_WINDOW_DEFAULT)


def series_call(call: dict, cutoff: date | None = None):
    dataset_ids, months = series_arguments(call)
    yield {
        "kind": "call",
        "title": "Вызов read_series",
        "name": "read_series",
        "arguments": call.get("arguments") or "",
        "dataset_ids": dataset_ids if isinstance(dataset_ids, list) else [],
        "last_months": months if isinstance(months, int) and not isinstance(months, bool) else None,
        "text": "Сохранённый ряд",
    }
    if months == "broken":
        result = {"error": "Аргументы не JSON. Нужны dataset_ids и, если окно не год, last_months."}
    else:
        try:
            result = forecast.read_series(dataset_ids, months, until=cutoff)
        except Exception as exc:
            result = {"error": str(exc)}
    content = forecast.result_json(result)
    if result.get("error"):
        title = "Ряд не прочитан"
    else:
        names = ", ".join(item.get("title") or item.get("id") or "" for item in result.get("series") or [])
        title = f"Ряд: {names}" if names else "Ряд прочитан"
    yield {"kind": "result", "title": title, "content": content}
    return content


def document_arguments(call: dict) -> tuple[str, int]:
    """Достаёт `query` и `k`. Кривой JSON и строка вместо числа не роняют ответ."""
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        arguments = {}
    query = str(arguments.get("query", "")).strip()
    try:
        k = int(arguments.get("k") or documents.DEFAULT_K)
    except (TypeError, ValueError):
        k = documents.DEFAULT_K
    return query, min(documents.MAX_K, max(1, k))


# Как часто перерисовывать растущее рассуждение. На каждый токен блок мигал бы.
REASONING_PAINT_EVERY = 400


def trace_label(steps: list[dict]) -> str:
    calls = sum(step.get("kind") == "call" for step in steps)
    if calls:
        return f"Ход работы · вызовов: {calls}"
    if any(step.get("kind") == "reasoning" for step in steps):
        return "Ход работы · рассуждение"
    return "Ход работы"


def pretty_json(text: str) -> str:
    try:
        return json.dumps(json.loads(text), ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, TypeError):
        return text


def inline_code(text: str) -> str:
    return "`" + text.replace("`", "'") + "`"


def arguments_broken(text: str) -> bool:
    try:
        json.loads(text or "{}")
    except json.JSONDecodeError:
        return True
    return False


def show_trace(steps: list[dict], *, key: str | None = None) -> None:
    for index, step in enumerate(steps):
        if index:
            st.divider()
        step_key = f"{key}_{index}" if key else None
        show_step(step, key=step_key)


def show_step(step: dict, *, key: str | None = None) -> None:
    kind = step.get("kind")
    if kind == "reasoning":
        st.markdown("**Рассуждение модели**")
        st.markdown(step.get("text") or "")
        return
    if kind == "note":
        st.markdown(f"**{step.get('title') or 'Заметка'}**")
        if step.get("text"):
            st.markdown(step["text"])
        return
    if kind == "review":
        st.markdown("**Проверка: отвечает ли текст на запрос**")
        if step.get("fits") is False:
            st.markdown("Текст не отвечает на запрос. Отправлен на доработку.")
            if step.get("comments"):
                st.markdown(step["comments"])
            draft = step.get("draft") or ""
            if draft:
                with st.expander("Черновик", key=f"{key}_draft" if key else None):
                    st.markdown(draft)
            return
        st.markdown(step.get("text") or "")
        return
    if kind == "gate":
        st.markdown(f"**{step.get('title') or 'Сторож отсечки'}**")
        if step.get("text"):
            st.markdown(step["text"])
        return
    if kind == "call":
        show_call(step)
        return
    if kind == "result":
        show_result(step, key=key)
        return
    st.markdown(step.get("title") or step.get("text") or "")


def show_call(step: dict) -> None:
    st.markdown(f"**{step.get('title') or 'Вызов функции'}**")
    if step.get("text"):
        st.caption(str(step["text"]))
    name = step.get("name")
    if name == "forecast_price":
        model_id = step.get("model_id") or "модель не указана"
        line = f"Модель: {inline_code(str(model_id))}"
        if step.get("horizon_months"):
            line += f" · горизонт {step['horizon_months']} мес."
        shock = step.get("supply_change_mbd")
        if isinstance(shock, (int, float)):
            line += f" · добыча {shock:g} млн барр./сут"
        st.markdown(line)
    elif name == "read_series":
        ids = step.get("dataset_ids") or []
        shown = ", ".join(str(item) for item in ids) or "ряд не указан"
        line = f"Ряды: {inline_code(shown)}"
        if step.get("last_months"):
            line += f" · {step['last_months']} мес."
        st.markdown(line)
    elif name == "search_documents":
        asked = step.get("query") or "пустой запрос"
        st.markdown(f"Запрос: {inline_code(asked)} · фрагментов: {step.get('k') or documents.DEFAULT_K}")
    elif "query" in step or step.get("days"):
        asked = step.get("query") or "общие новости отрасли"
        line = f"Запрос: {inline_code(asked)}"
        if step.get("days"):
            line += f" · за {step['days']} дн."
        st.markdown(line)
    raw = step.get("arguments") or ""
    if not raw:
        return
    if arguments_broken(raw):
        if name == "search_documents":
            st.caption("Это не JSON. Поиск пошёл с пустым запросом.")
        elif name == "forecast_price":
            st.caption("Это не JSON. Функция получит пустую модель и вернёт ошибку.")
        elif name == "draw_chart":
            st.caption("Это не JSON. График не построен.")
        elif name == "read_series":
            st.caption("Это не JSON. Ряд не прочитан.")
        else:
            st.caption("Это не JSON. Поиск пошёл с пустым запросом и сроком по умолчанию.")
    else:
        st.caption("Аргументы, как их прислала модель")
    st.code(pretty_json(raw), language="json")


def show_result(step: dict, *, key: str | None = None) -> None:
    st.markdown(f"**{step.get('title') or 'Результат поиска'}**")
    raw = step.get("content") or ""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        st.code(raw)
        return
    if isinstance(data.get("points"), list):
        show_forecast_result(data)
    elif isinstance(data.get("series"), list):
        show_series_result(data)
    elif data.get("shown"):
        st.markdown(data.get("note") or "График показан в сообщении.")
    elif data.get("error") and "items" not in data and "fragments" not in data:
        st.markdown(str(data["error"]))
    elif "fragments" in data:
        fragments = data.get("fragments") or []
        if not fragments:
            st.markdown(data.get("note") or "Ничего не найдено.")
        for fragment in fragments:
            if isinstance(fragment, dict):
                show_fragment(fragment)
    else:
        items = data.get("items") or []
        if not items:
            st.markdown(data.get("note") or "Ничего не найдено.")
        for item in items:
            if isinstance(item, dict):
                show_found_item(item)
        for error in data.get("errors") or []:
            if isinstance(error, dict):
                source = error.get("source") or "источник"
                st.markdown(f"- Ошибка **{source}**: {error.get('error') or ''}")
        rejected = step.get("rejected") or [
            {"domain": domain, "reason": ""} for domain in data.get("rejected") or []
        ]
        show_rejected(rejected)
    with st.expander("JSON, который получила модель", key=f"{key}_json" if key else None):
        st.code(pretty_json(raw), language="json")


def message_charts(steps: list[dict]) -> list[dict]:
    """Графики из хода работы. В текст ответа они не вклеены и модели не отправляются."""
    found = []
    for step in steps:
        chart = step.get("chart")
        if isinstance(chart, dict):
            found.append(chart)
    return found


def show_chart(chart: dict, *, key: str) -> None:
    """Рисует сохранённый ряд заново: в сессии лежит не картинка, а числа.

    Так старый ответ подхватит правку оформления без перезаписи sessions.json.
    """
    try:
        spec = charts.option(chart)
    except (KeyError, TypeError, ValueError) as exc:
        st.error(f"График не открылся: {exc}")
        return
    with st.container(border=True):
        st.echarts_chart(
            spec,
            width="stretch",
            height=charts.chart_height(chart),
            theme="streamlit",
            renderer="svg",
            alt=charts.alt_text(chart),
            key=key,
        )
        source = str(chart.get("source") or "").strip()
        if source:
            st.caption(source)


def show_series_result(data: dict) -> None:
    """Окно CSV в ходе работы. Короткий ряд виден таблицей, длинный остаётся в JSON."""
    if data.get("note"):
        st.markdown(str(data["note"]))
    for item in data.get("series") or []:
        if not isinstance(item, dict):
            continue
        title = item.get("title") or item.get("id") or "ряд"
        unit = item.get("unit") or ""
        st.markdown(f"**{title}** · {unit} · {item.get('start') or ''}—{item.get('end') or ''}")
        points = item.get("points") or []
        if points and len(points) <= 24:
            st.dataframe(
                pd.DataFrame(points).rename(columns={"x": "Месяц", "y": "Значение"}),
                hide_index=True,
                width="stretch",
            )
        elif points:
            st.caption(f"{len(points)} точек. Таблица — в JSON ниже.")
        if item.get("source"):
            st.caption(str(item["source"]))


def show_forecast_result(data: dict) -> None:
    if data.get("interpretation"):
        st.markdown(data["interpretation"])
    rows = data.get("points") or []
    if rows:
        band = str(data.get("interval") or "95%")
        table = pd.DataFrame(rows).rename(
            columns={
                "date": "Месяц",
                "forecast": "Прогноз",
                "lower": f"Нижняя {band}",
                "upper": f"Верхняя {band}",
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
    if data.get("limits"):
        st.caption(data["limits"])
    if data.get("source"):
        st.caption(str(data["source"]))


def show_fragment(fragment: dict) -> None:
    title = fragment.get("title") or fragment.get("filename") or "документ"
    page = fragment.get("page") or "—"
    score = fragment.get("score")
    score_text = f" · {score}" if score is not None else ""
    st.markdown(f"**{title}**, стр. {page}{score_text}")
    if fragment.get("source_url"):
        st.caption(fragment["source_url"])
    if fragment.get("text"):
        st.caption(fragment["text"])


def show_found_item(item: dict) -> None:
    title = item.get("title") or "без заголовка"
    link = item.get("link") or ""
    source = item.get("source") or ""
    published = item.get("published") or "без даты"
    via = item.get("via") or ""
    head = md_link(title, link) if link else f"**{title}**"
    st.markdown(f"- {head}  \n{source} · {published} · {via}")
    if item.get("summary"):
        st.caption(item["summary"])


def show_rejected(rejected: list) -> None:
    if not rejected:
        return
    st.markdown("**Отброшенные сайты**")
    for item in rejected:
        if isinstance(item, str):
            st.markdown(f"- `{item}`")
            continue
        reason = item.get("reason") or ""
        suffix = f" — {reason}" if reason else ""
        st.markdown(f"- `{item.get('domain')}`{suffix}")


def md_link(title: str, link: str) -> str:
    safe = title.replace("[", "〔").replace("]", "〕")
    return f"[{safe}]({link})"


def parse_legacy_search(line: str) -> dict | None:
    """Строка вида `_Поиск в источниках за 7 дн.: запрос_` из старых ответов."""
    if not (line.startswith("_Поиск ") and line.endswith("_")):
        return None
    head, separator, query = line[len("_Поиск ") : -1].partition(": ")
    if not separator or not head.endswith(" дн.") or " за " not in head:
        return None
    where, _, days_part = head.partition(" за ")
    days_text = days_part.removesuffix(" дн.").strip()
    if not days_text.isdigit():
        return None
    if where == "в источниках":
        mode = SEARCH_MODES["sources"]
    elif where == "в интернете":
        mode = SEARCH_MODES["internet"]
    else:
        mode = where
    return {
        "kind": "call",
        "title": "Вызов search_news",
        "name": "search_news",
        "query": query,
        "days": int(days_text),
        "text": mode,
    }


def legacy_trace(content: str) -> tuple[list[dict], str]:
    """Забирает ведущие строки «Поиск…» из старого ответа в шаги хода работы.

    Раньше они писались прямо в текст. Файл сессии не переписываем: так
    разобранный блок виден и у уже сохранённых диалогов.
    """
    steps: list[dict] = []
    rest = content
    while True:
        body = rest.lstrip("\n")
        line, _, tail = body.partition("\n")
        step = parse_legacy_search(line.strip())
        if not step:
            return (steps, body) if steps else ([], content)
        steps.append(step)
        rest = tail


def show_needs(items: list[dict] | None) -> None:
    if not items:
        return
    with st.expander("Агенту не хватает", expanded=False):
        for row in items:
            st.markdown(
                f"**{row.get('kind', '?')}** — {row.get('what', '')}\n\n{row.get('why', '')}"
            )


def show_saved_message(message: dict, *, key: str) -> None:
    content = message.get("content") or ""
    trace = list(message.get("trace") or [])
    if not trace and message.get("role") == "assistant":
        trace, content = legacy_trace(content)
    if message.get("role") == "assistant":
        content = tool_markup.answer_text(content)
    role = message.get("role") or "assistant"
    with st.chat_message(role, avatar=message_avatar(role)):
        if trace:
            with st.expander(trace_label(trace), expanded=False, key=key):
                show_trace(trace, key=key)
        for chart_index, chart in enumerate(message_charts(trace)):
            show_chart(chart, key=f"{key}_chart_{chart_index}")
        show_needs(message.get("needs"))
        if content:
            st.markdown(content)


def run_agent_turn(
    llm: LLM,
    history: list[dict],
    sources: list[news.Source],
    mode: str,
    cutoff: date | None = None,
) -> TurnResult:
    """Рисует ход работы над ответом и возвращает то, что нужно сохранить.

    Блок перерисовывается целиком: так он совпадает с блоком у уже сохранённого
    сообщения. Пока модель ищет и рассуждает, блок раскрыт. Когда пошёл текст
    ответа, сворачивается — вывод читается сразу, шаги остаются под рукой.
    """
    trace_holder = st.empty()
    charts_holder = st.empty()
    answer_box = st.empty()
    trace: list[dict] = []
    needs: list[dict] = []
    pending = ""
    painted = 0
    answer = ""
    folded = False
    # Ключ виджета занят до конца прогона, даже если блок уже затёрт через st.empty().
    # Второй paint с тем же live_chart_0 роняет ответ. Пока графики те же, блок не трогаем.
    chart_generation = 0
    shown_charts: list[dict] | None = None

    def visible_steps() -> list[dict]:
        steps = list(trace)
        text = pending.strip()
        if text:
            steps.append({"kind": "reasoning", "text": text})
        return steps

    def paint(*, expanded: bool) -> None:
        steps = visible_steps()
        if not steps:
            trace_holder.empty()
            return
        with trace_holder.container():
            with st.expander(trace_label(steps), expanded=expanded):
                show_trace(steps)

    def paint_charts() -> None:
        nonlocal chart_generation, shown_charts
        specs = message_charts(trace)
        if specs == shown_charts:
            return
        if not specs:
            shown_charts = specs
            charts_holder.empty()
            return
        chart_generation += 1
        with charts_holder.container():
            for chart_index, chart in enumerate(specs):
                show_chart(chart, key=f"live_chart_{chart_generation}_{chart_index}")
        shown_charts = specs

    def show_answer(*, done: bool) -> None:
        if answer:
            answer_box.markdown(answer if done else answer + "▌")
        elif done or visible_steps():
            answer_box.empty()
        else:
            answer_box.markdown("_Агент работает…_")

    def commit_reasoning() -> None:
        nonlocal pending, painted
        text = pending.strip()
        pending = ""
        painted = 0
        if text:
            trace.append({"kind": "reasoning", "text": text})

    show_answer(done=False)
    try:
        for event in reply(llm, history, sources, mode, cutoff=cutoff):
            if isinstance(event, ReasoningChunk):
                pending += event.text
                if not folded and (painted == 0 or len(pending) - painted >= REASONING_PAINT_EVERY):
                    paint(expanded=True)
                    painted = len(pending)
                    show_answer(done=False)
                continue
            if isinstance(event, dict):
                if event.get("kind") == "needs":
                    needs.extend(event.get("items") or [])
                    continue
                # Сигнал, не шаг: черновик уже на экране, его место займёт доработка.
                if event.get("kind") == "reset_answer":
                    answer = ""
                    answer_box.markdown("_Дорабатываю ответ…_")
                    continue
                commit_reasoning()
                trace.append(event)
                folded = False
                paint(expanded=True)
                paint_charts()
                show_answer(done=False)
                continue
            if not isinstance(event, str):
                continue
            commit_reasoning()
            if not folded:
                folded = True
                if trace:
                    paint(expanded=False)
            answer += event
            show_answer(done=False)
    except Exception as exc:
        commit_reasoning()
        trace.append({"kind": "note", "title": "Ошибка", "text": str(exc)})
        paint(expanded=True)
        paint_charts()
        show_answer(done=True)
        return TurnResult(answer=answer, trace=trace, error=str(exc), needs=needs or None)

    commit_reasoning()
    if trace:
        paint(expanded=False)
    paint_charts()
    show_answer(done=True)
    return TurnResult(answer=answer, trace=trace, needs=needs or None)


def sources_table(sources: list[news.Source]) -> pd.DataFrame:
    columns = ["name", "url", "feed_url", "enabled"]
    rows = [
        {"name": s.name, "url": s.url, "feed_url": s.feed_url, "enabled": s.enabled}
        for s in sources
    ]
    return pd.DataFrame(rows, columns=columns)


def sources_from_table(
    table: pd.DataFrame, saved: list[news.Source]
) -> tuple[list[news.Source], list[str]]:
    """Проверяет строки таблицы; для новых сайтов без RSS ищет ленту.

    У уже сохранённых сайтов ленту заново не ищем: поиск ходит на сайт
    несколько раз, и на длинном списке каждое сохранение тянулось бы минутами.
    """
    saved_urls = {source.url for source in saved}
    sources: list[news.Source] = []
    errors: list[str] = []
    for row in table.to_dict("records"):
        try:
            source = news.source_from_row(row, saved_urls)
        except ValueError as exc:
            errors.append(f"{row.get('name') or row.get('url') or 'Строка без названия'}: {exc}")
            continue
        if source:
            sources.append(source)
    return sources, errors


def show_search_results(result: dict) -> None:
    if not result["sources"] and result["scope"] == "sources":
        st.info("Нет включённых источников. Добавьте сайт в таблицу выше.")
        return
    for error in result["errors"]:
        st.warning(f"{error['source']}: {error['error']}")
    if result["rejected"]:
        with st.expander(f"Отброшено как ненадёжные: {len(result['rejected'])}"):
            for item in result["rejected"]:
                st.markdown(f"- `{item['domain']}` — {item['reason']}")
    if not result["items"]:
        st.info("Ничего не найдено.")
    for item in result["items"]:
        date = item.published.strftime("%d.%m.%Y %H:%M") if item.published else "без даты"
        st.markdown(f"**[{item.title}]({item.link})**  \n{item.source} · {date} · {item.via}")
        if item.summary:
            st.caption(item.summary)


def documents_table(docs: list[documents.Document]) -> pd.DataFrame:
    rows = [
        {
            "title": doc.title,
            "filename": doc.filename,
            "pages": doc.pages,
            "published": doc.published,
            "enabled": doc.enabled,
        }
        for doc in docs
    ]
    return pd.DataFrame(rows, columns=["title", "filename", "pages", "published", "enabled"])


def show_documents_page() -> None:
    page_header(
        "Источники",
        "Дополнительные источники",
        "Сюда кладутся большие аналитические отчёты в PDF: открытые обзоры и закрытые "
        "файлы, которые нельзя отправлять наружу. Текст режется на фрагменты, фрагменты "
        "считаются в векторы локальной моделью и лежат в базе FAISS. Агент в чате сам "
        "ищет по ним и сам выбирает, сколько фрагментов взять. В ответе он называет "
        "документ и страницу. Файлы хранятся в data/documents; закрытые в git не попадают.",
    )
    if documents.index_is_stale() and documents.read_catalog().documents:
        try:
            with st.spinner(
                "Собираю базу отчётов. Первый раз это несколько минут: векторы считаются локально."
            ):
                documents.ensure_index()
        except Exception as exc:
            st.error(str(exc))
    notice = st.session_state.pop("documents_notice", "")
    if notice:
        st.success(notice)

    catalog = documents.read_catalog()
    with st.form("upload_documents", clear_on_submit=True):
        uploads = st.file_uploader(
            "PDF",
            type="pdf",
            accept_multiple_files=True,
            help="Можно сразу несколько файлов. После загрузки база пересчитается.",
        )
        upload = st.form_submit_button("Загрузить")
    if upload:
        if not uploads:
            st.warning("Выберите хотя бы один PDF.")
        else:
            added, errors = documents.add_uploads(
                [(item.name, item.getvalue()) for item in uploads]
            )
            for error in errors:
                st.error(error)
            if added:
                try:
                    with st.spinner("Добавляю документы в базу"):
                        report = documents.ensure_index()
                except Exception as exc:
                    st.error(str(exc))
                else:
                    names = ", ".join(item.title for item in added)
                    st.session_state.documents_notice = (
                        f"Загружено: {names}. В базе {report['chunks']} фрагментов."
                    )
                    st.rerun()

    if catalog.documents:
        with st.form("documents_form"):
            table = st.data_editor(
                documents_table(catalog.documents),
                num_rows="fixed",
                width="stretch",
                hide_index=True,
                disabled=["filename", "pages"],
                column_config={
                    "title": st.column_config.TextColumn("Название"),
                    "filename": st.column_config.TextColumn("Файл"),
                    "pages": st.column_config.NumberColumn("Страниц"),
                    "published": st.column_config.TextColumn(
                        "Дата публикации",
                        help="YYYY-MM-DD. В проверочном режиме отчёты без даты или новее отсечки не попадают в контекст.",
                    ),
                    "enabled": st.column_config.CheckboxColumn(
                        "В поиске",
                        default=True,
                        help="Снятый флажок убирает документ из выдачи и не пересчитывает базу",
                    ),
                },
            )
            delete_names = st.multiselect(
                "Удалить файлы",
                [doc.filename for doc in catalog.documents],
                format_func={doc.filename: doc.title for doc in catalog.documents}.get,
            )
            saved = st.form_submit_button("Сохранить список")
        if saved:
            removed = documents.apply_edits(table.to_dict("records"), delete_names)
            if removed or documents.index_is_stale():
                try:
                    with st.spinner("Пересчитываю базу"):
                        documents.ensure_index()
                except Exception as exc:
                    st.error(str(exc))
                    st.stop()
            st.session_state.documents_notice = (
                "Список сохранён, база пересчитана." if removed else "Список сохранён."
            )
            st.rerun()
    else:
        st.info("Пока нет документов. Загрузите PDF выше.")

    info = documents.stats()
    if info["empty"]:
        st.warning(
            "В этих файлах нет текстового слоя, поиск их не видит: "
            + ", ".join(info["empty"])
            + ". Скан без распознавания сюда не подходит."
        )
    chunks = "база ещё не собрана" if info["stale"] else f"в базе {info['chunks']} фрагментов"
    st.caption(f"Модель {info['model']}. Чанк {info['chunk_size']} символов, {chunks}.")

    with st.form("chunk_size_form"):
        size = st.number_input(
            "Размер чанка, символов",
            min_value=documents.MIN_CHUNK,
            max_value=documents.MAX_CHUNK,
            value=catalog.chunk_size,
            step=100,
            help=(
                "На сколько символов режется страница. Модель читает 512 токенов: "
                "более длинный кусок режется ещё раз, чтобы хвост не потерялся. "
                "Новое значение пересобирает всю базу."
            ),
        )
        save_size = st.form_submit_button("Сохранить и пересчитать")
    if save_size:
        documents.write_chunk_size(int(size))
        if documents.index_is_stale():
            try:
                with st.spinner("Размер чанка изменился, векторы считаются заново"):
                    report = documents.ensure_index()
            except Exception as exc:
                st.error(str(exc))
                st.stop()
            st.session_state.documents_notice = f"База пересчитана: {report['chunks']} фрагментов."
        else:
            st.session_state.documents_notice = "Размер чанка не изменился, база на месте."
        st.rerun()

    st.subheader("Проверка поиска")
    st.caption("Та же функция, что у агента: запрос и число фрагментов k. У каждого фрагмента есть документ и страница.")
    with st.form("documents_search_form"):
        query_col, k_col = st.columns([4, 1])
        with query_col:
            query = st.text_input(
                "Запрос",
                placeholder="спрос на нефть oil demand OPEC",
            )
        with k_col:
            k = st.number_input("Фрагментов", min_value=1, max_value=documents.MAX_K, value=documents.DEFAULT_K)
        searched = st.form_submit_button("Найти")
    if searched:
        try:
            with st.spinner("Ищу по отчётам"):
                result = documents.search(query, int(k))
        except Exception as exc:
            st.error(str(exc))
        else:
            if not result["fragments"]:
                st.info(result["note"])
            for fragment in result["fragments"]:
                show_fragment(fragment)


def show_model_card(card: forecast.ModelCard) -> None:
    with st.container(border=True):
        if card.loaded:
            state = ":green-badge[:material/check: Агенту доступна]"
        else:
            state = ":gray-badge[Не загружена]"
        if card.remote:
            origin = ":violet-badge[Hugging Face]"
        elif card.pretrained:
            origin = ":gray-badge[Предобученная]"
        else:
            origin = ":orange-badge[Свой ряд]"
        st.markdown(f"{state} {origin}")
        st.markdown(f"**{card.title}**")
        st.caption(card.method_label)
        st.markdown(card.summary)
        st.caption(f"{card.series_title} · {card.trained_from}—{card.trained_through} · {card.metric}")
        if card.source:
            st.caption(card.source)
        if card.loaded:
            if st.button("Выгрузить", key=f"unload_{card.id}", width="stretch"):
                forecast.unload(card.id)
                st.rerun()
            return
        if st.button("Загрузить", key=f"load_{card.id}", type="primary", width="stretch"):
            try:
                spinner = "Скачиваю веса с Hugging Face" if card.remote else "Загружаю коэффициенты"
                with st.spinner(spinner):
                    forecast.load(card.id)
            except Exception as exc:
                st.error(str(exc))
            else:
                st.rerun()


def show_models_page() -> None:
    forecast.prune_loaded()
    page_header(
        "Расчёт",
        "Модели",
        "Карточка — уже оценённая модель цены. «Загрузить» открывает её агенту в чате. "
        "У ARIMA, сглаживания и регрессии коэффициенты читаются из файла. "
        "У Chronos кнопка в первый раз скачивает веса с Hugging Face, дальше они лежат локально. "
        "Пока модель не загружена, агент не подставляет её цифры. "
        "Свой ряд и обучение — в разделе «Данные».",
    )
    notice = st.session_state.pop("models_notice", "")
    if notice:
        st.success(notice)

    cards = forecast.list_models()
    if not cards:
        st.info("Нет файлов моделей. Предобученные лежат в data/forecast/pretrained.")
    else:
        columns = st.columns(2)
        for index, card in enumerate(cards):
            with columns[index % 2]:
                show_model_card(card)

    trained = [card for card in cards if not card.pretrained]
    if trained:
        with st.form("delete_trained"):
            remove_models = st.multiselect(
                "Удалить свои модели",
                [card.id for card in trained],
                format_func={card.id: card.title for card in trained}.get,
            )
            drop_models = st.form_submit_button("Удалить выбранные модели")
        if drop_models and remove_models:
            try:
                forecast.delete_trained(remove_models)
            except (ValueError, KeyError) as exc:
                st.error(str(exc))
            else:
                st.session_state.models_notice = "Модели удалены."
                st.rerun()

    st.subheader("Данные")
    st.caption(
        "CSV с датой и одним числом. Дневной ряд перед обучением усредняется по месяцам, "
        "дыра длиннее месяца не заполняется. "
        "Свежий спот EIA и фьючерсы скачиваются отдельно и не подменяют снимок, "
        "на котором уже обучены готовые модели."
    )
    eia_col, futures_col = st.columns(2)
    with eia_col:
        if st.button("Скачать свежий спот EIA", width="stretch"):
            try:
                with st.spinner("Скачиваю Brent и WTI с сайта EIA"):
                    names = forecast.refresh_eia()
            except Exception as exc:
                st.error(str(exc))
            else:
                st.session_state.models_notice = "Скачано: " + ", ".join(names) + "."
                st.rerun()
    with futures_col:
        if st.button("Скачать фьючерсы", width="stretch"):
            try:
                with st.spinner("Скачиваю дневные закрытия и усредняю по месяцам"):
                    names = forecast.refresh_futures()
            except Exception as exc:
                st.error(str(exc))
            else:
                st.session_state.models_notice = "Скачано: " + ", ".join(names) + "."
                st.rerun()

    if "csv_uploader_key" not in st.session_state:
        st.session_state.csv_uploader_key = 0
    upload = st.file_uploader(
        "CSV",
        type="csv",
        key=f"price_csv_{st.session_state.csv_uploader_key}",
        help="Нужны колонка даты и колонка числа. Разделитель — запятая или точка с запятой.",
    )
    if upload is not None:
        try:
            preview = forecast.preview_csv(upload.getvalue())
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.dataframe(preview["head"], hide_index=True, width="stretch")
            date_col, value_col = st.columns(2)
            with date_col:
                date_name = st.selectbox("Колонка даты", preview["columns"], index=preview["date_index"])
            with value_col:
                value_name = st.selectbox(
                    "Колонка значения",
                    preview["columns"],
                    index=preview["value_index"],
                )
            series_title = st.text_input("Название ряда", value=Path(upload.name).stem)
            if st.button("Сохранить ряд"):
                try:
                    saved = forecast.save_upload(upload.getvalue(), series_title, date_name, value_name)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.csv_uploader_key += 1
                    st.session_state.models_notice = f"Ряд «{saved['title']}» сохранён."
                    st.rerun()

    datasets = forecast.list_datasets()
    if not datasets:
        st.info("Нет рядов. Скачайте спот или сохраните CSV.")
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Название": item["title"],
                        "Откуда": item["kind_label"],
                        "Единица": item["unit"],
                        "С": item["start"],
                        "По": item["end"],
                        "Месяцев": item["rows"],
                    }
                    for item in datasets
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        removable = [item for item in datasets if item["deletable"]]
        if removable:
            with st.form("delete_datasets"):
                remove_sets = st.multiselect(
                    "Удалить ряды",
                    [item["id"] for item in removable],
                    format_func={item["id"]: item["title"] for item in removable}.get,
                )
                drop_sets = st.form_submit_button("Удалить выбранные ряды")
            if drop_sets and remove_sets:
                try:
                    forecast.delete_datasets(remove_sets)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.models_notice = "Ряды удалены."
                    st.rerun()

        st.markdown("**Обучить**")
        st.caption("Новая карточка появляется в списке выше и не загружена, пока не нажата «Загрузить».")
        labels = {
            item["id"]: f"{item['title']} · {item['unit']} · {item['rows']} мес." for item in datasets
        }
        with st.form("train_model"):
            dataset_id = st.selectbox("Ряд", [item["id"] for item in datasets], format_func=labels.get)
            method = st.radio(
                "Метод",
                ["arima", "ets"],
                format_func=forecast.METHOD_LABELS.get,
                horizontal=True,
            )
            model_title = st.text_input("Название модели", placeholder="Например, Brent с 2020")
            train_clicked = st.form_submit_button("Обучить")
        if train_clicked:
            try:
                with st.spinner("Обучаю. ARIMA перебирает короткие порядки по AIC."):
                    trained_card = forecast.train(dataset_id, method, model_title)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state.models_notice = (
                    f"Обучена «{trained_card.title}». Нажмите «Загрузить» на карточке, чтобы агент мог её вызвать."
                )
                st.rerun()

    st.subheader("Проверка прогноза")
    st.caption("Та же функция, что у агента: модель, горизонт и, для баланса, изменение добычи.")
    loaded = [card for card in forecast.list_models() if card.loaded]
    if not loaded:
        st.info("Сначала нажмите «Загрузить» на карточке.")
        return
    loaded_labels = {card.id: card.title for card in loaded}
    with st.form("forecast_check"):
        model_id = st.selectbox("Модель", list(loaded_labels), format_func=loaded_labels.get)
        horizon = st.number_input(
            "Месяцев",
            min_value=forecast.MIN_HORIZON,
            max_value=forecast.MAX_HORIZON,
            value=3,
        )
        shock = st.number_input(
            "Изменение добычи, млн барр./сут",
            value=None,
            help="Пусто — без шока. Отрицательное число — сокращение. Только модель баланса.",
        )
        counted = st.form_submit_button("Посчитать")
    if counted:
        result = forecast.forecast_price(model_id, int(horizon), shock)
        if result.get("error"):
            st.error(result["error"])
        else:
            show_forecast_result(result)


def inject_theme() -> None:
    """Подключает ui.css. Палитра виджетов живёт в `.streamlit/config.toml`.

    Тема красит кнопки, таблицы, поля и графики. CSS нужен там, где настройки
    темы нет: боковое меню, шапка страницы, метки над чатом. Файл читается на
    каждом прогоне, поэтому правка ui.css видна после перезапуска скрипта.
    Стиль вставляется
    в боковую панель, а правило в файле прячет сам контейнер, чтобы не оставалась
    пустая полоса.
    """
    css = UI_CSS_PATH.read_text(encoding="utf-8")
    st.markdown("<style>" + css + "</style>", unsafe_allow_html=True)


def page_header(kicker: str, title: str, lead: str = "") -> None:
    """Шапка раздела: короткая рубрика, заголовок и зачем эта страница."""
    lead_html = f'<p class="lead">{html.escape(lead)}</p>' if lead else ""
    st.markdown(
        (
            '<header class="page-head">'
            f'<p class="kicker">{html.escape(kicker)}</p>'
            f"<h1>{html.escape(title)}</h1>"
            f"{lead_html}"
            "</header>"
        ),
        unsafe_allow_html=True,
    )


def message_avatar(role: str) -> str:
    if role == "user":
        return ":material/person:"
    return ":material/oil_barrel:"


def forecast_chip(titles: list[str]) -> tuple[str, str]:
    """Короткая метка прогноза и полная подсказка со списком загруженных моделей."""
    if not titles:
        return (
            "Прогноз выключен",
            "Пока на вкладке «Модели» не нажата «Загрузить», агент не подставляет ценовой путь.",
        )
    hint = (
        "Загружены: "
        + ", ".join(titles)
        + ". Агент вызывает прогноз сам, когда просят путь цены или эффект изменения добычи."
    )
    if len(titles) == 1:
        return f"Прогноз: {titles[0]}", hint
    return f"Прогноз: {titles[0]} и ещё {len(titles) - 1}", hint


def chat_status(loaded_titles: list[str]) -> None:
    """Метки вместо стопки серых подписей. Подробности — во всплывающей подсказке."""
    pdf_on = documents.tool_enabled()
    chips = [
        (
            "Отчёты в поиске" if pdf_on else "Отчёты не загружены",
            (
                "PDF из «Дополнительных источников» агент ищет в любом режиме новостей "
                "и сам выбирает, сколько фрагментов взять."
            )
            if pdf_on
            else "Загрузите PDF на вкладке «Дополнительные источники».",
        ),
        forecast_chip(loaded_titles),
        (
            "График по ряду",
            "Агент рисует сохранённый спот Brent, WTI и другие CSV. Числа, которых нет в файле или в ответе, он не дорисовывает.",
        ),
    ]
    parts = [
        f'<span class="chip" title="{html.escape(hint, quote=True)}">{html.escape(label)}</span>'
        for label, hint in chips
    ]
    st.markdown(f'<div class="chips">{"".join(parts)}</div>', unsafe_allow_html=True)


def show_brand() -> None:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark" aria-hidden="true"></div>
          <div>
            <div class="brand-name">Oil Baron</div>
            <div class="brand-tag">Нефть и газ</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_empty_desk() -> None:
    st.markdown(
        """
        <div class="empty-desk">
          <p class="kicker">Стол аналитика</p>
          <h2>Спросите про рынок</h2>
          <p>Цена, добыча, баланс или свежий отчёт. Агент читает сохранённые ряды и отчёты и рисует график по ним.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Oil Baron",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    models = load_llms()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

labels = [model.label for model in models]
default = os.environ.get("DEFAULT_LLM", labels[0])
if default not in labels:
    default = labels[0]

if "store" not in st.session_state:
    store = read_store()
    if not store["sessions"]:
        add_session(store)
        write_store(store)
    else:
        active_session(store)
    st.session_state.store = store
if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = read_system_prompt()
else:
    # Файл промпта могли обновить, пока вкладка открыта. Подхватываем его,
    # если в сессии нет нового раздела. Правку из «Настроек», где раздел уже есть, не затираем.
    disk_prompt = read_system_prompt()
    session_prompt = st.session_state.system_prompt
    missing_chart = "draw_chart" not in session_prompt and "draw_chart" in disk_prompt
    missing_work = "# Как работать" not in session_prompt and "# Как работать" in disk_prompt
    missing_series = "read_series" not in session_prompt and "read_series" in disk_prompt
    if missing_chart or missing_work or missing_series:
        st.session_state.system_prompt = disk_prompt
if "news_sources" not in st.session_state:
    st.session_state.news_sources = news.read_sources()
if st.session_state.get("model") not in labels:
    st.session_state.model = default

PAGES = [
    ("chat", "Чат"),
    ("news", "Открытые источники"),
    ("documents", "Дополнительные источники"),
    ("models", "Модели"),
    ("settings", "Настройки"),
]
page_ids = [page_id for page_id, _ in PAGES]
if st.session_state.get("page") not in page_ids:
    st.session_state.page = page_ids[0]
if "sessions_open" not in st.session_state:
    st.session_state.sessions_open = True

store = st.session_state.store
current = active_session(store)

with st.sidebar:
    inject_theme()
    show_brand()
    with st.container(key="section_chat"):
        chat_label = "Чат  ▾" if st.session_state.sessions_open else "Чат  ▸"
        if st.button(
            chat_label,
            key="nav_chat",
            icon=":material/forum:",
            width="stretch",
            type="primary" if st.session_state.page == "chat" else "secondary",
        ):
            if st.session_state.page == "chat":
                st.session_state.sessions_open = not st.session_state.sessions_open
            else:
                st.session_state.page = "chat"
                st.session_state.sessions_open = True
            st.rerun()
    if st.session_state.sessions_open:
        with st.container(key="sessions"):
            st.caption("Сессии")
            with st.container(key="session_actions"):
                with st.form(f"rename_{current['id']}", border=False):
                    new_name = st.text_input(
                        "Название",
                        value=current["name"],
                        label_visibility="collapsed",
                        placeholder="Название",
                    )
                    # «Переименовать» — первая кнопка формы: Enter в поле названия
                    # сохраняет имя. Удаление и новая сессия только по своему клику.
                    with st.container(horizontal=True, gap="xsmall", wrap=False):
                        renamed = st.form_submit_button("Переименовать")
                        create = st.form_submit_button("Новая сессия")
                        deleted = st.form_submit_button("Удалить")
            if renamed:
                current["name"] = new_name.strip() or current["name"]
                write_store(store)
                st.rerun()
            if create:
                add_session(store)
                write_store(store)
                st.session_state.page = "chat"
                st.rerun()
            if deleted:
                delete_session(store, current["id"])
                write_store(store)
                st.session_state.page = "chat"
                st.rerun()
            with st.container(key="session_list"):
                for session in store["sessions"]:
                    if st.button(
                        session["name"],
                        key=f"session_{session['id']}",
                        width="stretch",
                        type="primary" if session["id"] == store["active_id"] else "secondary",
                    ):
                        store["active_id"] = session["id"]
                        write_store(store)
                        st.session_state.page = "chat"
                        st.rerun()
    with st.container(key="section_news"):
        if st.button(
            "Открытые источники",
            key="nav_news",
            icon=":material/public:",
            width="stretch",
            type="primary" if st.session_state.page == "news" else "secondary",
        ):
            st.session_state.page = "news"
            st.rerun()
    with st.container(key="section_documents"):
        if st.button(
            "Дополнительные источники",
            key="nav_documents",
            icon=":material/menu_book:",
            width="stretch",
            type="primary" if st.session_state.page == "documents" else "secondary",
        ):
            st.session_state.page = "documents"
            st.rerun()
    with st.container(key="section_models"):
        if st.button(
            "Модели",
            key="nav_models",
            icon=":material/monitoring:",
            width="stretch",
            type="primary" if st.session_state.page == "models" else "secondary",
        ):
            st.session_state.page = "models"
            st.rerun()
    with st.container(key="section_settings"):
        if st.button(
            "Настройки",
            key="nav_settings",
            icon=":material/tune:",
            width="stretch",
            type="primary" if st.session_state.page == "settings" else "secondary",
        ):
            st.session_state.page = "settings"
            st.rerun()

page = st.session_state.page

if page == "settings":
    page_header(
        "Кабинет",
        "Настройки",
        "Модель для этого чата и инструкции, которые уходят с каждым сообщением.",
    )
    st.selectbox("Модель", labels, key="model")
    active_llm = next(model for model in models if model.label == st.session_state.model)
    cut = llm_cutoff_date(active_llm)
    st.caption(
        "Cut-off модели: "
        + (cut.isoformat() if cut else "не указан (добавьте пятую колонку в LLMS в .env)")
    )
    with st.form("system_prompt_form"):
        draft = st.text_area(
            "Системный промпт",
            value=st.session_state.system_prompt,
            height=240,
            placeholder="Вы полезный ассистент.",
            help="Инструкции для агента. Записываются в data/system_prompt.md по кнопке «Сохранить» и отправляются с каждым сообщением.",
        )
        submitted = st.form_submit_button("Сохранить")
    if submitted:
        st.session_state.system_prompt = draft
        write_system_prompt(draft)
        st.success("Промпт сохранён")
    st.stop()

if page == "news":
    page_header(
        "Источники",
        "Открытые источники",
        "В режиме чата «Сохранённые источники» агент ищет только на этих сайтах: "
        "в RSS-лентах (самое свежее) и веб-поиском DeepSeek по домену сайта (архив и сайты без RSS). "
        "В режиме «Весь интернет» эти сайты считаются надёжными без проверки, а остальные "
        "проходят фильтр надёжности. "
        "Пустое поле «RSS-лента» заполнится при сохранении, если ленту удастся найти. "
        "Снимите «Искать», чтобы временно отключить источник.",
    )
    if not news.web_search_enabled():
        st.warning(
            f"Веб-поиск выключен: нет ключа {news.WEB_SEARCH_KEY_ENV} в .env. "
            "Агент ищет только в RSS-лентах."
        )
    notice = st.session_state.pop("news_notice", "")
    if notice:
        st.success(notice)
    with st.form("news_sources_form"):
        table = st.data_editor(
            sources_table(st.session_state.news_sources),
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Название"),
                "url": st.column_config.TextColumn("Сайт", help="Например, https://oilprice.com"),
                "feed_url": st.column_config.TextColumn(
                    "RSS-лента",
                    help="Можно оставить пустым: лента найдётся по адресу сайта, "
                    "а если её нет, источник будет искаться только веб-поиском",
                ),
                "enabled": st.column_config.CheckboxColumn("Искать", default=True),
            },
        )
        saved = st.form_submit_button("Сохранить")
    if saved:
        with st.spinner("Проверяю источники"):
            sources, errors = sources_from_table(table, st.session_state.news_sources)
        if errors:
            st.error("Источники не сохранены. Исправьте строки:\n\n- " + "\n- ".join(errors))
        else:
            news.write_sources(sources)
            st.session_state.news_sources = sources
            without_feed = [source.name for source in sources if not source.feed_url]
            notice = f"Сохранено источников: {len(sources)}."
            if without_feed:
                notice += " Только веб-поиск, без RSS: " + ", ".join(without_feed) + "."
            st.session_state.news_notice = notice
            st.rerun()

    st.subheader("Проверка поиска")
    st.caption("Так же ищет агент: те же каналы, те же источники, тот же отбор результатов.")
    with st.form("news_search_form"):
        query_col, days_col = st.columns([4, 1])
        with query_col:
            query = st.text_input("Ключевые слова", placeholder="ОПЕК+ квоты OPEC quota")
        with days_col:
            days = st.number_input("За дней", min_value=1, max_value=3650, value=news.DEFAULT_DAYS)
        scope = st.radio(
            "Где искать",
            news.SCOPES,
            format_func=SEARCH_MODES.get,
            horizontal=True,
        )
        searched = st.form_submit_button("Найти")
    if searched:
        with st.spinner("Ищу"):
            result = news.search(st.session_state.news_sources, query, int(days), scope)
        show_search_results(result)
    st.stop()

if page == "documents":
    show_documents_page()
    st.stop()

if page == "models":
    show_models_page()
    st.stop()

current = active_session(store)

session_cutoff = cutoff_gate.parse_cutoff(current.get("cutoff"))
head_pills = html.escape(st.session_state.model)
if session_cutoff:
    head_pills += f' · <span class="cutoff-pill">Проверка на {session_cutoff.strftime("%d.%m.%Y")}</span>'
st.markdown(
    (
        '<header class="page-head chat-head">'
        "<div>"
        '<p class="kicker">Диалог</p>'
        f"<h1>{html.escape(current['name'])}</h1>"
        "</div>"
        f'<p class="model-pill">{head_pills}</p>'
        "</header>"
    ),
    unsafe_allow_html=True,
)

# Постоянный `key`: без него идентификатор виджета зависит от параметров,
# и быстрый второй клик уходит в старый виджет и откатывается.
# `persist_state="session"` хранит выбор, пока открыта другая вкладка.
with st.container(key="chat_toolbar"):
    mode_col, clear_col = st.columns([5, 1], vertical_alignment="center")
    if not current["messages"]:
        back_col, date_col = st.columns([2, 3], vertical_alignment="center")
        with back_col:
            backtest_on = st.toggle(
                "Проверочный режим",
                value=bool(current.get("cutoff")),
                key=f"backtest_{current['id']}",
            )
        with date_col:
            if backtest_on:
                default_cut = session_cutoff or date.today()
                chosen = st.date_input(
                    "Отсечка",
                    value=default_cut,
                    max_value=date.today(),
                    key=f"cutoff_date_{current['id']}",
                    label_visibility="collapsed",
                )
                iso = chosen.isoformat()
                if current.get("cutoff") != iso:
                    current["cutoff"] = iso
                    write_store(store)
            elif current.get("cutoff"):
                current["cutoff"] = None
                write_store(store)
    with mode_col:
        search_mode = st.segmented_control(
            "Поиск",
            list(SEARCH_MODES),
            format_func=SEARCH_MODES.get,
            default="sources",
            key="search_mode",
            persist_state="session",
            required=True,
            label_visibility="collapsed",
            help="Где агент ищет новости для ответа. «Весь интернет» отбрасывает ненадёжные сайты.",
        )
    with clear_col:
        if st.button("Очистить", icon=":material/mop:", type="tertiary", width="stretch"):
            current["messages"] = []
            write_store(store)
            st.rerun()
loaded_models = [card.title for card in forecast.list_models() if card.loaded]
chat_status(loaded_models)
if search_mode != "off" and not news.web_search_enabled():
    st.caption(f"Веб-поиск выключен: нет {news.WEB_SEARCH_KEY_ENV} в .env.")

if not current["messages"]:
    show_empty_desk()

for index, message in enumerate(current["messages"]):
    show_saved_message(message, key=f"trace_{current['id']}_{index}")

prompt = st.chat_input("Спросите про рынок")
llm = next(model for model in models if model.label == st.session_state.model)
if not prompt:
    st.stop()

current["messages"].append({"role": "user", "content": prompt})
write_store(store)
with st.chat_message("user", avatar=message_avatar("user")):
    st.markdown(prompt)

if not llm.api_key:
    st.error(f"Укажите {llm.key_env} в .env")
    st.stop()

session_cutoff = cutoff_gate.parse_cutoff(current.get("cutoff"))
if session_cutoff is not None:
    ok, _ = cutoff_gate.check_llm(llm_cutoff_date(llm), session_cutoff)
    if not ok:
        candidates = [(model.label, llm_cutoff_date(model)) for model in models]
        rejection = cutoff_gate.llm_rejection_message(
            session_cutoff,
            llm.label,
            llm_cutoff_date(llm),
            candidates,
        )
        with st.chat_message("assistant", avatar=message_avatar("assistant")):
            st.markdown(rejection)
        current["messages"].append({"role": "assistant", "content": rejection})
        write_store(store)
        st.stop()

with st.chat_message("assistant", avatar=message_avatar("assistant")):
    result = run_agent_turn(
        llm,
        request_messages(
            st.session_state.system_prompt, current["messages"], cutoff=session_cutoff
        ),
        st.session_state.news_sources,
        search_mode,
        cutoff=session_cutoff,
    )
    if result.error:
        st.error(result.error)
    show_needs(result.needs)

if result.answer or result.trace:
    saved: dict = {"role": "assistant", "content": result.answer}
    if result.trace:
        saved["trace"] = result.trace
    if result.needs:
        saved["needs"] = result.needs
    current["messages"].append(saved)
    write_store(store)
if result.error:
    st.stop()
