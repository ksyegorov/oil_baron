"""Диалог с моделью: сессии, запрос и ход одного ответа.

Экран этот модуль не рисует. `reply` отдаёт события: куски текста,
рассуждение и шаги хода работы. Переходы между ними задаёт граф
`turn_graph.py`. `frontend/app.py` показывает события и записывает
готовый ответ в сессию.

Список моделей и ключи читаются из `.env` в корне репозитория.
Их подхватывает `paths.py` в момент импорта пакета.
"""

import json
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlsplit

from openai import OpenAI

from . import charts, claims, cutoff_gate, documents, forecast, news, tool_markup
from .llm_env import API_KEY_ENV, api_key, base_url, model_rows, openai_client_kwargs, proxy
from .paths import REPO

PROMPT_PATH = REPO / "data" / "system_prompt.md"
BACKTEST_PROMPT_PATH = REPO / "data" / "backtest_prompt.md"
SESSIONS_PATH = REPO / "data" / "sessions.json"


@dataclass
class LLM:
    label: str
    base_url: str
    key_env: str
    api_key: str
    model: str
    knowledge_cutoff: str = ""


def load_llms() -> list[LLM]:
    """Список моделей из `LLMS`. Ключ и адрес — общие, из `LLM_API_KEY` и `LLM_BASE_URL`."""
    key = api_key()
    url = base_url()
    return [
        LLM(
            label=label,
            base_url=url,
            key_env=API_KEY_ENV,
            api_key=key,
            model=model,
            knowledge_cutoff=cutoff,
        )
        for label, model, cutoff in model_rows()
    ]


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
    "Сначала прямой ответ. "
    + claims.CONTRACT
    + " Узкий вопрос не разворачивай в обзор рынка. "
    "Не вызывай функции и не пиши служебную разметку."
)
REPORT_RETRY = (
    "Это был служебный вызов функции, а не ответ. Функции выключены. "
    "Сразу напиши ответ на вопрос пользователя по уже найденному, без разметки вызова."
)
# Отдельный вызов после черновика. Узкий вопрос: закрыт ли запрос.
# Сомнение — «да», иначе короткий верный текст будет переписан в обзор.
# Источник цифры и конец ряда — не лишний текст: доработка их не вырезает.
REVIEW_PROMPT = """Ты проверяешь, отвечает ли готовый текст на запрос пользователя.

Критерий один: закрыт ли запрос.
- Есть прямой ответ на то, что спросили.
- Если пользователь задал формат (коротко, таблица, один показатель, список), формат соблюдён.
- Число пунктов («не больше трёх») — потолок, только если пользователь сам его задал. Тогда лишний пункт или абзац «ещё из той же выдачи» значит, что формат не соблюдён: fits false. В comments скажи убрать лишние пункты и не добавлять новые.
- Источник цифры и оговорка, что последняя дата сохранённого ряда — не сегодняшний день, запрос закрывают. Это не лишний пункт и не повод ставить fits false.
- Текст не уходит в другую тему вместо ответа.
- Если нужная модель прогноза не загружена и текст просит нажать «Загрузить» на вкладке «Модели», не подставляя цены, запрос закрыт: fits true. Не требуй выдуманный ценовой путь.

Узкий вопрос, закрытый коротко, — это ответ. Не требуй обзора рынка и разделов, которых не просили.
Не оценивай стиль. Не предлагай новые поиски и расчёты: доработка идёт только по уже написанному.
Сомневаешься — ставь fits true. fits false только когда текст явно мимо: ответил не на тот вопрос, не дал то, что прямо попросили, или проигнорировал заданный формат.

Ответ строго JSON без пояснений вокруг:
{"fits": true}
или
{"fits": false, "comments": "что не так и как переписать, до 60 слов"}"""
# За один раунд модель часто просит несколько поисков сразу, а каждый поиск
# новостей — это больше десятка платных запросов к Search API. Поэтому лимит
# на весь ответ. Поиск по PDF и прогноз цены в этот счётчик не входят.
# У PDF свой потолок: промпт разрешает один вызов и второй, если цифры нет.
# Третий модель всё равно делала, поэтому его останавливает код, как поиск новостей.
MAX_SEARCHES = 6
MAX_DOCUMENT_SEARCHES = 2
MAX_AGENT_FETCHES = 2
SEARCH_LIMIT_NOTE = json.dumps(
    {"error": "Лимит поисков на один ответ исчерпан. Отвечай по уже найденному."},
    ensure_ascii=False,
)
CHART_NOT_ASKED = json.dumps(
    {
        "error": (
            "Пользователь не просил график. "
            "Не рисуй его по своей инициативе и отвечай текстом."
        )
    },
    ensure_ascii=False,
)
DOCUMENT_SEARCH_LIMIT = json.dumps(
    {
        "error": (
            "Лимит поисков по отчётам на один ответ исчерпан. "
            "Отвечай по уже найденным фрагментам."
        )
    },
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


# Заголовки заметок, по которым экран узнаёт обрыв хода.
STOP_TITLE = "Остановлено"
CLARIFY_TITLE = "Уточнение"


class TurnInterrupted(Exception):
    """Ход оборван с экрана: остановка или уточнение.

    Уточнение лежит в `clarification`. Пустое значение — это именно остановка,
    без следующего вопроса.
    """

    def __init__(self, clarification: str | None = None):
        self.clarification = clarification or None
        super().__init__(self.clarification or "остановлено")


class TurnControl:
    """Флаг, который экран поднимает, пока идёт ход.

    Ход читает его между шагами и между кусками ответа модели. Экран вызывает
    `stop` или `clarify` из другого потока: пока скрипт занят ожиданием модели,
    виджеты Streamlit не обрабатываются, поэтому сам ход крутится в фоне.
    Долгий вызов, который уже ушёл в сеть (поиск, проверка черновика),
    дочитывается: оборвать его посередине нельзя, флаг сработает сразу после.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._clarification: str | None = None
        self._stream = None

    def stop(self) -> None:
        self._stop.set()
        self._close_stream()

    def clarify(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            self.stop()
            return
        with self._lock:
            self._clarification = cleaned
        self._stop.set()
        self._close_stream()

    def bind_stream(self, stream) -> None:
        """Запоминает поток модели, чтобы остановка закрыла его, не дожидаясь хвоста."""
        with self._lock:
            self._stream = stream
            stopped = self._stop.is_set()
        if stream is not None and stopped:
            self._close_stream()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    @property
    def clarification(self) -> str | None:
        with self._lock:
            return self._clarification

    def checkpoint(self) -> None:
        if not self._stop.is_set():
            return
        with self._lock:
            text = self._clarification
        raise TurnInterrupted(text)

    def _close_stream(self) -> None:
        # Замок на время close() не держим: чтение потока может само
        # прийти в checkpoint и ждать этот же замок.
        with self._lock:
            stream = self._stream
        close = getattr(stream, "close", None)
        if close is None:
            return
        try:
            close()
        except Exception:
            return


def find_interrupt(exc: BaseException) -> TurnInterrupted | None:
    """Достаёт обрыв хода, если граф обернул его в другую ошибку."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TurnInterrupted):
            return current
        current = current.__cause__ or current.__context__
    return None


def interrupt_note(clarification: str | None) -> dict:
    """Шаг хода работы: почему ответ оборвался."""
    text = (clarification or "").strip()
    if text:
        if len(text) > 240:
            text = text[:240].rstrip() + "…"
        return {
            "kind": "note",
            "title": CLARIFY_TITLE,
            "text": "Ход остановлен, чтобы учесть уточнение: " + text,
        }
    return {
        "kind": "note",
        "title": STOP_TITLE,
        "text": "Ход остановлен. Уже сделанные шаги сохранены.",
    }


def interrupted_text(answer: str, trace: list, clarification: str | None = None) -> str:
    """Текст реплики, если своего ответа ещё нет.

    Пустую реплику ассистента API следующего хода не примет. Короткая фраза
    говорит модели, что предыдущий ход оборвали, и её же видит человек.
    Уже написанный ответ не подменяется: он и есть то, что успели получить.
    """
    if (answer or "").strip():
        return answer
    titles = {
        step.get("title")
        for step in trace
        if isinstance(step, dict) and step.get("kind") == "note"
    }
    if (clarification or "").strip() or CLARIFY_TITLE in titles:
        return "Ход прерван, чтобы учесть уточнение."
    if STOP_TITLE in titles:
        return "Остановлено."
    return answer or ""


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
    control: TurnControl | None = None,
    debug: bool = False,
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
    она задаёт параметром `k`. `forecast_price` считает сценарий цены по уже загруженной модели.
    `request_model_load` просит включить карточку, которая в списке есть, но выключена.
    `read_series` читает сохранённый CSV, `draw_chart` рисует переданные ряды
    или этот CSV по `dataset_id`. Результат кладётся в историю запроса как
    сообщение `tool`, и модель отвечает снова. В режиме `off` нет только
    поиска новостей. Отчёты, ряды, прогноз и график доступны в любом режиме.

    Когда текст готов, отдельный вызов спрашивает, закрывает ли он запрос.
    Код в том же узле сверяет числа с материалами хода. Если запрос не закрыт,
    текст один раз переписывается без функций. Если число не подтверждено,
    в обычном режиме ответ не принимается: причина уходит агенту, и так до
    трёх попыток. В отладке (`debug`) повтор из-за цифр не запускается.
    Эти переходы, лимит раундов и повтор просочившегося вызова живут в графе
    `turn_graph.py`.

    `control` поднимает экран, когда человек останавливает ход или пишет
    уточнение. Без него ход идёт до конца, как в тестах.
    """
    # Импорт здесь, а не в начале файла: граф сам импортирует этот модуль.
    from .turn_graph import stream_turn

    client = OpenAI(api_key=llm.api_key, base_url=llm.base_url, **openai_client_kwargs())
    enabled = [source for source in sources if source.enabled]
    yield from stream_turn(
        client,
        llm,
        messages,
        enabled,
        agent_tools(enabled, mode, cutoff),
        mode,
        cutoff,
        control,
        debug,
    )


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
    # Оба списка — загруженные и нет — уже в описании. Незагруженную
    # модель агент не вызывает: просит пользователя нажать «Загрузить».
    tools.append(forecast.forecast_tool())
    waiting = forecast.unloaded_models()
    if waiting:
        tools.append(forecast.request_model_load_tool(waiting))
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


def request_model_load_call(call: dict, needs: list[dict]):
    """Записывает просьбу включить карточку. Саму модель не загружает: это кнопка пользователя."""
    try:
        arguments = json.loads(call.get("arguments") or "{}")
    except json.JSONDecodeError:
        arguments = {}
    model_id = str(arguments.get("model_id") or "").strip()
    why = str(arguments.get("why") or "").strip()
    yield {
        "kind": "call",
        "title": "Вызов request_model_load",
        "name": "request_model_load",
        "arguments": call.get("arguments") or "",
        "text": model_id or "Запрос загрузки",
    }
    cards = {card.id: card for card in forecast.list_models()}
    card = cards.get(model_id)
    if card is None:
        content = json.dumps(
            {"error": f"Модели {model_id or 'без id'} нет в списке."},
            ensure_ascii=False,
        )
        yield {"kind": "result", "title": "Модель не найдена", "content": content}
        return content
    if card.loaded:
        content = json.dumps(
            {
                "error": (
                    f"Модель «{card.title}» уже загружена. "
                    "Вызывай forecast_price, а не request_model_load."
                )
            },
            ensure_ascii=False,
        )
        yield {"kind": "result", "title": "Модель уже загружена", "content": content}
        return content
    item = {
        "kind": "model",
        "what": f"{card.id} — {card.title}",
        "why": why or "Нужна для запрошенного сценария цены.",
    }
    needs.append(item)
    content = json.dumps(
        {
            "recorded": True,
            "model_id": card.id,
            "title": card.title,
            "message": (
                f"Модель «{card.title}» не загружена. "
                "В ответе попроси открыть вкладку «Модели» и нажать «Загрузить» у этой карточки. "
                "Цифр прогноза нет, путь цены не выдумывай."
            ),
        },
        ensure_ascii=False,
    )
    yield {"kind": "result", "title": "Запрос загрузки записан", "content": content}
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
    document_searches: int = 0,
    chart_allowed: bool = True,
):
    """Выполняет один вызов и отдаёт шаги хода работы. Возвращает JSON для модели."""
    name = call["name"]
    if name == "search_documents":
        return (yield from document_tool(call, cutoff=cutoff, done=document_searches))
    if name == "forecast_price":
        return (yield from forecast_call(call, cutoff=cutoff))
    if name == "read_series":
        return (yield from series_call(call, cutoff=cutoff))
    if name == "draw_chart":
        return (yield from chart_call(call, charts_drawn, cutoff=cutoff, asked=chart_allowed))
    if name == "fetch_dataset" and cutoff is not None:
        return (yield from fetch_dataset_call(call, cutoff, fetches))
    if name == "request_model_load":
        # Пустой список значит «запросов ещё нет». Подмена новым списком
        # оставила бы просьбу загрузить модель только в копии.
        if needs is None:
            needs = []
        return (yield from request_model_load_call(call, needs))
    if name == "request_resource" and cutoff is not None:
        # Пустой список значит «запросов ещё нет». `needs or []` подменял его
        # новым, запись оставалась в копии, и блок «Агенту не хватает» был пуст.
        if needs is None:
            needs = []
        return (yield from request_resource_call(call, needs))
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


def document_tool(call: dict, cutoff: date | None = None, done: int = 0):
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
    # Третий поиск за ответ в базу не идёт: двух фрагментов уже достаточно,
    # чтобы ответить или честно сказать, что цифры в них нет.
    if done >= MAX_DOCUMENT_SEARCHES:
        content = DOCUMENT_SEARCH_LIMIT
        yield {
            "kind": "result",
            "title": "Фрагменты не искались: лимит",
            "content": content,
        }
        return content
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


# Текст, которым клиент OpenAI заменяет настоящую причину. Она лежит в `__cause__`.
_GENERIC_MODEL_ERRORS = {
    "connection error",
    "connection error.",
    "request timed out",
    "request timed out.",
}

# Английская фраза уже сказана русской. Второй раз её в чат не кладём.
_COVERED_CAUSES = {
    "connection refused": "соединение отклонено",
    "nodename nor servname provided, or not known": "имя сервера не нашлось",
    "name or service not known": "имя сервера не нашлось",
    "temporary failure in name resolution": "имя сервера не нашлось",
    "network is unreachable": "сеть недоступна",
    "no route to host": "сеть недоступна",
    "connection reset by peer": "соединение оборвалось",
    "connection aborted": "соединение оборвалось",
    "request timed out": "истекло время ожидания",
    "the read operation timed out": "истекло время ожидания",
    "timed out": "истекло время ожидания",
    "all connection attempts failed": "сеть не ответила",
    "can't assign requested address": "локальной машине не хватило сетевого адреса",
}


def explain_model_error(exc: BaseException, llm: LLM | None = None) -> str:
    """Объясняет сбой запроса к модели: куда ходили и что случилось.

    У клиента обрыв сети называется «Connection error.» По этой фразе не
    отличить таймаут от отказа DNS. Причина берётся из цепочки исключения.
    Ключ в текст не попадает.
    """
    chain = _exception_chain(exc)
    host = _request_host(chain) or _url_host(llm.base_url if llm else "")
    model = (llm.model or llm.label) if llm else ""
    key_env = llm.key_env if llm and llm.key_env else API_KEY_ENV
    status = _status_code(chain)
    hint = "" if status else _failure_hint(chain)
    detail = _cause_detail(chain, llm.api_key if llm else "")
    if _detail_already_said(detail, hint, status):
        detail = ""
    parts = [_failure_lead(model, host, status, hint)]
    if detail:
        parts.append(f"Подробнее: {detail}")
    parts.append(_failure_advice(status, hint, key_env))
    return "\n\n".join(parts)


def _exception_chain(exc: BaseException) -> list[BaseException]:
    """Само исключение, причина и вложенные группы. По кругу не ходим."""
    chain: list[BaseException] = []
    seen: set[int] = set()

    def walk(current: BaseException | None) -> None:
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            chain.append(current)
            nested = getattr(current, "exceptions", None)
            if isinstance(nested, tuple):
                for item in nested:
                    if isinstance(item, BaseException):
                        walk(item)
            nxt = current.__cause__
            if nxt is None and not current.__suppress_context__:
                nxt = current.__context__
            current = nxt

    walk(exc)
    return chain


def _request_host(chain: list[BaseException]) -> str:
    for exc in chain:
        request = getattr(exc, "request", None)
        url = getattr(request, "url", None)
        if url is None:
            continue
        host = getattr(url, "host", None)
        if host:
            return str(host)
        if isinstance(url, str):
            found = _url_host(url)
            if found:
                return found
    return ""


def _url_host(url: str) -> str:
    if not url:
        return ""
    parsed = urlsplit(url if "://" in url else f"https://{url}")
    return parsed.hostname or ""


def _status_code(chain: list[BaseException]) -> int | None:
    for exc in chain:
        code = getattr(exc, "status_code", None)
        if isinstance(code, int):
            return code
        response = getattr(exc, "response", None)
        code = getattr(response, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _failure_hint(chain: list[BaseException]) -> str:
    blob = " ".join(f"{type(item).__name__} {item}" for item in chain).lower()
    if "timeout" in blob or "timed out" in blob:
        return "истекло время ожидания"
    if "certificate" in blob or "ssl" in blob or "tls" in blob:
        return "ошибка сертификата"
    if any(
        piece in blob
        for piece in (
            "name or service not known",
            "nodename nor servname",
            "name resolution",
            "getaddrinfo",
            "temporary failure in name",
        )
    ):
        return "имя сервера не нашлось"
    if "connection refused" in blob:
        return "соединение отклонено"
    if "network is unreachable" in blob or "no route to host" in blob:
        return "сеть недоступна"
    if "can't assign requested address" in blob or "eaddrnotavail" in blob:
        return "локальной машине не хватило сетевого адреса"
    if "proxy" in blob:
        return "ошибка прокси"
    if any(
        piece in blob
        for piece in (
            "connection reset",
            "connection aborted",
            "remoteprotocol",
            "server disconnected",
        )
    ):
        return "соединение оборвалось"
    return "сеть не ответила"


def _cause_detail(chain: list[BaseException], secret: str) -> str:
    """Самая глубокая фраза, в которой ещё есть смысл. Общую отписку пропускаем."""
    for exc in reversed(chain):
        text = _scrub_secret(" ".join(str(exc).split()), secret).replace("`", "'")
        if text.lower().strip() in _GENERIC_MODEL_ERRORS:
            continue
        if len(re.sub(r"[^0-9A-Za-zА-Яа-яЁё]", "", text)) < 3:
            continue
        if len(text) > 240:
            text = text[:240].rstrip() + "…"
        return text
    return ""


def _scrub_secret(text: str, secret: str) -> str:
    if secret and len(secret) >= 8:
        text = text.replace(secret, "…")
    # Пароль прокси в тексте ошибки не нужен: адрес уже есть в совете проверить LLM_PROXY.
    proxy_url = proxy()
    if proxy_url and len(proxy_url) >= 8:
        text = text.replace(proxy_url, "…")
        password = urlsplit(proxy_url).password
        if password and len(password) >= 4:
            text = text.replace(password, "…")
    text = re.sub(r"sk-[A-Za-z0-9_\-]{6,}", "…", text)
    text = re.sub(r"(?i)\b(bearer|api[_-]?key)\s*[:=]\s*\S+", r"\1 …", text)
    return text


def _detail_already_said(detail: str, hint: str, status: int | None) -> bool:
    if not detail:
        return True
    folded = re.sub(r"\[errno \d+\]\s*", "", detail.lower()).strip().rstrip(".")
    if status and folded in {f"error code: {status}", str(status), f"http {status}"}:
        return True
    return _COVERED_CAUSES.get(folded) == hint


def _failure_lead(model: str, host: str, status: int | None, hint: str) -> str:
    name = _mark(model, host)
    if status == 401:
        return "API отклонил ключ" + _for(name, model, " для модели", " для адреса")
    if status == 403:
        return "API запретил запрос" + _for(name, model, " к модели", " к адресу")
    if status == 404:
        return "Адрес или модель не найдены" + _for(name, model, ": модель", ": адрес")
    if status == 429:
        return "Слишком много запросов" + _for(name, model, " к модели", " к адресу")
    if status and status >= 500:
        return f"Сервер ответил ошибкой {status}" + _for(
            name, model, " на запрос модели", " на запрос к адресу"
        )
    if status:
        return f"API ответил ошибкой {status}" + _for(
            name, model, " на запрос модели", " на запрос к адресу"
        )
    if hint == "истекло время ожидания":
        return _timeout_lead(model, host)
    if name and model:
        return f"Не удалось соединиться с моделью {name}: {hint}."
    if name:
        return f"Не удалось соединиться с адресом {name}: {hint}."
    return f"Не удалось соединиться с API модели: {hint}."


def _mark(model: str, host: str) -> str:
    if model and host:
        return f"`{model}` (`{host}`)"
    if model:
        return f"`{model}`"
    if host:
        return f"`{host}`"
    return ""


def _for(name: str, model: str, with_model: str, host_only: str) -> str:
    if not name:
        return "."
    prefix = with_model if model else host_only
    return f"{prefix} {name}."


def _timeout_lead(model: str, host: str) -> str:
    if model and host:
        return f"Модель `{model}` (`{host}`) не ответила вовремя."
    if model:
        return f"Модель `{model}` не ответила вовремя."
    if host:
        return f"Адрес `{host}` не ответил вовремя."
    return "Модель не ответила вовремя."


def _failure_advice(status: int | None, hint: str, key_env: str) -> str:
    if status == 401:
        return f"Проверьте `{key_env}` в .env."
    if status == 403:
        return "У ключа нет права на этот запрос. Проверьте права ключа у провайдера."
    if status == 404:
        return "Проверьте id модели в `LLMS` и `LLM_BASE_URL`."
    if status == 429:
        return "Подождите и повторите запрос."
    if status and status >= 500:
        return "Это ответ сервера. Повторите запрос позже."
    if status:
        return "Это ответ сервера на сам запрос."
    if hint == "имя сервера не нашлось":
        return "Проверьте `LLM_BASE_URL`: такое имя не находится."
    if hint == "ошибка сертификата":
        return "Проверьте `LLM_BASE_URL`: нужен https того хоста, который указан у провайдера."
    if hint == "истекло время ожидания":
        return "Повторите запрос. Если обрыв случается сразу, проверьте доступ к `LLM_BASE_URL`."
    if hint == "ошибка прокси":
        return "Проверьте `LLM_PROXY` в .env: адрес вида http://host:port. Пустое значение — прямое соединение."
    return "Запрос до сервера не дошёл. Проверьте `LLM_BASE_URL` и доступ в сеть."


def stream_round(
    client: OpenAI,
    llm: LLM,
    messages: list[dict],
    tools: list[dict] | None,
    control: TurnControl | None = None,
):
    """Один запрос к модели.

    Текст ответа и куски рассуждения отдаются сразу. Вызов функции приходит
    частями (имя, потом аргументы по нескольку символов), поэтому склеиваем
    их по `index`. Если модель написала вызов тегами DSML прямо в текст,
    теги в чат не попадают: из них собирается такой же вызов.

    Возвращает вызовы, полное рассуждение и текст ответа.
    Рассуждение нужно вернуть API вместе с вызовом, если модель всё же
    прислала его: иначе следующий запрос с инструментами она отклонит.

    Остановка закрывает поток: иначе хвост ответа всё равно придётся дочитать.
    Недописанный вызов функции наружу не отдаём — его нельзя исполнять.
    """
    if control is not None:
        control.checkpoint()
    options = {"tools": tools} if tools else {}
    stream = create_completion(
        client,
        model=llm.model,
        messages=messages,
        stream=True,
        **options,
    )
    if control is not None:
        control.bind_stream(stream)
    calls: dict[int, dict] = {}
    reasoning = ""
    prose = ""
    leaked = tool_markup.Stream()
    try:
        for chunk in stream:
            if control is not None:
                control.checkpoint()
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
    except TurnInterrupted:
        raise
    except Exception:
        if control is not None and control.stopped:
            raise TurnInterrupted(control.clarification) from None
        raise
    finally:
        if control is not None:
            control.bind_stream(None)
        close = getattr(stream, "close", None)
        if close is not None:
            try:
                close()
            except Exception:
                pass
    if control is not None:
        control.checkpoint()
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
            text += "\n\n" + error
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
        return None, "", explain_model_error(exc, llm)
    fits, comments = parse_review(raw)
    if fits is None and raw.strip():
        return None, "", "ответ проверки не разобран"
    return fits, comments, ""


def revise_request(comments: str, numbers: str = "") -> str:
    blocks = []
    if comments:
        blocks.append(
            "Проверка: текст не отвечает на запрос пользователя.\n"
            f"Замечания: {comments}"
        )
    if numbers:
        blocks.append("Проверка цифр:\n" + numbers)
    if not blocks:
        blocks.append("Проверка: текст нужно поправить.")
    blocks.append(
        "Перепиши ответ так, чтобы замечания были закрыты. "
        "Голое число не удаляй и не заменяй на «точной цифры нет»: поставь тег. "
        "Год в названии — тег даты только вокруг года: WEO-<date>2025</date>. "
        "Месяц и день — тот же тег, внутри только календарь. "
        "Цифра из материала этого хода — тег fact, расчёт из уже указанных чисел — тег calc, "
        "номер пункта — тег item. "
        "Если замечание про число пунктов, убери лишние и не добавляй новые. "
        "Уже названный источник цифры не удаляй. "
        "Оговорку, что конец сохранённого ряда — не сегодняшняя котировка, не удаляй. "
        "Формулу расчёта не удаляй. "
        + claims.CONTRACT
        + " Функции недоступны: не вызывай их и не пиши служебную разметку. "
        "Опирайся только на уже полученные материалы и на диалог. "
        "Уже написанное число оставь и закрой тегом. Новых чисел не добавляй. "
        "Если запрошенного факта нет, так и напиши."
    )
    return "\n\n".join(blocks)


# «График не строй» содержит слово «график», но это запрет, а не просьба.
# Сначала отказ, потом положительные формулировки из промпта.
_CHART_REFUSAL = re.compile(r"график\w*\s+не|не\s+(?:строй|рисуй|нужен)|без\s+график", re.IGNORECASE)
_CHART_ASK = re.compile(r"график|диаграмм|нарисуй|chart|plot|динамик", re.IGNORECASE)


def chart_requested(text: str) -> bool:
    """Просьба показать график. «Сравни путь» и «график не строй» сюда не входят."""
    if _CHART_REFUSAL.search(text or ""):
        return False
    return _CHART_ASK.search(text or "") is not None


def latest_user_text(messages: list) -> str:
    """Последняя реплика пользователя. По ней решаем, просили ли график."""
    for message in reversed(messages or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content") or ""
        if isinstance(content, str) and content.strip():
            return content
    return ""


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


def chart_call(call: dict, drawn: int, cutoff: date | None = None, asked: bool = True):
    # Отказ до чтения CSV: сравнение моделей не должно открывать файл ради графика,
    # которого не просили. Лимит нарисованных графиков такой вызов не тратит.
    if not asked:
        yield {
            "kind": "call",
            "title": "Вызов draw_chart",
            "name": "draw_chart",
            "arguments": call.get("arguments") or "",
            "text": "График не просили",
        }
        content = CHART_NOT_ASKED
        yield {
            "kind": "result",
            "title": "График не построен: его не просили",
            "content": content,
        }
        return content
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
