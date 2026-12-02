"""Ход одного ответа как граф LangGraph.

Цикл в `reply` прятал правила в `continue` и `return`: три раунда с
функциями, просьба ответить текстом, один повтор, если вызов попал в
текст, и одна проверка черновика. Здесь каждое правило — переход.

Узел не рисует экран и не ходит в сеть сам. Модель и функции остаются
в `agent.py`, сторож отсечки — в `cutoff_gate.py`. Узел пишет в поток
графа те же события, которые раньше отдавал генератор: строку текста,
`ReasoningChunk` и шаг хода работы. `reply` этот поток только прокидывает.

Граф собирается один раз. Клиент, список функций и отсечка — контекст
запуска, а не состояние диалога: их не надо копить между узлами.
Чекпоинтер не подключаем. Сессию пишет экран в `data/sessions.json`,
а модели `trace` не отправляется.
"""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from openai import OpenAI
from typing_extensions import TypedDict

from . import cutoff_gate, documents, tool_markup
from .agent import (
    MAX_TOOL_ROUNDS,
    REPORT_REQUEST,
    REPORT_RETRY,
    LLM,
    _chart_was_shown,
    chart_requested,
    latest_user_text,
    review_answer,
    review_trace,
    revise_request,
    run_tool,
    stream_round,
    tool_call_message,
)


@dataclass(frozen=True)
class TurnContext:
    """Зависимости одного хода. В состояние диалога они не входят."""

    client: OpenAI
    llm: LLM
    tools: list
    enabled: list
    mode: str
    cutoff: date | None


class TurnState(TypedDict, total=False):
    """То, что переходит от узла к узлу.

    `messages` — запрос к API. `parts` — текст, который уже увидел чат:
    проверка читает его целиком, а не последний кусок. Счётчики держат
    те же потолки, что раньше держал цикл.
    """

    messages: list
    round_number: int
    searches: int
    document_searches: int
    fetches: int
    charts_drawn: int
    needs: list
    retried: bool
    parts: list
    calls: list
    prose: str
    reasoning: str
    tools_on: bool
    fits: bool | None


def relay(generator, writer):
    """Забирает события генератора и пишет их в поток графа.

    Узел графа — обычная функция, а `stream_round` и `run_tool` остаются
    генераторами: так экран получает токены по мере генерации, а не один
    раз в конце узла. `return` генератора приходит как значение
    `StopIteration`.
    """
    while True:
        try:
            event = next(generator)
        except StopIteration as stop:
            return stop.value
        writer(event)


def emit_needs(state: TurnState, writer) -> None:
    needs = state.get("needs") or []
    if needs:
        writer({"kind": "needs", "items": needs})


def open_round(state: TurnState, runtime: Runtime[TurnContext]) -> dict:
    """На последнем раунде функции выключаются до запроса к модели.

    Просьба ответить стоит в истории запроса, а не только в комментарии:
    без неё модель пишет вызов своими тегами прямо в текст.
    """
    if state["round_number"] != MAX_TOOL_ROUNDS or not runtime.context.tools:
        return {}
    runtime.stream_writer(
        {
            "kind": "note",
            "title": "Лимит раундов с функциями",
            "text": (
                f"Лимит раундов с функциями — {MAX_TOOL_ROUNDS}. "
                "Функции отключены, модель отвечает по уже полученному."
            ),
        }
    )
    messages = list(state["messages"])
    messages.append({"role": "user", "content": REPORT_REQUEST})
    return {"messages": messages}


def model(state: TurnState, runtime: Runtime[TurnContext]) -> dict:
    """Один запрос к модели. Текст и рассуждение уходят в чат сразу."""
    ctx = runtime.context
    round_tools = ctx.tools if state["round_number"] < MAX_TOOL_ROUNDS else None
    calls, reasoning, prose = relay(
        stream_round(ctx.client, ctx.llm, state["messages"], round_tools),
        runtime.stream_writer,
    )
    parts = list(state["parts"])
    if prose.strip():
        parts.append(prose)
    return {
        "calls": calls,
        "reasoning": reasoning,
        "prose": prose,
        "parts": parts,
        "tools_on": bool(round_tools),
    }


def after_model(state: TurnState) -> Literal["tools", "retry", "review"]:
    """Вызовы при включённых функциях исполняются.

    Вызов, пришедший текстом, когда функции уже выключены, один раз просит
    нормальный ответ. Иначе текст идёт на проверку, даже если рядом с ним
    осталась служебная разметка.
    """
    calls = state.get("calls") or []
    prose = (state.get("prose") or "").strip()
    if calls and state.get("tools_on"):
        return "tools"
    if calls and not prose and not state.get("retried"):
        return "retry"
    return "review"


def tools(state: TurnState, runtime: Runtime[TurnContext]) -> dict:
    """Исполняет вызовы этого раунда и возвращается к следующему.

    Ответ нужен на каждый вызов, иначе API отклонит следующий запрос.
    Сторож отсечки смотрит JSON до того, как он станет сообщением `tool`.
    Счётчик графика смотрит ответ функции до сторожа: лимит считается по
    уже нарисованному, а не по тому, что сторож мог выкинуть.
    """
    ctx = runtime.context
    writer = runtime.stream_writer
    messages = list(state["messages"])
    messages.append(tool_call_message(state["calls"], state.get("reasoning") or ""))
    searches = state["searches"]
    document_searches = state.get("document_searches", 0)
    fetches = state["fetches"]
    charts_drawn = state["charts_drawn"]
    # Функция дописывает запрос в этот список, и узел возвращает его в состояние.
    needs = list(state["needs"])
    chart_allowed = chart_requested(latest_user_text(state["messages"]))
    for call in state["calls"]:
        tool_name = call.get("name") or "search_news"
        content = relay(
            run_tool(
                call,
                ctx.enabled,
                ctx.mode,
                searches,
                charts_drawn,
                cutoff=ctx.cutoff,
                fetches=fetches,
                needs=needs,
                document_searches=document_searches,
                chart_allowed=chart_allowed,
            ),
            writer,
        )
        if tool_name == "search_news":
            searches += 1
        if tool_name == "search_documents":
            document_searches += 1
        if tool_name == "fetch_dataset" and ctx.cutoff is not None:
            fetches += 1
        if tool_name == "draw_chart" and _chart_was_shown(content):
            charts_drawn += 1
        gate = cutoff_gate.admit(
            tool_name,
            content,
            ctx.cutoff,
            published_by_doc=documents.published_map(),
        )
        if gate.trace:
            writer(gate.trace)
        messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": gate.content}
        )
    return {
        "messages": messages,
        "searches": searches,
        "document_searches": document_searches,
        "fetches": fetches,
        "charts_drawn": charts_drawn,
        "needs": needs,
        "round_number": state["round_number"] + 1,
    }


def retry(state: TurnState, runtime: Runtime[TurnContext]) -> dict:
    """Один повтор без функций. Поиск заново не запускаем: не хватает текста."""
    ctx = runtime.context
    writer = runtime.stream_writer
    writer(
        {
            "kind": "note",
            "title": "В текст попал вызов функции",
            "text": "Модель написала служебный вызов вместо ответа. Прошу ответить по уже найденному.",
        }
    )
    messages = list(state["messages"])
    messages.append({"role": "user", "content": REPORT_RETRY})
    _, _, prose = relay(stream_round(ctx.client, ctx.llm, messages, None), writer)
    if not prose.strip():
        writer(tool_markup.LEAKED_NOTE)
        return {"messages": messages, "prose": prose, "retried": True}
    parts = list(state["parts"])
    parts.append(prose)
    return {"messages": messages, "prose": prose, "parts": parts, "retried": True}


def after_retry(state: TurnState) -> Literal["review", "__end__"]:
    """Пустой повтор заканчивает ход. Второго повтора нет."""
    if (state.get("prose") or "").strip():
        return "review"
    return END


def review(state: TurnState, runtime: Runtime[TurnContext]) -> dict:
    """Один вопрос: закрывает ли черновик запрос. Сомнение остаётся «да»."""
    ctx = runtime.context
    writer = runtime.stream_writer
    draft = "".join(state["parts"]).strip()
    if not draft:
        emit_needs(state, writer)
        return {"fits": None}
    fits, comments, error = review_answer(ctx.client, ctx.llm, state["messages"], draft)
    step = review_trace(fits, comments, error)
    if fits is False:
        step["draft"] = draft
    writer(step)
    if fits is not False:
        emit_needs(state, writer)
        return {"fits": fits}
    writer({"kind": "reset_answer"})
    messages = list(state["messages"])
    messages.append({"role": "assistant", "content": draft})
    messages.append({"role": "user", "content": revise_request(comments)})
    return {"fits": False, "messages": messages}


def after_review(state: TurnState) -> Literal["revise", "__end__"]:
    """Доработка только когда проверка явно сказала «нет». Второго круга нет."""
    if state.get("fits") is False:
        return "revise"
    return END


def revise(state: TurnState, runtime: Runtime[TurnContext]) -> dict:
    """Переписывает черновик без функций. Пустой текст не подменяет его."""
    ctx = runtime.context
    writer = runtime.stream_writer
    _, _, revised = relay(stream_round(ctx.client, ctx.llm, state["messages"], None), writer)
    if not revised.strip():
        writer(
            {
                "kind": "note",
                "title": "Доработка пустая",
                "text": "Повторный текст не получился. Показан черновик.",
            }
        )
        writer("".join(state["parts"]).strip())
    emit_needs(state, writer)
    return {}


def build_turn_graph():
    """Собирает граф хода. Чекпоинтер не передаём: сессия живёт отдельно."""
    graph = StateGraph(TurnState, context_schema=TurnContext)
    graph.add_node("open_round", open_round)
    graph.add_node("model", model)
    graph.add_node("tools", tools)
    graph.add_node("retry", retry)
    graph.add_node("review", review)
    graph.add_node("revise", revise)
    graph.add_edge(START, "open_round")
    graph.add_edge("open_round", "model")
    graph.add_conditional_edges(
        "model",
        after_model,
        {"tools": "tools", "retry": "retry", "review": "review"},
    )
    graph.add_edge("tools", "open_round")
    graph.add_conditional_edges("retry", after_retry, {"review": "review", END: END})
    graph.add_conditional_edges("review", after_review, {"revise": "revise", END: END})
    graph.add_edge("revise", END)
    return graph.compile()


TURN = build_turn_graph()


def stream_turn(
    client: OpenAI,
    llm: LLM,
    messages: list[dict],
    enabled: list,
    tools: list,
    mode: str,
    cutoff: date | None,
):
    """Запускает граф и отдаёт события экрану в том же виде, что раньше `reply`."""
    initial: TurnState = {
        "messages": list(messages),
        "round_number": 0,
        "searches": 0,
        "document_searches": 0,
        "fetches": 0,
        "charts_drawn": 0,
        "needs": [],
        "retried": False,
        "parts": [],
        "calls": [],
        "prose": "",
        "reasoning": "",
        "tools_on": False,
        "fits": None,
    }
    turn = TurnContext(
        client=client,
        llm=llm,
        tools=tools,
        enabled=enabled,
        mode=mode,
        cutoff=cutoff,
    )
    # Узлы синхронные. На Python 3.10 поток custom приходит аргументом
    # runtime, а не через contextvar: в async на этой версии он теряется.
    for event in TURN.stream(initial, context=turn, stream_mode="custom"):
        yield event
