"""Ход одного ответа как граф LangGraph.

Цикл в `reply` прятал правила в `continue` и `return`: три раунда с
функциями, просьба ответить текстом, один повтор, если вызов попал в
текст, и проверка черновика. Здесь каждое правило — переход. Число без
источника в обычном режиме возвращается агенту, не больше трёх попыток.
В отладке такой текст принимается сразу: экран красит цифру.

Узел не рисует экран и не ходит в сеть сам. Модель и функции остаются
в `agent.py`, сторож отсечки — в `cutoff_gate.py`. Узел пишет в поток
графа те же события, которые раньше отдавал генератор: строку текста,
`ReasoningChunk` и шаг хода работы. `reply` этот поток только прокидывает.

Граф собирается один раз. Клиент, список функций и отсечка — контекст
запуска, а не состояние диалога: их не надо копить между узлами.
Чекпоинтер не подключаем. Сессию пишет экран в `data/sessions.json`,
а модели `trace` не отправляется.

Остановка и уточнение — тот же контекст (`TurnControl`), не поле состояния.
Узел смотрит флаг в начале и между событиями. Уже ушедший в сеть поиск
или проверка черновика дочитываются: оборвать их посередине нельзя.
"""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from openai import OpenAI
from typing_extensions import TypedDict

from . import claims, cutoff_gate, tool_markup
from .agent import (
    MAX_TOOL_ROUNDS,
    REPORT_REQUEST,
    REPORT_RETRY,
    LLM,
    TurnControl,
    _chart_was_shown,
    chart_requested,
    find_interrupt,
    interrupt_note,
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
    control: TurnControl | None = None
    debug: bool = False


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
    needs_revise: bool
    number_tries: int


# Сколько текстов с неподтверждёнными числами можно показать агенту.
# Первая попытка — черновик, дальше доработка без функций.
MAX_NUMBER_TRIES = 3


def guard(runtime: Runtime[TurnContext]) -> None:
    """Обрывает узел, если человек уже остановил ход или прислал уточнение."""
    control = runtime.context.control
    if control is not None:
        control.checkpoint()


def relay(generator, writer, control: TurnControl | None = None):
    """Забирает события генератора и пишет их в поток графа.

    Узел графа — обычная функция, а `stream_round` и `run_tool` остаются
    генераторами: так экран получает токены по мере генерации, а не один
    раз в конце узла. `return` генератора приходит как значение
    `StopIteration`.

    Флаг проверяется после уже полученного события: кусок, который модель
    успела прислать, в чат попадает. Следующий кусок — нет.
    """
    while True:
        try:
            event = next(generator)
        except StopIteration as stop:
            return stop.value
        writer(event)
        if control is not None:
            control.checkpoint()


def emit_needs(state: TurnState, writer) -> None:
    needs = state.get("needs") or []
    if needs:
        writer({"kind": "needs", "items": needs})


def open_round(state: TurnState, runtime: Runtime[TurnContext]) -> dict:
    """На последнем раунде функции выключаются до запроса к модели.

    Просьба ответить стоит в истории запроса, а не только в комментарии:
    без неё модель пишет вызов своими тегами прямо в текст.
    """
    guard(runtime)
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
    guard(runtime)
    ctx = runtime.context
    round_tools = ctx.tools if state["round_number"] < MAX_TOOL_ROUNDS else None
    calls, reasoning, prose = relay(
        stream_round(ctx.client, ctx.llm, state["messages"], round_tools, ctx.control),
        runtime.stream_writer,
        ctx.control,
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
    guard(runtime)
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
        # Флаг перед каждым вызовом: остановка успевает встать между ними.
        guard(runtime)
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
            ctx.control,
        )
        if tool_name == "search_news":
            searches += 1
        if tool_name == "search_documents":
            document_searches += 1
        if tool_name == "fetch_dataset" and ctx.cutoff is not None:
            fetches += 1
        if tool_name == "draw_chart" and _chart_was_shown(content):
            charts_drawn += 1
        gate = cutoff_gate.admit(tool_name, content, ctx.cutoff)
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
    guard(runtime)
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
    _, _, prose = relay(
        stream_round(ctx.client, ctx.llm, messages, None, ctx.control),
        writer,
        ctx.control,
    )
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


def numbers_rejected(checked: claims.Audit, tries: int, debug: bool) -> bool:
    """Обычный режим не принимает голые цифры, пока попытка не последняя.

    В отладке цифра остаётся в ответе: экран красит её, повтор не запускается.
    """
    return not debug and not checked.ok and tries < MAX_NUMBER_TRIES


def _audit(state: TurnState, text: str) -> claims.Audit:
    return claims.audit(
        text,
        messages=state["messages"],
        user_text=claims.question_of(state["messages"]),
    )


def _rejection_note(tries: int, checked: claims.Audit) -> dict:
    reason = claims.notes(checked) or "Числа не подтверждены источниками."
    return {
        "kind": "note",
        "title": "Ответ не принят",
        "text": (
            f"Попытка {tries} из {MAX_NUMBER_TRIES}. "
            "Ответ возвращён агенту: числа не подтверждены источниками.\n\n"
            + reason
        ),
    }


def _accept_numbers(writer, checked: claims.Audit, tries: int, debug: bool) -> None:
    """После лимита текст остаётся. Экран покрасит то, что проверка не приняла."""
    if debug or checked.ok or tries < MAX_NUMBER_TRIES:
        return
    writer(
        {
            "kind": "note",
            "title": "Лимит попыток",
            "text": (
                f"Попытки исчерпаны ({MAX_NUMBER_TRIES} из {MAX_NUMBER_TRIES}). "
                "Ответ принят. Числа без источника выделены в тексте."
            ),
        }
    )


def _return_draft(state: TurnState, draft: str, comments: str, numbers: str) -> list:
    messages = list(state["messages"])
    messages.append({"role": "assistant", "content": draft})
    messages.append({"role": "user", "content": revise_request(comments, numbers)})
    return messages


def review(state: TurnState, runtime: Runtime[TurnContext]) -> dict:
    """Закрыт ли запрос и сходятся ли числа.

    Мимо запроса — одна доработка. Голые цифры в обычном режиме не
    принимаются: причина уходит агенту, пока не кончатся три попытки.
    """
    guard(runtime)
    ctx = runtime.context
    writer = runtime.stream_writer
    draft = "".join(state["parts"]).strip()
    if not draft:
        emit_needs(state, writer)
        return {"fits": None, "number_tries": 0}
    fits, comments, error = review_answer(ctx.client, ctx.llm, state["messages"], draft)
    step = review_trace(fits, comments, error)
    if fits is False:
        step["draft"] = draft
    writer(step)
    checked = _audit(state, draft)
    writer(claims.as_step(checked, draft))
    # Проверка — один долгий запрос без потока. Если за это время пришла
    # остановка, замечание в ходе остаётся, а доработка уже не начинается.
    guard(runtime)
    tries = 1
    reject_numbers = numbers_rejected(checked, tries, ctx.debug)
    if reject_numbers or fits is False:
        if reject_numbers:
            writer(_rejection_note(tries, checked))
        writer({"kind": "reset_answer"})
        return {
            "fits": fits,
            "needs_revise": True,
            "number_tries": tries,
            "messages": _return_draft(
                state,
                draft,
                comments if fits is False else "",
                claims.notes(checked) if not checked.ok else "",
            ),
        }
    _accept_numbers(writer, checked, tries, ctx.debug)
    emit_needs(state, writer)
    return {"fits": fits, "needs_revise": False, "number_tries": tries}


def after_review(state: TurnState) -> Literal["revise", "__end__"]:
    """Доработка, когда текст мимо запроса или число не подтверждено."""
    if state.get("needs_revise") or state.get("fits") is False:
        return "revise"
    return END


def revise(state: TurnState, runtime: Runtime[TurnContext]) -> dict:
    """Переписывает черновик без функций. Пустой текст не подменяет его.

    После доработки числа проверяются снова. В обычном режиме следующая
    попытка идёт, пока цифры не сойдутся или не кончится лимит. Что не
    сошлось на последней попытке, остаётся в тексте: экран красит его.
    """
    guard(runtime)
    ctx = runtime.context
    writer = runtime.stream_writer
    _, _, revised = relay(
        stream_round(ctx.client, ctx.llm, state["messages"], None, ctx.control),
        writer,
        ctx.control,
    )
    tries = state.get("number_tries", 1) + 1
    if not revised.strip():
        writer(
            {
                "kind": "note",
                "title": "Доработка пустая",
                "text": "Повторный текст не получился. Показан черновик.",
            }
        )
        shown = "".join(state["parts"]).strip()
        if shown:
            writer(shown)
        checked = _audit(state, shown)
        writer(claims.as_step(checked, shown))
        _accept_numbers(writer, checked, tries, ctx.debug)
        emit_needs(state, writer)
        return {"needs_revise": False, "number_tries": tries}
    shown = revised.strip()
    checked = _audit(state, shown)
    writer(claims.as_step(checked, shown))
    if numbers_rejected(checked, tries, ctx.debug):
        writer(_rejection_note(tries, checked))
        writer({"kind": "reset_answer"})
        return {
            "needs_revise": True,
            "number_tries": tries,
            "parts": [shown],
            "prose": shown,
            "messages": _return_draft(state, shown, "", claims.notes(checked)),
        }
    _accept_numbers(writer, checked, tries, ctx.debug)
    emit_needs(state, writer)
    return {
        "needs_revise": False,
        "number_tries": tries,
        "parts": [shown],
        "prose": shown,
    }


def after_revise(state: TurnState) -> Literal["revise", "__end__"]:
    """Следующая попытка, пока числа не подтверждены и лимит не исчерпан."""
    if state.get("needs_revise"):
        return "revise"
    return END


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
    graph.add_conditional_edges("revise", after_revise, {"revise": "revise", END: END})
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
    control: TurnControl | None = None,
    debug: bool = False,
):
    """Запускает граф и отдаёт события экрану в том же виде, что раньше `reply`.

    Остановка не ошибка модели: вместо неё в поток кладётся заметка,
    и ход на этом заканчивается. Проверка и доработка после обрыва не идут.
    """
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
        "number_tries": 0,
    }
    turn = TurnContext(
        client=client,
        llm=llm,
        tools=tools,
        enabled=enabled,
        mode=mode,
        cutoff=cutoff,
        control=control,
        debug=debug,
    )
    # Узлы синхронные. На Python 3.10 поток custom приходит аргументом
    # runtime, а не через contextvar: в async на этой версии он теряется.
    try:
        for event in TURN.stream(initial, context=turn, stream_mode="custom"):
            yield event
    except Exception as exc:
        interrupted = find_interrupt(exc)
        if interrupted is None:
            raise
        yield interrupt_note(interrupted.clarification)
        return
    if control is not None and control.stopped:
        yield interrupt_note(control.clarification)
