"""Переходы хода ответа. Сам ответ гоняется в test_agent, здесь — развилки графа."""

from langgraph.graph import END

from backend import agent, turn_graph


def test_routers_send_tools_retry_and_one_review():
    """После модели граф идёт в функции, один повтор или проверку"""
    assert turn_graph.after_model(
        {"calls": [{}], "tools_on": True, "prose": "", "retried": False}
    ) == "tools"
    assert turn_graph.after_model(
        {"calls": [{}], "tools_on": False, "prose": "", "retried": False}
    ) == "retry"
    assert turn_graph.after_model(
        {"calls": [{}], "tools_on": False, "prose": "текст", "retried": False}
    ) == "review"
    assert turn_graph.after_model(
        {"calls": [], "tools_on": True, "prose": "текст", "retried": False}
    ) == "review"
    # Текст рядом с вызовом не отменяет функции: черновик копится, вызов исполняется.
    assert turn_graph.after_model(
        {"calls": [{}], "tools_on": True, "prose": "черновик", "retried": False}
    ) == "tools"
    # Повтор уже был. Второй раз в retry граф не сворачивает.
    assert turn_graph.after_model(
        {"calls": [{}], "tools_on": False, "prose": "", "retried": True}
    ) == "review"
    assert turn_graph.after_retry({"prose": ""}) == END
    assert turn_graph.after_retry({"prose": "ответ"}) == "review"
    assert turn_graph.after_review({"fits": False}) == "revise"
    assert turn_graph.after_review({"fits": True}) == END
    assert turn_graph.after_review({"fits": None}) == END
    assert turn_graph.after_revise({"needs_revise": True}) == "revise"
    assert turn_graph.after_revise({"needs_revise": False}) == END
    assert turn_graph.after_revise({}) == END
    bare = turn_graph.claims.audit("Цена 80.")
    assert turn_graph.numbers_rejected(bare, 1, False)
    assert turn_graph.numbers_rejected(bare, 2, False)
    assert not turn_graph.numbers_rejected(bare, turn_graph.MAX_NUMBER_TRIES, False)
    assert not turn_graph.numbers_rejected(bare, 1, True)
    assert not turn_graph.numbers_rejected(turn_graph.claims.audit("без цифр"), 1, False)


def test_compiled_graph_returns_tools_to_the_next_round():
    """Собранный граф возвращает функции к раунду и заканчивается доработкой"""
    drawn = turn_graph.TURN.get_graph()
    assert {"open_round", "model", "tools", "retry", "review", "revise"} <= set(drawn.nodes)
    edges = {(edge.source, edge.target) for edge in drawn.edges}
    assert ("__start__", "open_round") in edges
    assert ("open_round", "model") in edges
    assert ("tools", "open_round") in edges
    assert ("model", "tools") in edges
    assert ("model", "retry") in edges
    assert ("model", "review") in edges
    assert ("retry", "review") in edges
    assert ("retry", "__end__") in edges
    assert ("review", "revise") in edges
    assert ("review", "__end__") in edges
    assert ("revise", "revise") in edges
    assert ("revise", "__end__") in edges
    assert ("revise", "open_round") not in edges
    assert turn_graph.TURN.checkpointer is None


def _llm():
    return agent.LLM("тест", "https://example.invalid", "TEST_KEY", "secret", "test-model")


def _events(monkeypatch, control, stream_round, tools=None):
    monkeypatch.setattr(turn_graph, "stream_round", stream_round)

    def review_answer(*_args, **_kwargs):
        raise AssertionError("после остановки проверка не нужна")

    monkeypatch.setattr(turn_graph, "review_answer", review_answer)
    return list(
        turn_graph.stream_turn(
            None,
            _llm(),
            [{"role": "user", "content": "цена Brent"}],
            [],
            tools or [],
            "off",
            None,
            control,
        )
    )


def test_stop_after_the_first_words_skips_review(monkeypatch):
    """Остановка после первых слов не запускает проверку черновика"""
    control = agent.TurnControl()

    def stream_round(_client, _llm, _messages, _tools, control=None):
        yield "Черновик."
        if control is not None:
            control.stop()
            control.checkpoint()
        yield " хвост"
        return [], "", "Черновик."

    events = _events(monkeypatch, control, stream_round)
    assert events[0] == "Черновик."
    assert "хвост" not in events
    assert events[-1]["title"] == agent.STOP_TITLE
    assert events[-1]["kind"] == "note"


def test_clarification_stops_before_the_model(monkeypatch):
    """Уточнение до запроса к модели обрывает ход и попадает в заметку"""
    control = agent.TurnControl()
    control.clarify("только Brent за месяц")

    def stream_round(*_args, **_kwargs):
        raise AssertionError("модель не должна вызываться")

    events = _events(monkeypatch, control, stream_round)
    assert len(events) == 1
    assert events[0]["title"] == agent.CLARIFY_TITLE
    assert "Brent" in events[0]["text"]


def test_stop_before_the_second_tool(monkeypatch):
    """Остановка после первого вызова не запускает следующий"""
    control = agent.TurnControl()
    seen: list[str] = []

    def stream_round(_client, _llm, _messages, tools, control=None):
        if tools:
            return [
                {"id": "a", "name": "search_news", "arguments": "{}"},
                {"id": "b", "name": "search_news", "arguments": "{}"},
            ], "", ""
        yield "ответ"
        return [], "", "ответ"

    def run_tool(call, *_args, **_kwargs):
        seen.append(call["id"])
        yield {"kind": "result", "title": call["id"], "content": "{}"}
        if call["id"] == "a":
            control.stop()
        return "{}"

    monkeypatch.setattr(turn_graph, "run_tool", run_tool)
    events = _events(monkeypatch, control, stream_round, tools=[{"type": "function"}])
    assert seen == ["a"]
    assert any(isinstance(event, dict) and event.get("title") == "a" for event in events)
    assert not any(isinstance(event, dict) and event.get("title") == "b" for event in events)
    assert events[-1]["title"] == agent.STOP_TITLE
