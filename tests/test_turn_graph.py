"""Переходы хода ответа. Сам ответ гоняется в test_agent, здесь — развилки графа."""

from langgraph.graph import END

from backend import turn_graph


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
    assert ("revise", "__end__") in edges
    assert ("revise", "open_round") not in edges
    assert turn_graph.TURN.checkpointer is None
