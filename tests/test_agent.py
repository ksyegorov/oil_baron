"""Ход ответа на имитаторе провайдера. Сессии и промпт пишутся во временные файлы."""

import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from backend import agent, claims, forecast, news, tool_markup
from tests.conftest import drain
from tests.llm_imitator import Imitator

# Голый вызов в тексте. Функции к этому моменту уже выключены, поэтому он не выполняется.
LEAK = (
    '<｜DSML｜invoke name="search_news">'
    '<｜DSML｜parameter name="query" string="true">brent</｜DSML｜parameter>'
    "</｜DSML｜invoke>"
)


def play(monkeypatch, answers, messages, sources=(), mode="off", cutoff=None, debug=False):
    """Прогоняет один ответ. Провайдер — имитатор, не живой API."""
    imitator = Imitator(answers)
    imitator.install(monkeypatch, agent)
    events, _ = drain(
        agent.reply(
            llm(),
            list(messages),
            list(sources),
            mode,
            cutoff=cutoff,
            debug=debug,
        )
    )
    return imitator, events


def prose(events):
    return [event for event in events if isinstance(event, str)]


def steps(events, kind):
    return [event for event in events if isinstance(event, dict) and event.get("kind") == kind]


def tool_bodies(request):
    return [message["content"] for message in request["messages"] if message.get("role") == "tool"]


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "SESSIONS_PATH", tmp_path / "sessions.json")
    monkeypatch.setattr(agent, "PROMPT_PATH", tmp_path / "system_prompt.md")
    monkeypatch.setattr(agent, "BACKTEST_PROMPT_PATH", tmp_path / "backtest.md")
    return tmp_path


def llm():
    return agent.LLM("тест", "https://example.invalid", "TEST_KEY", "secret", "test-model", "2024-06")


def test_load_llms_reads_the_table(monkeypatch):
    """Список моделей читается из таблицы LLMS, ключ и адрес — из общих переменных"""
    monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example/")
    monkeypatch.setenv(
        "LLMS",
        "\n# комментарий\nбыстрая|model-a|2024-06\nвторая|model-b|\n",
    )
    models = agent.load_llms()
    assert models[0].label == "быстрая"
    assert models[0].model == "model-a"
    assert models[0].api_key == "secret"
    assert models[0].base_url == "https://api.example"
    assert models[0].key_env == "LLM_API_KEY"
    assert models[1].base_url == models[0].base_url
    assert models[1].api_key == "secret"
    assert agent.llm_cutoff_date(models[0]) == date(2024, 6, 30)
    monkeypatch.setenv("LLMS", "битая строка")
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        agent.load_llms()


def test_sessions_and_prompt_stay_in_the_temp_dir(desk):
    """Сессия и промпт пишутся во временный каталог"""
    agent.write_system_prompt("Ты аналитик.")
    assert agent.read_system_prompt() == "Ты аналитик."
    agent.write_system_prompt("Ты аналитик.")
    store = {"active_id": None, "sessions": []}
    first = agent.add_session(store)
    second = agent.add_session(store)
    assert agent.active_session(store)["id"] == second["id"]
    agent.delete_session(store, second["id"])
    assert agent.active_session(store)["id"] == first["id"]
    agent.write_store(store)
    assert agent.read_store()["sessions"][0]["id"] == first["id"]
    assert "2024-01-15" in agent.read_backtest_prompt(date(2024, 1, 15))


def test_request_strips_a_leaked_call_and_adds_the_cutoff(desk):
    """Из запроса убирается служебный вызов и добавляется отсечка"""
    (desk / "backtest.md").write_text("Сегодня {cutoff}.", encoding="utf-8")
    history = [
        {"role": "user", "content": "Цена?"},
        {"role": "assistant", "content": "Ответ <｜DSML｜invoke name=\"search_news\"></｜DSML｜invoke>", "trace": []},
    ]
    messages = agent.request_messages("Роль", history, cutoff=date(2024, 1, 15))
    assert messages[0]["content"].startswith("Роль")
    assert "2024-01-15" in messages[0]["content"]
    assert "trace" not in messages[2]
    assert "DSML" not in messages[2]["content"]


def test_revise_request_asks_to_tag_a_bare_number():
    """Доработка просит поставить тег, а не убрать голое число"""
    text = agent.revise_request("", "- 2025: число вне тега")
    assert "Проверка цифр:" in text
    assert "2025: число вне тега" in text
    assert "поставь тег" in text
    assert "WEO-<date>2025</date>" in text
    assert "замени словами" not in text
    assert "Не добавляй цифр" not in text
    assert claims.audit("из WEO-<date>2025</date>.").ok
    assert claims.audit("<date>WEO-2025</date>").issues[0].reason == "это не дата"


def test_review_keeps_the_source_and_the_end_of_the_series():
    """Проверка черновика не вырезает источник и конец ряда"""
    assert "только если пользователь сам его задал" in agent.REVIEW_PROMPT
    assert "не сегодняшний день" in agent.REVIEW_PROMPT
    text = agent.revise_request("убери пояснения")
    assert "источник цифры не удаляй" in text
    assert "не сегодняшняя котировка" in text
    prompt = agent.read_system_prompt()
    assert "<calc" in prompt
    assert "Среднее двух рядов" in prompt


def test_review_parses_json_and_keeps_a_draft_when_it_is_broken():
    """Проверка ответа читает JSON и не роняет кривой ответ"""
    assert agent.parse_review('текст {"fits": false, "comments": "нет цены"} хвост') == (False, "нет цены")
    assert agent.parse_review('{"fits": "true"}') == (True, "")
    assert agent.parse_review("не json") == (None, "")
    step = agent.review_trace(None, "", "таймаут")
    assert "таймаут" in step["text"]
    assert "fits" not in step
    assert agent.clip("абвгде", 4) == "аб\n…\nде"


def _broken(message: str, cause: BaseException | None = None, **attrs):
    error = RuntimeError(message)
    for key, value in attrs.items():
        setattr(error, key, value)
    if cause is not None:
        error.__cause__ = cause
    return error


def test_connection_error_names_the_model_and_the_cause():
    """Сбой сети к модели называет адрес и причину, ключ в текст не попадает"""
    refused = _broken(
        "Connection error.",
        ConnectionError("[Errno 61] Connection refused"),
        request=SimpleNamespace(url=SimpleNamespace(host="api.example.test")),
    )
    text = agent.explain_model_error(refused, llm())
    assert "test-model" in text
    assert "api.example.test" in text
    assert "соединение отклонено" in text
    assert "LLM_BASE_URL" in text
    assert "Connection error" not in text
    assert "secret" not in text

    lost = _broken("Connection error.", OSError("nodename nor servname provided, or not known"))
    lost_text = agent.explain_model_error(lost, llm())
    assert "имя сервера не нашлось" in lost_text
    assert "example.invalid" in lost_text

    slow = _broken("Request timed out.")
    assert "не ответила вовремя" in agent.explain_model_error(slow, llm())

    denied = _broken(
        "Incorrect API key provided: sk-supersecretvalue",
        status_code=401,
    )
    denied_text = agent.explain_model_error(
        denied,
        agent.LLM("тест", "https://api.example.test", "LLM_API_KEY", "sk-supersecretvalue", "test-model", ""),
    )
    assert "отклонил ключ" in denied_text
    assert "LLM_API_KEY" in denied_text
    assert "sk-supersecretvalue" not in denied_text
    assert "Incorrect API key provided" in denied_text

    missing = _broken("model not found", status_code=404)
    missing_text = agent.explain_model_error(missing, llm())
    assert "не найдены" in missing_text
    assert "LLMS" in missing_text

    down = _broken("bad gateway", status_code=503)
    assert "503" in agent.explain_model_error(down, llm())

    bare = _broken("Connection error.")
    bare_text = agent.explain_model_error(bare, None)
    assert "сеть не ответила" in bare_text
    assert "Connection error" not in bare_text


def test_proxy_from_env_is_optional_and_hides_its_password(monkeypatch):
    """Пустой LLM_PROXY не меняет клиент, пароль из заполненного в ошибку не попадает"""
    from backend import llm_env

    monkeypatch.delenv("LLM_PROXY", raising=False)
    assert llm_env.proxy() == ""
    assert llm_env.openai_client_kwargs() == {}
    assert llm_env.openai_client_kwargs(timeout=180) == {"timeout": 180}

    monkeypatch.setenv("LLM_PROXY", "  http://user:s3cret@127.0.0.1:8888  ")
    assert llm_env.proxy() == "http://user:s3cret@127.0.0.1:8888"
    kwargs = llm_env.openai_client_kwargs(timeout=180)
    http = kwargs["http_client"]
    try:
        assert kwargs["timeout"] == 180
        assert http.trust_env is False
        pool = next(iter(http._mounts.values()))._pool
        assert pool._proxy_url.host == b"127.0.0.1"
        assert pool._proxy_url.port == 8888
    finally:
        http.close()

    error = _broken(
        "Connection error.",
        OSError("ProxyError via http://user:s3cret@127.0.0.1:8888"),
    )
    text = agent.explain_model_error(error, llm())
    assert "s3cret" not in text
    assert "127.0.0.1:8888" not in text
    assert "LLM_PROXY" in text

    imitator, events = play(
        monkeypatch,
        ["Цена стабильна."],
        [{"role": "user", "content": "Цена?"}],
    )
    assert imitator.exchanges
    assert "Цена стабильна." in "".join(prose(events))


def test_arguments_survive_broken_json():
    """Кривой JSON аргументов не роняет вызов"""
    assert agent.search_arguments({"arguments": "не json"})[1] == news.DEFAULT_DAYS
    model_id, horizon, shock = agent.forecast_arguments(
        {"arguments": '{"model_id": "brent-arima", "horizon_months": "2", "supply_change_mbd": "нет"}'}
    )
    assert (model_id, horizon, shock) == ("brent-arima", 2, "нет")
    assert agent.chart_arguments({"arguments": "{"}).get("_broken") is True
    ids, months = agent.series_arguments({"arguments": '{"dataset_id": "brent-spot"}'})
    assert ids == ["brent-spot"]
    assert months == agent.forecast.SERIES_WINDOW_DEFAULT
    query, k = agent.document_arguments({"arguments": '{"query": "opec", "k": "100"}'})
    assert query == "opec"
    assert k == agent.documents.MAX_K


def test_chart_request_reads_the_question_not_a_bare_mention():
    """График просят словом. Запрет «график не строй» графиком не считается"""
    assert agent.chart_requested("Покажи на одном графике спот Brent и WTI")
    assert agent.chart_requested("Нарисуй динамику Brent")
    assert not agent.chart_requested(
        "Сравни путь спота Brent на 6 месяцев по ARIMA и по Chronos-Bolt."
    )
    assert not agent.chart_requested("Назови последнюю точку. График не строй")


def test_uncharted_question_does_not_draw(monkeypatch):
    """Вызов графика без просьбы не строит его и не читает ряд"""

    def explode(*_args, **_kwargs):
        raise AssertionError("график не должен строиться")

    monkeypatch.setattr(agent.charts, "prepare", explode)
    call = {"name": "draw_chart", "arguments": '{"title": "Brent", "unit": "USD/барр."}'}
    events, content = drain(agent.run_tool(call, [], "off", 0, chart_allowed=False))
    assert "не просил" in content.casefold()
    assert events[-1]["kind"] == "result"
    assert events[-1]["title"] == "График не построен: его не просили"


def test_third_document_search_does_not_open_the_index(monkeypatch):
    """Третий поиск по отчёту возвращает ошибку и в базу не идёт"""

    def explode(*_args, **_kwargs):
        raise AssertionError("поиск по отчётам не должен вызываться")

    monkeypatch.setattr(agent.documents, "search", explode)
    call = {"name": "search_documents", "arguments": '{"query": "спрос", "k": 3}'}
    events, content = drain(
        agent.run_tool(call, [], "off", 0, document_searches=agent.MAX_DOCUMENT_SEARCHES)
    )
    assert "лимит" in content.casefold()
    assert "фрагмент" in content.casefold()
    assert events[-1]["kind"] == "result"
    assert events[-1]["title"] == "Фрагменты не искались: лимит"


def test_search_limit_stops_before_another_request(monkeypatch):
    """Лимит поисков останавливает следующий запрос"""
    def explode(*_args, **_kwargs):
        raise AssertionError("поиск не должен вызываться")

    monkeypatch.setattr(news, "search", explode)
    call = {"name": "search_news", "arguments": '{"query": "brent", "days": 3}'}
    events, content = drain(agent.run_tool(call, [], "sources", agent.MAX_SEARCHES))
    assert "лимит" in content.lower() or "Лимит" in content
    assert events[-1]["kind"] == "result"


def test_reply_reads_a_saved_series_and_then_answers(monkeypatch):
    """Ответ читает сохранённый ряд и затем пишет текст"""
    question = [{"role": "user", "content": "Покажи Brent"}]
    imitator, events = play(
        monkeypatch,
        [
            {
                "name": "read_series",
                "arguments": {"dataset_ids": ["brent-spot"], "last_months": 3},
                "reasoning": "смотрю ряд",
            },
            "В ряде три месяца.",
            '{"fits": true}',
        ],
        question,
    )
    assert "call" in [event.get("kind") for event in events if isinstance(event, dict)]
    assert steps(events, "result")
    assert steps(events, "review")[0]["fits"] is True
    assert prose(events) == ["В ряде три месяца."]
    assert not steps(events, "reset_answer")
    # Рассуждение идёт отдельным событием и раньше шага вызова: экран
    # показывает его в ходе работы, пока функции ещё не отработали.
    reason_at = next(
        index
        for index, event in enumerate(events)
        if isinstance(event, agent.ReasoningChunk) and event.text == "смотрю ряд"
    )
    call_at = next(
        index
        for index, event in enumerate(events)
        if isinstance(event, dict) and event.get("kind") == "call"
    )
    assert reason_at < call_at

    series_call, answer_call, review_call = imitator.exchanges
    assert series_call.answer["name"] == "read_series"
    assert series_call.request["model"] == "test-model"
    assert series_call.request["stream"] is True
    assert any(tool["function"]["name"] == "read_series" for tool in series_call.request["tools"])
    assert "brent-spot" in tool_bodies(answer_call.request)[0]
    assert any(message.get("reasoning_content") == "смотрю ряд" for message in answer_call.request["messages"])
    assert review_call.answer == '{"fits": true}'
    assert "tools" not in review_call.request
    payload = json.loads(review_call.request["messages"][1]["content"])
    assert "Покажи Brent" in payload["dialogue"]
    assert payload["answer"] == "В ряде три месяца."


def test_create_completion_retries_without_thinking():
    """Запрос без режима рассуждений повторяется, если модель его не приняла"""
    seen = []

    def create(**kwargs):
        seen.append(kwargs)
        if "extra_body" in kwargs:
            raise RuntimeError("thinking is not supported")
        return "ok"

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert agent.create_completion(client, model="m", messages=[]) == "ok"
    assert "extra_body" not in seen[1]


def test_tools_follow_the_search_mode():
    """Набор функций зависит от режима поиска"""
    enabled = [news.Source("OilPrice", "https://oilprice.com", "", True)]
    off = agent.agent_tools(enabled, "off")
    names = [tool["function"]["name"] for tool in off]
    assert "search_news" not in names
    assert "read_series" in names
    assert "forecast_price" in names
    assert "draw_chart" in names
    sources = agent.agent_tools(enabled, "sources")
    assert any(tool["function"]["name"] == "search_news" for tool in sources)
    checked = agent.agent_tools([], "sources", cutoff=date(2024, 1, 1))
    assert any(tool["function"]["name"] == "fetch_dataset" for tool in checked)
    assert any(tool["function"]["name"] == "request_resource" for tool in checked)


def test_reply_strips_a_future_news_item_before_the_model_sees_it(monkeypatch):
    """Новость новее отсечки не попадает в следующий запрос модели"""
    cutoff = date(2024, 6, 15)
    seen = {}

    def fake_search(*_args, **kwargs):
        seen["until"] = kwargs.get("until")
        return {
            "query": "brent",
            "days": 7,
            "scope": "sources",
            "sources": ["OilPrice"],
            "web_search": False,
            "errors": [],
            "rejected": [],
            "items": [
                news.NewsItem(
                    "OilPrice",
                    "старая",
                    "https://oilprice.com/old",
                    datetime(2024, 6, 1, 12, tzinfo=timezone.utc),
                    "",
                    "RSS",
                ),
                news.NewsItem("OilPrice", "без даты", "https://oilprice.com/none", None, "", "RSS"),
                news.NewsItem(
                    "OilPrice",
                    "новая",
                    "https://oilprice.com/new",
                    datetime(2024, 6, 20, 12, tzinfo=timezone.utc),
                    "",
                    "RSS",
                ),
            ],
        }

    monkeypatch.setattr(news, "search", fake_search)
    source = news.Source("OilPrice", "https://oilprice.com", "https://oilprice.com/rss", True)
    imitator, events = play(
        monkeypatch,
        [
            {"name": "search_news", "arguments": {"query": "brent", "days": 7}},
            "Беру только старую заметку.",
            '{"fits": true}',
        ],
        [{"role": "user", "content": "Что с Brent?"}],
        [source],
        "sources",
        cutoff,
    )
    assert seen["until"] == cutoff
    assert steps(events, "gate")
    body = tool_bodies(imitator.exchanges[1].request)[0]
    assert "старая" in body
    assert "новая" not in body
    assert "без даты" not in body
    names = [tool["function"]["name"] for tool in imitator.exchanges[0].request["tools"]]
    assert "fetch_dataset" in names
    assert "request_resource" in names


def test_reply_rewrites_a_draft_that_misses_the_question(monkeypatch):
    """Черновик мимо вопроса переписывается, повтор идёт без функций

    Второго круга проверки нет: доработка заканчивает ход.
    """
    imitator, events = play(
        monkeypatch,
        [
            "мимо",
            '{"fits": false, "comments": "нет цены"}',
            "Точной цены в материалах нет.",
        ],
        [{"role": "user", "content": "Какая цена?"}],
    )
    assert prose(events) == ["мимо", "Точной цены в материалах нет."]
    review = steps(events, "review")[0]
    assert review["fits"] is False
    assert review["draft"] == "мимо"
    assert steps(events, "reset_answer")
    assert imitator.exchanges[1].answer == '{"fits": false, "comments": "нет цены"}'
    payload = json.loads(imitator.exchanges[1].request["messages"][1]["content"])
    assert payload["answer"] == "мимо"
    revise = imitator.exchanges[2].request
    assert "tools" not in revise
    assert any("Перепиши ответ" in (message.get("content") or "") for message in revise["messages"])
    assert imitator.exchanges[2].answer == "Точной цены в материалах нет."
    assert len(imitator.exchanges) == 3
    assert steps(events, "audit")[-1]["ok"] is True


def test_reply_returns_a_bare_number_until_the_third_attempt(monkeypatch):
    """Голое число не принимается. После третьего текста ответ остаётся как есть"""
    imitator, events = play(
        monkeypatch,
        [
            "Цена 80.",
            '{"fits": true}',
            "Опять 81.",
            "Снова 82.",
        ],
        [{"role": "user", "content": "Какая цена?"}],
    )
    assert prose(events) == ["Цена 80.", "Опять 81.", "Снова 82."]
    assert len(steps(events, "reset_answer")) == 2
    assert len(steps(events, "audit")) == 3
    assert steps(events, "audit")[-1]["ok"] is False
    rejected = [step for step in steps(events, "note") if step.get("title") == "Ответ не принят"]
    assert len(rejected) == 2
    assert "80" in rejected[0]["text"]
    assert any(step.get("title") == "Лимит попыток" for step in steps(events, "note"))
    assert len(imitator.exchanges) == 4
    last = imitator.exchanges[-1].request
    assert "tools" not in last
    assert "Проверка цифр" in last["messages"][-1]["content"]
    assert "81" in last["messages"][-1]["content"]


def test_debug_mode_accepts_a_bare_number_without_a_retry(monkeypatch):
    """В отладке голое число остаётся в ответе и не возвращается агенту"""
    imitator, events = play(
        monkeypatch,
        ["Цена 80.", '{"fits": true}'],
        [{"role": "user", "content": "Какая цена?"}],
        debug=True,
    )
    assert prose(events) == ["Цена 80."]
    assert not steps(events, "reset_answer")
    assert steps(events, "audit")[-1]["ok"] is False
    assert not any(step.get("title") == "Лимит попыток" for step in steps(events, "note"))
    assert len(imitator.exchanges) == 2


def test_reply_rewrites_a_bare_number_even_when_the_draft_fits(monkeypatch):
    """Голое число уходит на доработку, даже если запрос закрыт"""
    imitator, events = play(
        monkeypatch,
        ["Цена 80.", '{"fits": true}', "Точной цены нет."],
        [{"role": "user", "content": "Какая цена?"}],
    )
    assert prose(events) == ["Цена 80.", "Точной цены нет."]
    assert steps(events, "review")[0]["fits"] is True
    assert steps(events, "reset_answer")
    assert steps(events, "audit")[-1]["ok"] is True
    assert "tools" not in imitator.exchanges[2].request
    assert len(imitator.exchanges) == 3


def test_empty_revision_keeps_the_draft(monkeypatch):
    """Пустая доработка оставляет черновик"""
    _, events = play(
        monkeypatch,
        ["черновик", '{"fits": false, "comments": "нет цены"}', ""],
        [{"role": "user", "content": "Какая цена?"}],
    )
    assert prose(events) == ["черновик", "черновик"]
    assert any(step.get("title") == "Доработка пустая" for step in steps(events, "note"))


def test_a_broken_chart_does_not_spend_the_limit(monkeypatch):
    """Сломанный график не тратит лимит, четвёртый удачный — уже нет"""
    ok = {
        "title": "Спот",
        "unit": "USD/барр.",
        "source": "тест, 2024",
        "series": [
            {
                "name": "Brent",
                "points": [{"x": "2024-01", "y": 80}, {"x": "2024-02", "y": 81}],
            }
        ],
    }
    imitator, _events = play(
        monkeypatch,
        [
            {
                "tools": [
                    {"name": "draw_chart", "arguments": "{"},
                    *[{"name": "draw_chart", "arguments": ok} for _ in range(4)],
                ]
            },
            "На графике рост.",
            '{"fits": true}',
        ],
        [{"role": "user", "content": "Нарисуй"}],
    )
    bodies = [json.loads(body) for body in tool_bodies(imitator.exchanges[1].request)]
    assert sum(1 for item in bodies if item.get("shown")) == 3
    assert any("JSON" in item.get("error", "") for item in bodies)
    assert any("Лимит графиков" in item.get("error", "") for item in bodies)


def test_fetch_limit_stops_the_third_download(monkeypatch):
    """Третье скачивание в одном ответе не уходит в сеть"""
    call = {"name": "fetch_dataset", "arguments": {"source": "telegram", "id": "x"}}
    imitator, _events = play(
        monkeypatch,
        [{"tools": [call, call, call]}, "Хватит.", '{"fits": true}'],
        [{"role": "user", "content": "Скачай ряд"}],
        cutoff=date(2024, 6, 15),
    )
    bodies = tool_bodies(imitator.exchanges[1].request)
    assert bodies[0].count("не поддерживается") == 1
    assert "не поддерживается" in bodies[1]
    assert "Лимит скачиваний" in bodies[2]


def test_unknown_tool_falls_back_to_search(monkeypatch):
    """Неизвестная функция не роняет ответ и уходит в поиск"""
    seen = {}

    def fake_search(*_args, **_kwargs):
        seen["called"] = True
        return {
            "query": "кофе",
            "days": news.DEFAULT_DAYS,
            "scope": "sources",
            "sources": ["OilPrice"],
            "web_search": False,
            "errors": [],
            "rejected": [],
            "items": [],
        }

    monkeypatch.setattr(news, "search", fake_search)
    source = news.Source("OilPrice", "https://oilprice.com", "https://oilprice.com/rss", True)
    imitator, events = play(
        monkeypatch,
        [
            {"name": "make_coffee", "arguments": {}},
            "Кофе не нашёл.",
            '{"fits": true}',
        ],
        [{"role": "user", "content": "Свари кофе"}],
        [source],
        "sources",
    )
    assert seen["called"] is True
    assert any("make_coffee" in step.get("text", "") for step in steps(events, "note"))
    assert "ничего не найдено" in tool_bodies(imitator.exchanges[1].request)[0]


def test_a_leaked_call_is_not_shown_when_tools_are_already_off(monkeypatch):
    """Служебный вызов после лимита раундов не попадает в текст"""
    series = {"name": "read_series", "arguments": {"dataset_ids": ["brent-spot"], "last_months": 2}}
    imitator, events = play(
        monkeypatch,
        [series, series, series, LEAK, "Готовый ответ.", '{"fits": true}'],
        [{"role": "user", "content": "Цена?"}],
    )
    assert prose(events) == ["Готовый ответ."]
    assert "DSML" not in "".join(prose(events))
    assert any(step.get("title") == "Лимит раундов с функциями" for step in steps(events, "note"))
    assert any(step.get("title") == "В текст попал вызов функции" for step in steps(events, "note"))
    assert "tools" not in imitator.exchanges[3].request
    assert imitator.exchanges[3].answer == LEAK
    retry = imitator.exchanges[4].request
    assert "tools" not in retry
    assert any(agent.REPORT_RETRY in (message.get("content") or "") for message in retry["messages"])


def test_an_empty_retry_stops_without_review(monkeypatch):
    """Пустой повтор после служебного вызова не идёт на проверку"""
    series = {"name": "read_series", "arguments": {"dataset_ids": ["brent-spot"], "last_months": 2}}
    imitator, events = play(
        monkeypatch,
        [series, series, series, LEAK, ""],
        [{"role": "user", "content": "Цена?"}],
    )
    assert prose(events) == [tool_markup.LEAKED_NOTE]
    assert not steps(events, "review")
    assert not steps(events, "needs")
    assert len(imitator.exchanges) == 5
    forced = imitator.exchanges[3].request
    assert "tools" not in forced
    assert any(agent.REPORT_REQUEST in (message.get("content") or "") for message in forced["messages"])


def test_unloaded_model_is_requested_instead_of_a_forecast(monkeypatch, tmp_path):
    """Выключенная модель просится к загрузке и не считается сама"""
    monkeypatch.setattr(forecast, "STATE_PATH", tmp_path / "state.json")
    forecast.write_state({"loaded": []})
    imitator, events = play(
        monkeypatch,
        [
            {
                "name": "request_model_load",
                "arguments": {"model_id": "brent-arima", "why": "путь на 3 месяца"},
            },
            "Модель не загружена. На вкладке «Модели» нажмите «Загрузить».",
            '{"fits": true}',
        ],
        [{"role": "user", "content": "Спрогнозируй спот Brent на 3 месяца."}],
    )
    needs = steps(events, "needs")
    assert len(needs) == 1
    assert needs[0]["items"] == [
        {"kind": "model", "what": "brent-arima — Brent, ARIMA", "why": "путь на 3 месяца"}
    ]
    assert "не выдумывай" in tool_bodies(imitator.exchanges[1].request)[0]
    names = [tool["function"]["name"] for tool in imitator.exchanges[0].request["tools"]]
    assert "request_model_load" in names
    description = next(
        tool["function"]["description"]
        for tool in imitator.exchanges[0].request["tools"]
        if tool["function"]["name"] == "forecast_price"
    )
    assert "Загруженных моделей нет" in description
    assert "request_model_load" in agent.read_system_prompt()


def test_loaded_model_is_not_requested_again(monkeypatch, tmp_path):
    """Уже загруженную модель просить включить не нужно"""
    monkeypatch.setattr(forecast, "STATE_PATH", tmp_path / "state.json")
    forecast.write_state({"loaded": ["brent-arima"]})
    needs: list[dict] = []
    _events, content = drain(
        agent.run_tool(
            {"name": "request_model_load", "arguments": json.dumps({"model_id": "brent-arima"})},
            [],
            "off",
            0,
            needs=needs,
        )
    )
    assert needs == []
    assert "уже загружена" in content
    _events, missing = drain(
        agent.run_tool(
            {"name": "request_model_load", "arguments": json.dumps({"model_id": "нет-такой"})},
            [],
            "off",
            0,
            needs=needs,
        )
    )
    assert needs == []
    assert "нет в списке" in missing
    names = [tool["function"]["name"] for tool in agent.agent_tools([], "off")]
    assert "request_model_load" in names
    forecast.write_state({"loaded": [card.id for card in forecast.list_models()]})
    names = [tool["function"]["name"] for tool in agent.agent_tools([], "off")]
    assert "request_model_load" not in names


def test_reply_reports_a_missing_resource_without_rewriting_the_request(monkeypatch):
    """Запрос ресурса доходит до экрана один раз и не меняет присланный диалог"""
    messages = [{"role": "user", "content": "Дай ряд"}]
    imitator = Imitator(
        [
            {
                "name": "request_resource",
                "arguments": {"kind": "data", "what": "ряд Brent", "why": "нет файла"},
            },
            "Ряда нет.",
            '{"fits": true}',
        ]
    )
    imitator.install(monkeypatch, agent)
    # Тот же список, что у экрана: ход копирует его внутрь графа и не дописывает вызовы.
    events, _ = drain(agent.reply(llm(), messages, [], "off", cutoff=date(2024, 6, 15)))
    assert messages == [{"role": "user", "content": "Дай ряд"}]
    needs = steps(events, "needs")
    assert len(needs) == 1
    assert needs[0]["items"] == [{"kind": "data", "what": "ряд Brent", "why": "нет файла"}]
    review_at = next(
        index for index, event in enumerate(events) if isinstance(event, dict) and event.get("kind") == "review"
    )
    needs_at = next(
        index for index, event in enumerate(events) if isinstance(event, dict) and event.get("kind") == "needs"
    )
    assert review_at < needs_at
    assert "ряд Brent" in tool_bodies(imitator.exchanges[1].request)[0]
    assert len(imitator.exchanges) == 3


def test_stop_closes_the_model_stream_between_chunks(monkeypatch):
    """Остановка между кусками ответа обрывает поток и закрывает его"""
    control = agent.TurnControl()
    first = SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content="Черновик.", reasoning_content=None, tool_calls=None)
            )
        ]
    )
    second = SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=" Хвост.", reasoning_content=None, tool_calls=None)
            )
        ]
    )

    class Stream:
        def __iter__(self):
            yield first
            control.stop()
            yield second

        def close(self):
            self.closed = True

    stream = Stream()
    stream.closed = False
    monkeypatch.setattr(agent, "create_completion", lambda *_args, **_kwargs: stream)
    collected = []
    generator = agent.stream_round(
        None, llm(), [{"role": "user", "content": "цена"}], None, control=control
    )
    with pytest.raises(agent.TurnInterrupted):
        while True:
            collected.append(next(generator))
    assert collected == ["Черновик."]
    assert stream.closed
    assert control.stopped


def test_clarification_is_the_text_of_the_interrupt():
    """Уточнение сохраняется в обрыве, уже написанный ответ не подменяется"""
    control = agent.TurnControl()
    control.clarify("  только Brent ")
    assert control.clarification == "только Brent"
    with pytest.raises(agent.TurnInterrupted) as caught:
        control.checkpoint()
    note = agent.interrupt_note(caught.value.clarification)
    assert note["title"] == agent.CLARIFY_TITLE
    assert "только Brent" in note["text"]
    assert agent.interrupted_text("уже есть", [note], "только Brent") == "уже есть"
    assert agent.interrupted_text("", [note], "только Brent") == "Ход прерван, чтобы учесть уточнение."
    stopped = agent.interrupt_note(None)
    assert stopped["title"] == agent.STOP_TITLE
    assert agent.interrupted_text("", [stopped]) == "Остановлено."
    assert agent.find_interrupt(RuntimeError("обёртка")) is None
    wrapped = RuntimeError("обёртка")
    wrapped.__cause__ = caught.value
    assert agent.find_interrupt(wrapped) is caught.value
