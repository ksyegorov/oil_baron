"""Стол аналитика: экраны Streamlit.

Поиск, отчёты, прогноз и ход ответа живут в пакете `backend`.
Здесь только виджеты: они читают сессию, рисуют вкладки и показывают
события, которые отдаёт `reply`.

Запуск из корня репозитория: `streamlit run frontend/app.py`.
"""

import html
import json
import os
import sys
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path

# Каталог скрипта Streamlit кладёт в sys.path сам, корень репозитория — нет.
# Без этой строки `import backend` не находит пакет, откуда бы ни запускали.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pandas as pd
import streamlit as st

from backend import charts, claims, cutoff_gate, documents, forecast, news, tool_markup
from backend.llm_env import BASE_URL_ENV
from backend.agent import (
    CLARIFY_TITLE,
    LLM,
    SEARCH_MODES,
    STOP_TITLE,
    ReasoningChunk,
    TurnControl,
    TurnInterrupted,
    active_session,
    add_session,
    delete_session,
    explain_model_error,
    interrupt_note,
    interrupted_text,
    llm_cutoff_date,
    load_llms,
    read_store,
    read_system_prompt,
    reply,
    request_messages,
    write_store,
    write_system_prompt,
)

UI_CSS_PATH = Path(__file__).resolve().parent / "ui.css"


def trace_opened(steps: list[dict], *, debug: bool = False) -> bool:
    """В отладке ход раскрыт. Иначе его открывают ошибка и обрыв, остальное свёрнуто."""
    if debug:
        return True
    titles = {"Ошибка", STOP_TITLE, CLARIFY_TITLE}
    return any(step.get("kind") == "note" and step.get("title") in titles for step in steps)


def trace_label(steps: list[dict]) -> str:
    calls = sum(step.get("kind") == "call" for step in steps)
    if calls:
        label = f"Ход работы · вызовов: {calls}"
    elif any(step.get("kind") == "reasoning" for step in steps):
        label = "Ход работы · рассуждение"
    else:
        label = "Ход работы"
    if any(step.get("kind") == "note" and step.get("title") == "Ошибка" for step in steps):
        return f"{label} · ошибка"
    if any(step.get("kind") == "note" and step.get("title") == STOP_TITLE for step in steps):
        return f"{label} · остановлен"
    if any(step.get("kind") == "note" and step.get("title") == CLARIFY_TITLE for step in steps):
        return f"{label} · уточнение"
    return label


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


def show_trace(
    steps: list[dict],
    *,
    key: str | None = None,
    user_text: str = "",
) -> None:
    for index, step in enumerate(steps):
        if index:
            st.divider()
        step_key = f"{key}_{index}" if key else None
        show_step(step, key=step_key, trace=steps, user_text=user_text)


def show_step(
    step: dict,
    *,
    key: str | None = None,
    trace: list | None = None,
    user_text: str = "",
) -> None:
    kind = step.get("kind")
    if kind == "reasoning":
        st.markdown("**Рассуждение модели**")
        st.markdown(step.get("text") or "")
        return
    if kind == "note":
        if step.get("title") == "Ошибка":
            st.error(step.get("text") or "Ошибка")
            return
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
                    show_answer(claims.visible(draft, trace=trace, user_text=user_text))
            return
        st.markdown(step.get("text") or "")
        return
    if kind == "audit":
        st.markdown("**Проверка цифр**")
        if step.get("text"):
            st.markdown(step["text"])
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
                channel = error.get("channel")
                label = f"{source}, {channel}" if channel else source
                st.markdown(f"- Ошибка **{label}**: {error.get('error') or ''}")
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


def need_block(items: list[dict]) -> tuple[str, bool, list[str]]:
    """Заголовок, раскрыт ли блок и строки. Просьба загрузить модель называет кнопку."""
    lines: list[str] = []
    asks_load = False
    for row in items:
        what = row.get("what") or ""
        why = row.get("why") or ""
        if row.get("kind") == "model":
            asks_load = True
            line = f"На вкладке «Модели» нажмите «Загрузить» у **{what}**."
            if why:
                line += f"\n\n{why}"
            lines.append(line)
        else:
            lines.append(f"**{row.get('kind', '?')}** — {what}\n\n{why}")
    only_models = asks_load and all(row.get("kind") == "model" for row in items)
    title = "Нужно загрузить модель" if only_models else "Агенту не хватает"
    return title, asks_load, lines


def show_needs(items: list[dict] | None) -> None:
    if not items:
        return
    title, expanded, lines = need_block(items)
    with st.expander(title, expanded=expanded):
        for line in lines:
            st.markdown(line)


def show_answer(markdown: str) -> None:
    """Текст ответа. Знак «*» — HTML: у ссылки есть адрес, у файла его нет."""
    st.markdown(markdown, unsafe_allow_html=True)


def show_saved_message(
    message: dict,
    *,
    key: str,
    debug: bool = False,
    user_text: str = "",
) -> None:
    content = message.get("content") or ""
    trace = list(message.get("trace") or [])
    if not trace and message.get("role") == "assistant":
        trace, content = legacy_trace(content)
    if message.get("role") == "assistant":
        content = tool_markup.answer_text(content)
    role = message.get("role") or "assistant"
    # Ключ зависит от режима: иначе Streamlit помнит свёрнутость и не раскрывает ход.
    panel_key = f"{key}_debug" if debug else key
    with st.chat_message(role, avatar=message_avatar(role)):
        if trace:
            with st.expander(
                trace_label(trace),
                expanded=trace_opened(trace, debug=debug),
                key=panel_key,
            ):
                show_trace(trace, key=panel_key, user_text=user_text)
        for chart_index, chart in enumerate(message_charts(trace)):
            show_chart(chart, key=f"{key}_chart_{chart_index}")
        show_needs(message.get("needs"))
        if content and role == "assistant":
            show_answer(claims.visible(content, trace=trace, user_text=user_text))
        elif content:
            # Вопрос не проверяем: «30 дней» в реплике пользователя — не голая цифра ответа.
            show_answer(content)


@dataclass
class FoldedTurn:
    """Снимок живого хода: то, что уже можно показать и потом записать в сессию."""

    answer: str
    trace: list[dict]
    needs: list[dict]
    error: str = ""
    revising: bool = False


def fold_events(events: list, error: str = "") -> FoldedTurn:
    """Склеивает события `reply` в текст, ход работы и просьбы загрузить данные.

    Куски рассуждения копятся, пока не придёт шаг или текст ответа: в сессии
    лежит один шаг `reasoning`, а не каждый токен. `reset_answer` стирает
    черновик — его место займёт доработка.
    """
    trace: list[dict] = []
    needs: list[dict] = []
    pending = ""
    answer = ""
    revising = False

    def commit_reasoning() -> None:
        nonlocal pending
        text = pending.strip()
        pending = ""
        if text:
            trace.append({"kind": "reasoning", "text": text})

    for event in events:
        if isinstance(event, ReasoningChunk):
            pending += event.text
            continue
        if isinstance(event, dict):
            if event.get("kind") == "needs":
                needs.extend(event.get("items") or [])
                continue
            if event.get("kind") == "reset_answer":
                answer = ""
                revising = True
                continue
            commit_reasoning()
            trace.append(event)
            continue
        if not isinstance(event, str):
            continue
        commit_reasoning()
        revising = False
        answer += event
    commit_reasoning()
    if error:
        trace.append({"kind": "note", "title": "Ошибка", "text": error})
    return FoldedTurn(answer=answer, trace=trace, needs=needs, error=error, revising=revising)


def saved_reply(folded: FoldedTurn, clarification: str = "") -> dict | None:
    """Реплика ассистента для сессии. Пустой ход без шагов не записывается."""
    answer = interrupted_text(folded.answer, folded.trace, clarification or None)
    if not answer and not folded.trace:
        return None
    saved: dict = {"role": "assistant", "content": answer}
    if folded.trace:
        saved["trace"] = folded.trace
    if folded.needs:
        saved["needs"] = folded.needs
    return saved


def show_live_turn(
    folded: FoldedTurn,
    *,
    stopping: bool,
    debug: bool = False,
    user_text: str = "",
) -> None:
    """Живой ответ. В отладке ход раскрыт, в обычном режиме его можно открыть."""
    if folded.trace:
        panel_key = "live_trace_debug" if debug else "live_trace"
        with st.expander(
            trace_label(folded.trace),
            expanded=trace_opened(folded.trace, debug=debug),
            key=panel_key,
        ):
            show_trace(folded.trace, key=panel_key, user_text=user_text)
    for chart_index, chart in enumerate(message_charts(folded.trace)):
        show_chart(chart, key=f"live_chart_{chart_index}")
    if folded.answer.strip():
        shown = claims.visible(
            folded.answer,
            trace=folded.trace,
            user_text=user_text,
            partial=True,
        )
        show_answer((shown or "") + "▌")
        return
    if stopping:
        st.markdown("_Останавливаю…_")
        return
    if folded.revising:
        st.markdown("_Ответ не принят, дорабатываю…_")
        return
    st.markdown("_Агент работает…_")


class AgentJob:
    """Один ход в фоновом потоке.

    Пока `reply` крутится в скрипте, Streamlit не принимает ни кнопку, ни новое
    сообщение. Поток только дописывает события. Сессию пишет основной скрипт,
    когда ход уже закончился: из потока виджеты и файл сессии не трогаем.
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.control = TurnControl()
        self.events: list = []
        self.error = ""
        self.followup = ""
        self.discard = False
        self.done = threading.Event()
        self._lock = threading.Lock()

    def append(self, event) -> None:
        with self._lock:
            self.events.append(event)

    def fail(self, text: str) -> None:
        with self._lock:
            self.error = text

    def snapshot(self) -> tuple[list, str]:
        with self._lock:
            return list(self.events), self.error


def drop_running_job(session_id: str) -> None:
    """Останавливает ход этой сессии и забывает его: очистка и удаление не ждут ответа."""
    job = st.session_state.get("agent_job")
    if job is None or job.session_id != session_id:
        return
    job.discard = True
    job.control.stop()
    st.session_state.agent_job = None
    if st.session_state.get("resume_after_job") == session_id:
        st.session_state.pop("resume_after_job", None)


def start_agent_job(
    session_id: str,
    llm: LLM,
    messages: list[dict],
    sources: list[news.Source],
    mode: str,
    cutoff: date | None,
    debug: bool = False,
) -> AgentJob:
    job = AgentJob(session_id)

    def worker() -> None:
        try:
            for event in reply(
                llm,
                messages,
                sources,
                mode,
                cutoff=cutoff,
                control=job.control,
                debug=debug,
            ):
                job.append(event)
        except TurnInterrupted as interrupted:
            job.append(interrupt_note(interrupted.clarification))
        except Exception as exc:
            job.fail(explain_model_error(exc, llm))
        finally:
            job.done.set()

    threading.Thread(target=worker, name="oil-baron-turn", daemon=True).start()
    st.session_state.agent_job = job
    return job


def launch_turn(
    current: dict,
    store: dict,
    llm: LLM,
    search_mode: str,
    debug: bool = False,
) -> None:
    """Запускает ход по уже записанным репликам.

    Ошибка ключа остаётся в `chat_error` и показывается после перезапуска.
    Отказ отсечки сразу ложится ответом в сессию: отдельного хода нет.
    """
    st.session_state.chat_error = ""
    missing = []
    if not llm.base_url:
        missing.append(BASE_URL_ENV)
    if not llm.api_key:
        missing.append(llm.key_env)
    if missing:
        st.session_state.chat_error = "Укажите " + " и ".join(missing) + " в .env"
        return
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
            current["messages"].append({"role": "assistant", "content": rejection})
            write_store(store)
            return
    start_agent_job(
        current["id"],
        llm,
        request_messages(st.session_state.system_prompt, current["messages"], cutoff=session_cutoff),
        list(st.session_state.news_sources),
        search_mode,
        session_cutoff,
        debug,
    )


def commit_agent_job(job: AgentJob, store: dict) -> str:
    """Пишет незаконченный или готовый ответ в сессию. Возвращает уточнение, если оно было."""
    if job.discard:
        return ""
    session = next((item for item in store["sessions"] if item["id"] == job.session_id), None)
    if session is None:
        return ""
    events, error = job.snapshot()
    folded = fold_events(events, error=error)
    clarification = job.followup or job.control.clarification or ""
    saved = saved_reply(folded, clarification)
    if saved:
        session["messages"].append(saved)
    followup = (job.followup or "").strip()
    if followup:
        session["messages"].append({"role": "user", "content": followup})
    write_store(store)
    return followup


@st.fragment(run_every=0.5)
def live_question(session_id: str) -> str:
    """Вопрос, на который сейчас отвечает агент. Служебных реплик в сессии нет."""
    store = st.session_state.get("store") or {}
    session = next(
        (item for item in store.get("sessions", []) if item.get("id") == session_id),
        None,
    )
    if session is None:
        return ""
    return claims.question_of(session.get("messages"))


def watch_turn() -> None:
    """Ждёт конец хода в другой сессии и перезапускает страницу, чтобы записать ответ."""
    job = st.session_state.get("agent_job")
    if job is not None and not job.discard and job.done.is_set():
        st.rerun()


@st.fragment(run_every=0.5)
def running_turn_panel() -> None:
    """Дописывает живой ответ, не занимая кнопку «Остановить» и поле ввода.

    Фрагмент просыпается сам, пока поток хода кладёт события. Когда ход
    кончился, полный перезапуск страницы записывает реплику в сессию.
    """
    job = st.session_state.get("agent_job")
    if job is None or job.discard:
        return
    if job.done.is_set():
        st.rerun()
    events, error = job.snapshot()
    with st.chat_message("assistant", avatar=message_avatar("assistant")):
        show_live_turn(
            fold_events(events, error=error),
            stopping=job.control.stopped,
            debug=bool(st.session_state.get("debug_mode")),
            user_text=live_question(job.session_id),
        )
    if job.done.is_set():
        st.rerun()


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
                "Собираю базу отчётов. Векторы считаются локально, это может занять несколько минут."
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
    """Подключает ui.css. Палитра виджетов живёт в `frontend/.streamlit/config.toml`.

    Тема красит кнопки, таблицы, поля и графики. CSS нужен там, где настройки
    темы нет: боковое меню, шапка страницы, метки над чатом и один кегль
    текста в ответе. Файл читается на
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
            "Пока на вкладке «Модели» не нажата «Загрузить», агент не подставляет ценовой путь и просит включить карточку.",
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
                drop_running_job(current["id"])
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
        + (cut.isoformat() if cut else "не указан (добавьте третью колонку в LLMS в .env)")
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
        "в RSS-лентах (самое свежее) и веб-поиском по домену сайта (архив и сайты без RSS). "
        "В режиме «Весь интернет» эти сайты считаются надёжными без проверки, а остальные "
        "проходят фильтр надёжности. "
        "Пустое поле «RSS-лента» заполнится при сохранении, если ленту удастся найти. "
        "Снимите «Искать», чтобы временно отключить источник.",
    )
    if gap := news.web_search_gap():
        st.warning(
            f"Веб-поиск выключен: нет {gap} в .env. "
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
    mode_col, debug_col, clear_col = st.columns([4.4, 1.3, 1], vertical_alignment="center")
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
    with debug_col:
        debug_mode = st.toggle(
            "Отладка",
            key="debug_mode",
            help=(
                "Ход работы раскрыт, число без источника сразу красное. "
                "В обычном режиме такой ответ возвращается агенту, не больше трёх попыток."
            ),
        )
    with clear_col:
        if st.button("Очистить", icon=":material/mop:", type="tertiary", width="stretch"):
            drop_running_job(current["id"])
            current["messages"] = []
            write_store(store)
            st.rerun()
loaded_models = [card.title for card in forecast.list_models() if card.loaded]
chat_status(loaded_models)
if search_mode != "off" and (gap := news.web_search_gap()):
    st.caption(f"Веб-поиск выключен: нет {gap} в .env.")

llm = next(model for model in models if model.label == st.session_state.model)
job = st.session_state.get("agent_job")
if job is not None and job.done.is_set():
    followup = "" if job.discard else commit_agent_job(job, store)
    finished_id = job.session_id
    st.session_state.agent_job = None
    job = None
    if followup and finished_id == current["id"]:
        launch_turn(current, store, llm, search_mode, debug_mode)
        st.rerun()
    if followup and finished_id != current["id"] and not st.session_state.get("resume_after_job"):
        st.session_state.resume_after_job = finished_id

resume_id = st.session_state.get("resume_after_job")
if (
    st.session_state.get("agent_job") is None
    and resume_id == current["id"]
    and current["messages"]
    and current["messages"][-1].get("role") == "user"
):
    st.session_state.pop("resume_after_job", None)
    launch_turn(current, store, llm, search_mode, debug_mode)
    st.rerun()
if resume_id == current["id"] and st.session_state.get("agent_job") is None:
    st.session_state.pop("resume_after_job", None)

if not current["messages"]:
    show_empty_desk()

question = ""
for index, message in enumerate(current["messages"]):
    show_saved_message(
        message,
        key=f"trace_{current['id']}_{index}",
        debug=debug_mode,
        user_text=question,
    )
    if message.get("role") == "user":
        question = message.get("content") or ""

notice = st.session_state.pop("chat_error", "")
if notice:
    st.error(notice)

job = st.session_state.get("agent_job")
if job is not None and not job.done.is_set() and not job.discard and job.session_id == current["id"]:
    # Поле ввода у Streamlit всё равно стоит внизу. Читаем его до рисунка,
    # чтобы уточнение появилось в этом же проходе, а не после конца хода.
    prompt = st.chat_input("Уточнение прервёт ход и станет следующим вопросом")
    if prompt and prompt.strip():
        job.followup = prompt.strip()
        job.control.clarify(job.followup)
        st.rerun()
    running_turn_panel()
    if job.followup:
        with st.chat_message("user", avatar=message_avatar("user")):
            st.markdown(job.followup)
    if st.button("Остановить", key="stop_turn", icon=":material/stop_circle:"):
        job.control.stop()
        st.rerun()
    if job.control.stopped:
        if job.followup:
            st.caption("Уточнение принято. Текущий шаг ещё завершается.")
        else:
            st.caption("Останавливаю. Текущий шаг ещё завершается.")
    st.stop()

if job is not None and not job.done.is_set() and not job.discard:
    watch_turn()
    st.caption("В другой сессии ещё идёт ответ. Новый вопрос остановит его и сохранит уже сделанное.")

prompt = st.chat_input("Спросите про рынок")
if not prompt:
    st.stop()

current["messages"].append({"role": "user", "content": prompt})
write_store(store)
running = st.session_state.get("agent_job")
if running is not None and not running.done.is_set() and not running.discard:
    running.control.stop()
    st.session_state.resume_after_job = current["id"]
    st.rerun()

launch_turn(current, store, llm, search_mode, debug_mode)
st.rerun()
