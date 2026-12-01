"""Служебная разметка вызова функций, которую DeepSeek иногда пишет в текст.

Модель зовёт функции не JSON-ом, а своими тегами (DSML). API обычно
превращает их в поле `tool_calls`. Когда превращение не срабатывает — или
функции в запросе уже выключены, — теги приходят как обычный текст ответа.
Тогда пользователь видит разметку вместо отчёта, а поиск не выполняется.

Здесь теги забираются из текста: готовый блок становится вызовом, в чат
уходит только обычная проза.
"""

import json
import re
import uuid

# Полная ширина вертикальной черты. В обычном русском и английском тексте её нет,
# поэтому по ней и узнаётся разметка. Скобки бывают одинарные и двойные:
# `<｜DSML｜invoke` и `<｜｜DSML｜｜ invoke`.
_MARK = r"｜{1,2}DSML｜{1,2}"
_OPENER_RE = re.compile(rf"<{_MARK}")
_CLOSE_BLOCK_RE = re.compile(rf"</{_MARK}\s*(?:tool_calls|function_calls|calls)\s*>")
_INVOKE_RE = re.compile(
    rf'<{_MARK}\s*invoke\s+name="([^"]+)"\s*>(.*?)</{_MARK}\s*invoke\s*>',
    re.DOTALL,
)
_PARAM_RE = re.compile(
    rf'<{_MARK}\s*parameter\s+name="([^"]+)"(?:\s+string="([^"]*)")?\s*>(.*?)</{_MARK}\s*parameter\s*>',
    re.DOTALL,
)
_TAG_RE = re.compile(rf"</?{_MARK}[^>]*>")

# Начала тега. Пока хвост текста совпадает с таким началом, его рано показывать:
# следующий кусок может дописать разметку.
_OPENERS = ("<｜｜DSML｜｜", "<｜DSML｜")

# Старый ответ, в котором отчёта не было, только вызов. Файл сессии не переписываем.
LEAKED_NOTE = (
    "Отчёт не собран: вместо текста модель прислала служебный вызов поиска. "
    "Найденные материалы — в ходе работы выше."
)


def parse_calls(text: str) -> list[dict]:
    """Готовые вызовы из текста. Незакрытый тег сюда не попадает."""
    calls: list[dict] = []
    for invoke in _INVOKE_RE.finditer(text):
        name = invoke.group(1).strip()
        if not name:
            continue
        arguments: dict = {}
        for param in _PARAM_RE.finditer(invoke.group(2)):
            key = param.group(1)
            as_string, value = param.group(2), param.group(3).strip()
            arguments[key] = value if as_string == "true" else _typed(value)
        calls.append(
            {
                "id": f"dsml_{uuid.uuid4().hex[:12]}",
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            }
        )
    return calls


def _typed(value: str):
    """`string="false"` — это число, bool или JSON. Кривое значение остаётся строкой."""
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def strip_markup(text: str) -> str:
    """Убирает теги вызова. Обычный текст, включая угловые скобки, не трогает."""
    without_invokes = _INVOKE_RE.sub("", text)
    return _TAG_RE.sub("", without_invokes)


def answer_text(content: str) -> str:
    """Текст для уже сохранённого сообщения.

    Разметка не показывается. Если кроме неё в ответе ничего не было,
    остаётся короткое объяснение, почему отчёта нет.
    """
    if "DSML" not in content and "｜" not in content:
        return content
    cleaned = strip_markup(content).strip()
    if cleaned:
        return cleaned
    if parse_calls(content):
        return LEAKED_NOTE
    return content


def _split_partial(text: str) -> tuple[str, str]:
    """Отделяет хвост, который ещё может оказаться началом тега."""
    hold = 0
    for opener in _OPENERS:
        limit = min(len(opener), len(text))
        for size in range(1, limit + 1):
            if text.endswith(opener[:size]):
                hold = max(hold, size)
    if hold == 0:
        return text, ""
    return text[:-hold], text[-hold:]


class Stream:
    """Пропускает прозу сразу, а разметку копит до закрывающего тега.

    Вызов приходит несколькими кусками. Пока не видно, тег это или знак
    «меньше», хвост не отдаётся в чат — иначе разметка мелькнёт в ответе.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._pending = ""

    def feed(self, text: str) -> str:
        self._pending += text
        prose: list[str] = []
        while True:
            opener = _OPENER_RE.search(self._pending)
            if opener is None:
                safe, self._pending = _split_partial(self._pending)
                prose.append(safe)
                break
            prose.append(self._pending[: opener.start()])
            tail = self._pending[opener.start() :]
            close = _CLOSE_BLOCK_RE.search(tail)
            if close is None:
                self._pending = tail
                break
            self.calls.extend(parse_calls(tail[: close.end()]))
            self._pending = tail[close.end() :]
        return "".join(prose)

    def finish(self) -> str:
        """Конец потока: забирает вызовы без обёртки и возвращает оставшуюся прозу."""
        self.calls.extend(parse_calls(self._pending))
        prose = strip_markup(self._pending).strip()
        self._pending = ""
        return prose
