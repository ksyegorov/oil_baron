"""Имитатор провайдера LLM.

Агент и оценщик доменов зовут `OpenAI(...).chat.completions.create`.
Имитатор встаёт на место этого класса: ключ и сеть ему не нужны.
На каждый вызов он отдаёт следующую заготовку и запоминает обмен целиком —
заготовленный ответ и запрос, который его вызвал. Тест читает эту пару
и сверяет, что ушло модели и что она «ответила».

Запрос копируется сразу. Агент потом дописывает сообщения в тот же список,
и без копии в первом обмене оказались бы уже и вызовы, и их результаты.
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace


@dataclass(frozen=True)
class Exchange:
    """Один вызов провайдера: что заготовил тест и что код отправил модели."""

    answer: object
    request: dict


class Imitator:
    """Очередь заготовок с записью каждого запроса."""

    def __init__(self, answers):
        self._pending = list(answers)
        self.exchanges: list[Exchange] = []
        self.chat = self
        self.completions = self

    def install(self, monkeypatch, *modules) -> None:
        """Подменяет `OpenAI` в модулях. Конструктор возвращает этот же имитатор."""
        imitator = self

        def factory(**_kwargs):
            return imitator

        for module in modules:
            monkeypatch.setattr(module, "OpenAI", factory)

    def create(self, **request):
        if not self._pending:
            raise AssertionError("Имитатору не хватило заготовок: вызовов больше, чем ответов.")
        answer = self._pending.pop(0)
        self.exchanges.append(Exchange(deepcopy(answer), deepcopy(request)))
        if request.get("stream"):
            return iter(_stream_chunks(answer))
        return _completion(answer)


def _completion(answer):
    content = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _stream_chunks(answer):
    if isinstance(answer, str):
        yield _delta(content=answer)
        return
    if not isinstance(answer, dict):
        raise AssertionError("Заготовка потока — строка или описание вызова.")
    if answer.get("reasoning"):
        yield _delta(reasoning=answer["reasoning"])
    if "tools" in answer or "name" in answer:
        calls = answer["tools"] if "tools" in answer else [answer]
        for index, call in enumerate(calls):
            arguments = call.get("arguments", {})
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)
            yield _delta(
                tool_calls=[
                    _part(index, call["name"], arguments, call.get("id") or f"call-{index}")
                ]
            )
        return
    yield _delta(content=answer.get("content") or "")


def _delta(content="", reasoning="", tool_calls=None):
    delta = SimpleNamespace(
        content=content or None,
        reasoning_content=reasoning or None,
        tool_calls=tool_calls,
    )
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def _part(index, name, arguments, call_id):
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, id=call_id, function=function)
