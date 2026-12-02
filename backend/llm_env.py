"""Ключ и адрес модели из `.env`.

Имя провайдера здесь не зашито. Чат, оценка доменов и веб-поиск берут
одну пару: `LLM_API_KEY` и `LLM_BASE_URL`. Сменить endpoint — поменять
эти две строки, а не код и не имя переменной.

`LLM_BASE_URL` — тот же адрес, что уходит в `OpenAI(base_url=...)`.
Для DeepSeek это `https://api.deepseek.com`, без суффикса `/v1`.
"""

import os

API_KEY_ENV = "LLM_API_KEY"
BASE_URL_ENV = "LLM_BASE_URL"


def api_key() -> str:
    return os.environ.get(API_KEY_ENV, "").strip()


def base_url() -> str:
    return os.environ.get(BASE_URL_ENV, "").strip().rstrip("/")


def model_rows() -> list[tuple[str, str, str]]:
    """Строки `LLMS`: подпись, id модели, cut-off.

    Адрес и ключ в строке не повторяются: они общие для всего списка.
    """
    raw = os.environ.get("LLMS", "")
    rows: list[tuple[str, str, str]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) not in (2, 3):
            raise ValueError(
                "Каждая строка LLMS: подпись | id модели [| cut-off]. "
                f"Адрес — {BASE_URL_ENV}, ключ — {API_KEY_ENV}."
            )
        label, model = parts[:2]
        cutoff = parts[2] if len(parts) > 2 else ""
        if not label or not model:
            raise ValueError("В строке LLMS нужны подпись и id модели.")
        rows.append((label, model, cutoff))
    if not rows:
        raise ValueError("Список LLMS пуст. Добавьте хотя бы одну модель в .env.")
    return rows


def service_model() -> str:
    """Id модели для служебного вызова: строка `DEFAULT_LLM`, иначе первая в списке.

    Пустой список — пустая строка, а не ошибка: оценка доменов тогда
    просто не вызывает API.
    """
    try:
        rows = model_rows()
    except ValueError:
        return ""
    wanted = os.environ.get("DEFAULT_LLM", "").strip()
    for label, model, _cutoff in rows:
        if wanted and label == wanted:
            return model
    return rows[0][1]
