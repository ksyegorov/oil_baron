#!/usr/bin/env bash
# Локальный чат одной командой из любой папки.
# Ставит зависимости из лока и открывает Streamlit. .venv активировать не нужно:
# процесс идёт через uv run, иначе streamlit может не найтись в PATH.
# Если .env нет, копируется пример и скрипт останавливается: пустой ключ
# не откроет список моделей. Уже заполненный .env не перезаписывается.
#   ./scripts/run.sh

set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "Нужен uv: https://docs.astral.sh/uv/" >&2
  exit 1
fi

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Создан .env из .env.example. Впишите LLM_API_KEY и LLM_BASE_URL и запустите снова." >&2
  exit 1
fi

uv sync
exec uv run streamlit run frontend/app.py
