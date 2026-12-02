#!/usr/bin/env bash
# Чат в Docker одной командой из любой папки.
# Собирает образ oil-baron (слой зависимостей берётся из кэша) и открывает порт 8501.
# .env с хоста монтируется в /app/.env только для чтения и в образ не копируется.
# --env-file не используется: многострочный LLMS режется по строкам,
# и список моделей не собирается.
#   ./scripts/run_docker.sh

set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v docker >/dev/null 2>&1; then
  echo "Нужен Docker." >&2
  exit 1
fi

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Создан .env из .env.example. Впишите LLM_API_KEY и LLM_BASE_URL и запустите снова." >&2
  exit 1
fi

docker build -t oil-baron .
exec docker run --rm -p 8501:8501 -v "$PWD/.env:/app/.env:ro" oil-baron
