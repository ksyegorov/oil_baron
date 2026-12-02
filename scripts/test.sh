#!/usr/bin/env bash
# Прогон тестов из корня репозитория.
# Живые сценарии сюда не входят: их запускает ./scripts/test_scenarios.sh
# Лишние аргументы уходят в pytest: ./scripts/test.sh tests/test_charts.py -k prepare

set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --group dev pytest "$@"
