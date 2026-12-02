#!/usr/bin/env bash
# Живой прогон сценариев из docs/scenarios.md.
# В ./scripts/test.sh не входит: здесь есть вызовы модели и поиска.
#   ./scripts/test_scenarios.sh
#   ./scripts/test_scenarios.sh 1 14

set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
exec uv run python -m scenario_tests "$@"
