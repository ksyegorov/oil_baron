"""Скрипты запуска держат контракт: uv локально, .env файлом в Docker."""

from backend.paths import REPO


def _commands(name: str) -> str:
    """Строки скрипта без комментариев: в них можно объяснить, чего скрипт не делает."""
    text = (REPO / "scripts" / name).read_text(encoding="utf-8")
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def test_local_run_syncs_and_starts_streamlit():
    """Локальный скрипт ставит зависимости и открывает чат через uv run"""
    text = _commands("run.sh")
    assert 'cd "$(dirname "$0")/.."' in text
    assert "uv sync" in text
    assert "uv run streamlit run frontend/app.py" in text
    assert ".env.example" in text


def test_docker_run_builds_and_mounts_env_readonly():
    """Docker-скрипт собирает образ и монтирует .env, не передаёт его через --env-file"""
    text = _commands("run_docker.sh")
    assert "docker build -t oil-baron ." in text
    assert '-v "$PWD/.env:/app/.env:ro"' in text
    assert "--env-file" not in text
    assert "8501:8501" in text
