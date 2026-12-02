"""Скрипты запуска держат контракт: uv локально, .env файлом в Docker."""

import json

from backend import documents
from backend.paths import REPO


def _commands(name: str) -> str:
    """Строки скрипта без комментариев: в них можно объяснить, чего скрипт не делает."""
    return _uncommented(f"scripts/{name}")


def _uncommented(path) -> str:
    text = (REPO / path).read_text(encoding="utf-8")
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


def test_docker_image_contains_preloaded_report_vectors():
    """Образ получает снимок векторов трёх открытых отчётов, не живой индекс с хоста"""
    docker = _uncommented("Dockerfile")
    ignore = _uncommented(".dockerignore")
    copy_all = docker.index("COPY . .")
    copy_index = docker.index(
        "COPY data/report-index/index.faiss data/report-index/chunks.json "
        "data/report-index/index_meta.json data/documents/"
    )
    assert copy_index > copy_all
    assert "data/documents/index.faiss" in ignore
    assert "data/documents/chunks.json" in ignore
    assert "data/documents/index_meta.json" in ignore
    for name in (
        "opec-momr-2026-10.pdf",
        "eia-steo-2026-11.pdf",
        "iea-weo-2025.pdf",
    ):
        assert f"!data/documents/{name}" in ignore


def test_report_index_snapshot_matches_bundled_pdfs():
    """Снимок для образа совпадает с тремя открытыми PDF и текущим размером чанка"""
    folder = REPO / "data" / "report-index"
    meta = json.loads((folder / "index_meta.json").read_text(encoding="utf-8"))
    assert documents._core(meta) == documents.fingerprint()
    chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
    assert meta["chunks"] > 0
    assert len(chunks) == meta["chunks"]
    assert {chunk["filename"] for chunk in chunks} == {item["filename"] for item in meta["files"]}
    assert (folder / "index.faiss").stat().st_size > 1_000_000
