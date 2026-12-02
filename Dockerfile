# Чат аналитика. Образ тяжёлый: torch и faiss нужны поиску по отчётам и прогнозу.
FROM python:3.10-slim-bookworm

# Колесо faiss-cpu на slim ищет OpenMP в системе и само её не приносит.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.27 /uv /uvx /bin/

WORKDIR /app

# Сначала зависимости: правка кода не качает torch заново.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY . .

# Снимок векторов трёх открытых отчётов. Живой индекс с хоста в контекст не входит:
# в chunks.json может лежать текст закрытого PDF. Копирование после COPY . .
# кладёт снимок в базу, даже если на хосте индекса нет.
COPY data/report-index/index.faiss data/report-index/chunks.json data/report-index/index_meta.json data/documents/

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8501

# 0.0.0.0 — иначе порт контейнера снаружи не открывается.
# headless — нет вопроса про почту при первом старте.
# fileWatcherType none — в контейнере не за чем следить за файлами.
CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]
