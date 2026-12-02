"""Общие вещи для тестов.

Запись в `data/` здесь не происходит: каждый тест, которому нужен файл,
подменяет путь на временный каталог. Чтение снимков EIA и готовых моделей
остаётся с диска репозитория — это и есть проверяемые данные.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
from _pytest.nodeid import NodeId

REPO = Path(__file__).resolve().parent.parent


def pytest_collection_modifyitems(config, items):
    """В логе у теста имя из первой строки описания, не только имя функции."""
    for item in items:
        doc = getattr(item.obj, "__doc__", None) or ""
        title = doc.strip().splitlines()[0] if doc.strip() else ""
        if not title:
            raise RuntimeError(f"У теста {item.nodeid} нет имени в описании.")
        names = item._id.names
        if not names:
            continue
        named = names[:-1] + (f"{names[-1]} — {title}",)
        item._id = NodeId(path=item._id.path, names=named, params=item._id.params)


def pytest_report_teststatus(report, config):
    """Вместо PASSED и FAILED — слова, по которым видно исход."""
    if report.failed:
        return "failed", "F", "НЕ ПРОШЁЛ"
    if report.skipped:
        return "skipped", "s", "ПРОПУЩЕН"
    if report.when == "call" and report.passed:
        return "passed", ".", "ПРОШЁЛ"
    return None


def drain(generator):
    """Забирает события генератора и значение `return`."""
    events = []
    while True:
        try:
            events.append(next(generator))
        except StopIteration as stop:
            return events, stop.value


def pdf_bytes(text: str) -> bytes:
    """Одностраничный PDF с одной строкой латиницы. Кириллицу шрифт не несёт."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("ascii")
    bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, body in enumerate(bodies, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(bodies) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer<< /Size {len(bodies) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


@pytest.fixture(scope="session")
def ui():
    """Функции экрана без запуска виджетов.

    `set_page_config` — первая команда Streamlit внизу `frontend/app.py`.
    Она обрывает загрузку модуля: функции уже определены, боковая панель
    и чат не рисуются и сессии на диске не трогают.
    """
    import streamlit as st

    original = st.set_page_config

    def halt(*_args, **_kwargs):
        raise RuntimeError("stop-ui")

    st.set_page_config = halt
    path = REPO / "frontend" / "app.py"
    spec = importlib.util.spec_from_file_location("oilbaron_ui", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["oilbaron_ui"] = module
    try:
        spec.loader.exec_module(module)
    except RuntimeError as exc:
        if str(exc) != "stop-ui":
            raise
    finally:
        st.set_page_config = original
    return module
