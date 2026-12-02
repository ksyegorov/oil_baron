"""Каталог отчётов и нарезка страниц. Поиск идёт по одной короткой странице, не по большим PDF."""

import json
from datetime import date

import pytest

from backend import documents
from tests.conftest import pdf_bytes

PAGE = (
    "Brent crude stayed near eighty dollars while OPEC kept the quota unchanged. "
    "The report names the December balance and the Atlantic basin surplus."
)


@pytest.fixture
def library(tmp_path, monkeypatch):
    folder = tmp_path / "documents"
    folder.mkdir()
    monkeypatch.setattr(documents, "FILES_DIR", folder)
    monkeypatch.setattr(documents, "CATALOG_PATH", tmp_path / "documents.json")
    monkeypatch.setattr(documents, "INDEX_PATH", folder / "index.faiss")
    monkeypatch.setattr(documents, "CHUNKS_PATH", folder / "chunks.json")
    monkeypatch.setattr(documents, "META_PATH", folder / "index_meta.json")
    documents._index_cache = None
    yield folder
    documents._index_cache = None


def test_chunk_size_and_filename_rules():
    """Размер фрагмента и имя файла ограничены"""
    assert documents.parse_chunk_size(documents.DEFAULT_CHUNK) == documents.DEFAULT_CHUNK
    with pytest.raises(ValueError):
        documents.parse_chunk_size(10)
    assert documents._safe_filename("../отчёт.pdf").endswith(".pdf")
    assert "/" not in documents._safe_filename("../отчёт.pdf")
    assert documents._clamp_k("нет") == documents.DEFAULT_K
    assert documents._clamp_k(10_000) == documents.MAX_K
    assert documents._clean_text("a \t \n\n\n b\xa0c") == "a\n\nb c"


def test_long_page_is_cut_on_a_space_with_overlap():
    """Длинная страница режется по пробелу с перекрытием"""
    text = " ".join(f"word{i}" for i in range(400))
    pieces = documents._split_text(text, size=200, overlap=20)
    assert len(pieces) > 1
    assert all(len(piece) >= documents.MIN_PIECE for piece in pieces)
    assert documents._split_text("коротко", 200, 20) == []


def test_upload_edits_and_empty_search(library):
    """Загрузка, правка и пустой поиск не трогают чужие PDF"""
    with pytest.raises(ValueError, match="не PDF"):
        documents.add_upload("note.txt", b"hello")
    added, errors = documents.add_uploads(
        [("report.pdf", pdf_bytes(PAGE)), ("broken.pdf", b"%PDF-not-really")]
    )
    assert errors and not any(item.filename == "broken.pdf" for item in added)
    assert added[0].pages == 1
    assert documents.tool_enabled()
    assert documents.search("", 3)["note"] == "Пустой запрос."

    documents.apply_edits(
        [{"filename": added[0].filename, "title": "MOMR", "enabled": False, "published": "2024-10-01"}],
        [],
    )
    assert documents.published_map()[added[0].id] == "2024-10-01"
    assert documents.search("Brent", 3)["fragments"] == []
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        documents.apply_edits(
            [{"filename": added[0].filename, "title": "MOMR", "enabled": True, "published": "вчера"}],
            [],
        )
    removed = documents.apply_edits([], [added[0].filename])
    assert removed is True
    assert documents.read_catalog().documents == []


def test_search_finds_the_sentence_on_the_page(library):
    """Поиск находит фразу на странице отчёта"""
    weights = documents.MODEL_DIR / "model.safetensors"
    if not weights.is_file():
        pytest.skip("нет локальных весов rubert-mini-retriever")
    document = documents.add_upload("report.pdf", pdf_bytes(PAGE), doc_id="report")
    documents.apply_edits(
        [{"filename": document.filename, "title": "Отчёт", "enabled": True, "published": "2024-10-01"}],
        [],
    )
    report = documents.ensure_index()
    assert report["rebuilt"] is True
    assert report["chunks"] >= 1
    found = documents.search("OPEC quota", k=2)
    assert found["fragments"]
    assert found["fragments"][0]["page"] == 1
    assert "OPEC" in found["fragments"][0]["text"]
    assert "название документа" in found["note"]
    again = documents.ensure_index()
    assert again["rebuilt"] is False
    encoded = json.loads(documents.search_result_json(found))
    assert encoded["fragments"][0]["document_id"] == "report"


def test_search_until_skips_a_future_report_and_one_without_a_date(library):
    """На дату отсечки будущий отчёт и отчёт без даты не ищутся"""
    future = documents.add_upload("future.pdf", pdf_bytes(PAGE), doc_id="future")
    blank = documents.add_upload("blank.pdf", pdf_bytes(PAGE), doc_id="blank")
    documents.apply_edits(
        [
            {"filename": future.filename, "title": "Поздний", "enabled": True, "published": "2024-12-01"},
            {"filename": blank.filename, "title": "Без даты", "enabled": True, "published": ""},
        ],
        [],
    )
    found = documents.search("OPEC quota", k=3, until=date(2024, 6, 15))
    assert found["fragments"] == []
    assert found["note"] == "Нет включённых документов."


def test_search_until_keeps_a_report_published_before_the_cutoff(library):
    """На дату отсечки находится только уже опубликованный отчёт"""
    weights = documents.MODEL_DIR / "model.safetensors"
    if not weights.is_file():
        pytest.skip("нет локальных весов rubert-mini-retriever")
    early = documents.add_upload("early.pdf", pdf_bytes(PAGE), doc_id="early")
    future = documents.add_upload("future.pdf", pdf_bytes(PAGE), doc_id="future")
    documents.apply_edits(
        [
            {"filename": early.filename, "title": "Ранний", "enabled": True, "published": "2024-01-01"},
            {"filename": future.filename, "title": "Поздний", "enabled": True, "published": "2024-12-01"},
        ],
        [],
    )
    documents.ensure_index()
    found = documents.search("OPEC quota", k=5, until=date(2024, 6, 15))
    assert [fragment["title"] for fragment in found["fragments"]] == ["Ранний"]


def test_tool_lists_enabled_titles(library):
    """Описание функции перечисляет включённые отчёты"""
    document = documents.add_upload("report.pdf", pdf_bytes(PAGE))
    tool = documents.search_tool()
    assert tool["function"]["name"] == "search_documents"
    assert document.title in tool["function"]["description"]
    assert documents.index_is_stale()
    assert documents.stats()["stale"] is True


def _plant_snapshot(folder, meta: dict, marker: bytes = b"snapshot-index") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.faiss").write_bytes(marker)
    (folder / "chunks.json").write_text("[]", encoding="utf-8")
    payload = {**meta, "chunks": 4, "empty": [], "missing": []}
    (folder / "index_meta.json").write_text(json.dumps(payload), encoding="utf-8")


def test_matching_snapshot_is_copied_instead_of_rebuilt(library, tmp_path, monkeypatch):
    """Снимок с тем же отпечатком становится базой, векторы не считаются"""
    documents.add_upload("report.pdf", pdf_bytes(PAGE), doc_id="report")
    snapshot = tmp_path / "report-index"
    _plant_snapshot(snapshot, documents.fingerprint())
    monkeypatch.setattr(documents, "SNAPSHOT_DIR", snapshot)

    def fail_rebuild():
        raise AssertionError("векторы считать не нужно")

    monkeypatch.setattr(documents, "_rebuild", fail_rebuild)
    assert documents.index_is_stale() is False
    report = documents.ensure_index()
    assert report["rebuilt"] is False
    assert report["chunks"] == 4
    assert (library / "index.faiss").read_bytes() == b"snapshot-index"
    assert documents.stats()["chunks"] == 4


def test_snapshot_replaces_a_stale_index_when_files_match_again(library, tmp_path, monkeypatch):
    """Устаревшая база заменяется снимком, если PDF снова совпали с ним"""
    documents.add_upload("report.pdf", pdf_bytes(PAGE), doc_id="report")
    stale = {**documents.fingerprint(), "chunk_size": documents.DEFAULT_CHUNK + 100, "chunks": 1}
    (library / "index.faiss").write_bytes(b"old")
    (library / "chunks.json").write_text("[]", encoding="utf-8")
    (library / "index_meta.json").write_text(json.dumps(stale), encoding="utf-8")
    snapshot = tmp_path / "report-index"
    _plant_snapshot(snapshot, documents.fingerprint(), marker=b"fresh")
    monkeypatch.setattr(documents, "SNAPSHOT_DIR", snapshot)
    assert documents.index_is_stale() is False
    assert (library / "index.faiss").read_bytes() == b"fresh"


def test_current_index_is_not_replaced_by_the_snapshot(library, tmp_path, monkeypatch):
    """Готовая база с тем же отпечатком не затирается снимком"""
    documents.add_upload("report.pdf", pdf_bytes(PAGE), doc_id="report")
    meta = {**documents.fingerprint(), "chunks": 1, "empty": [], "missing": []}
    (library / "index.faiss").write_bytes(b"live")
    (library / "chunks.json").write_text("[]", encoding="utf-8")
    (library / "index_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    snapshot = tmp_path / "report-index"
    _plant_snapshot(snapshot, documents.fingerprint(), marker=b"snapshot")
    monkeypatch.setattr(documents, "SNAPSHOT_DIR", snapshot)
    assert documents.index_is_stale() is False
    assert (library / "index.faiss").read_bytes() == b"live"


def test_snapshot_is_ignored_when_the_files_differ(library, tmp_path, monkeypatch):
    """Чужой отпечаток снимка не подменяет базу"""
    documents.add_upload("report.pdf", pdf_bytes(PAGE), doc_id="report")
    meta = documents.fingerprint()
    meta["files"][0]["sha256"] = "0" * 64
    snapshot = tmp_path / "report-index"
    _plant_snapshot(snapshot, meta)
    monkeypatch.setattr(documents, "SNAPSHOT_DIR", snapshot)
    assert documents.index_is_stale() is True
    assert not (library / "index.faiss").exists()


def test_broken_snapshot_leaves_the_index_stale(library, tmp_path, monkeypatch):
    """Битый снимок не мешает признать базу устаревшей"""
    documents.add_upload("report.pdf", pdf_bytes(PAGE), doc_id="report")
    snapshot = tmp_path / "report-index"
    snapshot.mkdir()
    (snapshot / "index.faiss").write_bytes(b"broken")
    (snapshot / "chunks.json").write_text("[]", encoding="utf-8")
    (snapshot / "index_meta.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr(documents, "SNAPSHOT_DIR", snapshot)
    assert documents.index_is_stale() is True
    assert not (library / "index.faiss").exists()
