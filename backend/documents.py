"""Дополнительные источники: PDF-отчёты и поиск по ним.

Агент видит отчёты только через функцию `search_documents`. Цепочка такая:

1. Из PDF достаётся текст постранично. Страница — единица ссылки, поэтому
   фрагмент не перелезает на соседнюю: в ответе можно честно назвать страницу.
2. Страница режется на куски длины `chunk_size` из `data/documents.json`.
3. Локальная модель `models/rubert-mini-retriever` превращает кусок в вектор.
   Модель читает не больше 512 токенов; кусок длиннее режется ещё раз, чтобы
   хвост не пропал при усечении.
4. Векторы лежат в FAISS (`IndexFlatIP`). Они нормированы, поэтому скалярное
   произведение — это косинусная близость, и поиск точный: отчётов мало,
   приблизительный индекс ничего не ускорит.
5. Модель сама выбирает `k` — сколько фрагментов вернуть. Выключенный документ
   из базы не удаляется: флажок фильтрует выдачу, и пересчитывать векторы
   не нужно. Пересчёт запускается, когда меняется размер чанка или сам файл.
   Если состав файлов совпадает со снимком в `data/report-index/`, готовые
   векторы копируются в рабочую базу, и модель эмбеддингов не запускается.

Закрытый отчёт считается на этой машине. В API уходит только текст найденных
фрагментов, уже после запроса агента, а не весь документ.
"""

import hashlib
import json
import os
import re
import shutil

# torch и faiss на macOS приносят каждый свою копию OpenMP. Без этого
# флажка процесс останавливается на первом поиске, когда обе копии
# инициализируются. Сборку базы это не ломает: там faiss только пишет файл.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from . import cutoff_gate
from .claims import CONTRACT as NUMBER_CONTRACT
from .paths import REPO as ROOT

CATALOG_PATH = ROOT / "data" / "documents.json"
FILES_DIR = ROOT / "data" / "documents"
INDEX_PATH = FILES_DIR / "index.faiss"
CHUNKS_PATH = FILES_DIR / "chunks.json"
META_PATH = FILES_DIR / "index_meta.json"
# Готовые векторы трёх открытых отчётов. Живой индекс рядом с PDF в git не
# входит: после загрузки закрытого файла в нём лежит чужой текст. Снимок
# описывает только файлы из репозитория и подставляется, когда отпечаток совпал.
SNAPSHOT_DIR = ROOT / "data" / "report-index"
_SNAPSHOT_FILES = ("index.faiss", "chunks.json", "index_meta.json")
MODEL_DIR = ROOT / "models" / "rubert-mini-retriever"
MODEL_ID = "sergeyzh/rubert-mini-retriever"

# Символы, не токены: в интерфейсе размер читается без словаря модели.
# Ниже 200 фрагмент почти ничего не говорит, выше 2000 русский текст
# уже не влезает в окно модели и его пришлось бы резать на каждом шаге.
DEFAULT_CHUNK = 1000
MIN_CHUNK = 200
MAX_CHUNK = 2000
MIN_PIECE = 60
DEFAULT_K = 5
MAX_K = 20
EMBED_BATCH = 8
CITATION_NOTE = (
    "Цифру из фрагмента поставь тегом fact: ref вида doc:id:страница, "
    "id и страница — из полей фрагмента. Название, имя файла и адрес в текст не копируй. "
    "Экран поставит знак *: по наведению видны имя файла и страница, нажатие ничего не открывает. "
    "Нет числа в поле text — нет этой цифры в ответе. "
    + NUMBER_CONTRACT
)

_lock = threading.RLock()
_tokenizer = None
_model = None
_index_cache: tuple[str, object, list] | None = None


@dataclass
class Document:
    id: str
    title: str
    filename: str
    enabled: bool = True
    pages: int = 0
    added: str = ""
    source_url: str = ""
    published: str = ""


@dataclass
class Catalog:
    chunk_size: int
    documents: list[Document]


def read_catalog() -> Catalog:
    if not CATALOG_PATH.exists():
        return Catalog(DEFAULT_CHUNK, [])
    data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    documents = [Document(**item) for item in data.get("documents", [])]
    return Catalog(parse_chunk_size(data.get("chunk_size", DEFAULT_CHUNK)), documents)


def write_catalog(catalog: Catalog) -> None:
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "chunk_size": catalog.chunk_size,
        "documents": [asdict(document) for document in catalog.documents],
    }
    _write_text(CATALOG_PATH, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def parse_chunk_size(value) -> int:
    try:
        size = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Размер чанка должен быть числом от {MIN_CHUNK} до {MAX_CHUNK}"
        ) from exc
    if not MIN_CHUNK <= size <= MAX_CHUNK:
        raise ValueError(f"Размер чанка должен быть от {MIN_CHUNK} до {MAX_CHUNK} символов")
    return size


def write_chunk_size(size: int) -> None:
    catalog = read_catalog()
    catalog.chunk_size = parse_chunk_size(size)
    write_catalog(catalog)


def add_uploads(files: list[tuple[str, bytes]]) -> tuple[list[Document], list[str]]:
    """Кладёт PDF в `data/documents` и дописывает их в каталог.

    Ошибка одного файла не откатывает остальные: пользователь видит, какой
    именно документ не принят.
    """
    added: list[Document] = []
    errors: list[str] = []
    for name, data in files:
        try:
            added.append(add_upload(name, data))
        except ValueError as exc:
            errors.append(f"{name}: {exc}")
    return added, errors


def add_upload(name: str, data: bytes, source_url: str = "", doc_id: str = "") -> Document:
    if not data.startswith(b"%PDF-"):
        raise ValueError("это не PDF")
    filename = _unique_filename(_safe_filename(name))
    path = FILES_DIR / filename
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    try:
        pages, title = _pdf_info(path)
    except ValueError:
        path.unlink(missing_ok=True)
        raise
    document = Document(
        id=doc_id or uuid.uuid4().hex,
        title=title or Path(filename).stem.replace("-", " "),
        filename=filename,
        pages=pages,
        added=date.today().isoformat(),
        source_url=source_url,
    )
    catalog = read_catalog()
    catalog.documents.append(document)
    write_catalog(catalog)
    return document


def apply_edits(rows: list[dict], delete_filenames: list[str]) -> bool:
    """Обновляет названия и флажки. Возвращает True, если файл удалён с диска.

    Удаление меняет состав базы, поэтому индекс нужно пересобрать. Снятие
    флажка «В поиске» состав файлов не меняет.
    """
    catalog = read_catalog()
    edits = {str(row.get("filename")): row for row in rows}
    removed = {name for name in delete_filenames if name}
    kept: list[Document] = []
    for document in catalog.documents:
        if document.filename in removed:
            continue
        row = edits.get(document.filename)
        if row:
            title = str(row.get("title") or "").strip()
            document.title = title or document.title
            document.enabled = bool(row.get("enabled"))
            if "published" in row:
                published = str(row.get("published") or "").strip()
                if published and cutoff_gate.parse_cutoff(published) is None:
                    raise ValueError(
                        f"Дата публикации «{document.title}» должна быть в виде YYYY-MM-DD."
                    )
                document.published = published[:10] if published else ""
        kept.append(document)
    catalog.documents = kept
    write_catalog(catalog)
    deleted = False
    for filename in removed:
        path = FILES_DIR / filename
        if path.is_file():
            path.unlink()
            deleted = True
    return deleted


def published_map() -> dict[str, str]:
    return {document.id: document.published for document in read_catalog().documents}


def tool_enabled() -> bool:
    return any(
        document.enabled and (FILES_DIR / document.filename).is_file()
        for document in read_catalog().documents
    )


def fingerprint(catalog: Catalog | None = None) -> dict:
    """От чего зависит база: модель, размер чанка и байты файлов.

    Флажок «В поиске» и название сюда не входят. Иначе каждая правка подписи
    заново считала бы все векторы.
    """
    catalog = catalog or read_catalog()
    files = []
    for document in catalog.documents:
        path = FILES_DIR / document.filename
        if not path.is_file():
            continue
        files.append(
            {
                "id": document.id,
                "filename": document.filename,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return {"model": MODEL_ID, "chunk_size": catalog.chunk_size, "files": files}


def index_is_stale() -> bool:
    """База устарела, если файлов индекса нет или отпечаток не совпал.

    Перед этим подставляется снимок из репозитория, когда он описывает те же
    PDF. Свежий клон тогда не считает векторы трёх открытых отчётов.
    """
    with _lock:
        current = fingerprint()
        if _live_index_files_ready() and _read_core(META_PATH, required=True) == current:
            return False
        snapshot_meta = SNAPSHOT_DIR / "index_meta.json"
        if _snapshot_files_ready() and _read_core(snapshot_meta, required=False) == current:
            _copy_snapshot()
            return False
        return True


def ensure_index() -> dict:
    """Пересобирает базу, если размер чанка или файлы разошлись с индексом.

    Совпадение со снимком в `data/report-index/` сюда не доходит: `index_is_stale`
    уже скопировал готовые векторы, и `rebuilt` остаётся False.
    """
    with _lock:
        if not index_is_stale():
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            return {
                "chunks": meta.get("chunks", 0),
                "rebuilt": False,
                "empty": meta.get("empty", []),
                "missing": meta.get("missing", []),
            }
        report = _rebuild()
        report["rebuilt"] = True
        return report


def stats() -> dict:
    catalog = read_catalog()
    stale = index_is_stale()
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    return {
        "model": MODEL_ID,
        "chunk_size": catalog.chunk_size,
        "documents": len(catalog.documents),
        "chunks": None if stale else meta.get("chunks", 0),
        "stale": stale,
        "empty": [] if stale else meta.get("empty", []),
        "missing": [] if stale else meta.get("missing", []),
    }


def _document_enabled(document: Document, until: date | None) -> bool:
    if not document.enabled:
        return False
    if until is None:
        return True
    if not document.published:
        return False
    try:
        published = date.fromisoformat(document.published[:10])
    except ValueError:
        return False
    return published <= until


def search(query: str, k: int = DEFAULT_K, until: date | None = None) -> dict:
    """Возвращает `k` ближайших фрагментов включённых документов.

    `k` приходит от агента. Просим у FAISS все векторы и уже потом выкидываем
    выключенные документы: корпус — это отчёты, не веб, и так флажок не
    заставляет пересчитывать базу.
    """
    query = query.strip()
    k = _clamp_k(k)
    catalog = read_catalog()
    enabled = {
        document.id
        for document in catalog.documents
        if _document_enabled(document, until)
    }
    titles = {document.id: document.title for document in catalog.documents}
    urls = {document.id: document.source_url for document in catalog.documents}
    published = {document.id: document.published for document in catalog.documents}
    if not query:
        return _empty_search(query, k, "Пустой запрос.")
    if not enabled:
        return _empty_search(query, k, "Нет включённых документов.")
    with _lock:
        ensure_index()
        index, chunks = _load_index()
        if index.ntotal == 0:
            return _empty_search(query, k, "В документах нет текстового слоя.")
        vector = _embed([query])
        scores, ids = index.search(vector, index.ntotal)
    fragments = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        chunk = chunks[int(idx)]
        if chunk["document_id"] not in enabled:
            continue
        doc_id = chunk["document_id"]
        fragments.append(
            {
                "document_id": doc_id,
                "title": titles.get(doc_id, chunk["filename"]),
                "filename": chunk["filename"],
                "page": chunk["page"],
                "source_url": urls.get(doc_id, ""),
                # Дата из каталога едет с фрагментом: сторож сравнивает её и не ищет отчёт второй раз.
                "published": published.get(doc_id, ""),
                "score": round(float(score), 3),
                "text": chunk["text"],
            }
        )
        if len(fragments) == k:
            break
    note = CITATION_NOTE if fragments else "По запросу ничего не найдено. Не выдумывай содержание отчётов."
    return {"query": query, "k": k, "fragments": fragments, "note": note}


def search_tool() -> dict:
    """Описание функции `search_documents` для модели в формате OpenAI tools."""
    titles = ", ".join(
        document.title for document in read_catalog().documents if document.enabled
    )
    return {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Ищет фрагменты аналитических отчётов в PDF, которые пользователь "
                f"загрузил в дополнительные источники: {titles}. "
                "Это не лента новостей, а длинные отчёты: балансы, сценарии, обзоры. "
                "Один вызов на ответ, когда нужна цифра, таблица или формулировка из этих документов. "
                "Повторный — только если в фрагментах нет нужной цифры. "
                "Третий вызов за ответ не выполняется: функция вернёт ошибку, "
                "и отвечать нужно по уже найденным фрагментам. "
                "Параметр k — сколько фрагментов вернуть: 3–5 для одного факта, "
                "8–12, когда нужно свести несколько мест отчёта. "
                "В ответе пользователю цифру фрагмента ставь тегом fact "
                "с ref doc:id:страница из результата. "
                "Не добавляй цифры отчёта, которых нет во фрагментах."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "О чём искать. Можно сразу на русском и английском, "
                            "например: «спрос на нефть oil demand 2026»."
                        ),
                    },
                    "k": {
                        "type": "integer",
                        "description": (
                            f"Сколько ближайших фрагментов вернуть, от 1 до {MAX_K}. "
                            "Мало — точный факт, больше — сопоставление нескольких мест."
                        ),
                    },
                },
                "required": ["query", "k"],
            },
        },
    }


def search_result_json(result: dict) -> str:
    """Результат поиска в виде, который уходит модели в сообщении `tool`."""
    return json.dumps(result, ensure_ascii=False)


def _rebuild() -> dict:
    catalog = read_catalog()
    chunks: list[dict] = []
    empty: list[str] = []
    missing: list[str] = []
    tokenizer = None
    for document in catalog.documents:
        path = FILES_DIR / document.filename
        if not path.is_file():
            missing.append(document.filename)
            continue
        texts = _page_texts(path)
        document.pages = len(texts)
        if tokenizer is None and any(texts):
            tokenizer = _load_tokenizer()
        pieces = _chunk_pages(texts, catalog.chunk_size, tokenizer) if tokenizer else []
        if not pieces:
            empty.append(document.filename)
            continue
        for page, text in pieces:
            chunks.append(
                {
                    "document_id": document.id,
                    "filename": document.filename,
                    "page": page,
                    "text": text,
                }
            )
    write_catalog(catalog)
    vectors = _embed([chunk["text"] for chunk in chunks], progress=True) if chunks else None
    meta = {
        **fingerprint(catalog),
        "chunks": len(chunks),
        "empty": empty,
        "missing": missing,
    }
    _write_index(vectors, chunks, meta)
    return {"chunks": len(chunks), "empty": empty, "missing": missing}


def _chunk_pages(pages: list[str], size: int, tokenizer) -> list[tuple[int, str]]:
    overlap = min(200, size // 5)
    pieces: list[tuple[int, str]] = []
    for number, text in enumerate(pages, start=1):
        for piece in _split_text(text, size, overlap):
            # Окно модели — 512 токенов вместе со служебными. Хвост, который
            # токенизатор отрежет, поиском уже не найти, поэтому режем заранее
            # и сохраняем тот текст, который реально попадёт в вектор.
            for fitted in _fit_window(piece, tokenizer, _max_length()):
                if len(fitted) >= MIN_PIECE:
                    pieces.append((number, fitted))
    return pieces


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) < MIN_PIECE:
        return []
    if len(text) <= size:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = window.rfind("\n")
            if cut < size // 2:
                cut = window.rfind(" ")
            if cut >= size // 2:
                end = start + cut
        piece = text[start:end].strip()
        if len(piece) >= MIN_PIECE:
            pieces.append(piece)
        if end >= len(text):
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return pieces


def _fit_window(text: str, tokenizer, limit: int) -> list[str]:
    if len(tokenizer.encode(text, add_special_tokens=True)) <= limit:
        return [text]
    if len(text) < 80:
        return [text]
    mid = len(text) // 2
    space = text.rfind(" ", 0, mid)
    if space < len(text) // 4:
        space = mid
    left = text[:space].strip()
    right = text[space:].strip()
    if not left or not right:
        return [text]
    return _fit_window(left, tokenizer, limit) + _fit_window(right, tokenizer, limit)


def _embed(texts: list[str], progress: bool = False):
    import numpy as np
    import torch

    tokenizer = _load_tokenizer()
    model = _load_model()
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=_max_length(),
            return_tensors="pt",
        )
        with torch.no_grad():
            hidden = model(**encoded).last_hidden_state
        pooled = _pool(hidden, encoded["attention_mask"])
        vectors.append(pooled.float().cpu().numpy())
        if progress:
            done = min(start + EMBED_BATCH, len(texts))
            print(f"векторизация {done}/{len(texts)}", flush=True)
    matrix = np.ascontiguousarray(np.vstack(vectors), dtype="float32")
    # 2_Normalize у исходной модели — отдельный шаг без весов: вектор
    # приводится к длине 1. Тогда скалярное произведение в FAISS равно косинусу.
    _normalize(matrix)
    return matrix


def _pool(hidden, attention_mask):
    """CLS или среднее по токенам — как записано в `1_Pooling/config.json`.

    Берётся последний скрытый слой, а не `pooler_output`: у этой модели нет
    отдельной обученной головы над CLS, только сам вектор первого токена.
    """
    if _pooling_mode() == "cls":
        return hidden[:, 0]
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)
    return summed / counts


def _import_faiss():
    """faiss после torch.

    На macOS оба тащат OpenMP. Если faiss загрузился первым, следующий
    import torch роняет процесс. Сборка базы вызывает torch раньше и
    поэтому жива; поиск читает индекс первым и без этого порядка падает.
    """
    import torch  # noqa: F401

    import faiss

    return faiss


def _write_index(vectors, chunks: list[dict], meta: dict) -> None:
    faiss = _import_faiss()

    FILES_DIR.mkdir(parents=True, exist_ok=True)
    dim = int(vectors.shape[1]) if vectors is not None else _embedding_dim()
    index = faiss.IndexFlatIP(dim)
    if vectors is not None and len(chunks):
        index.add(vectors)
    tmp_index = INDEX_PATH.with_suffix(".tmp")
    faiss.write_index(index, str(tmp_index))
    tmp_index.replace(INDEX_PATH)
    _write_text(CHUNKS_PATH, json.dumps(chunks, ensure_ascii=False))
    _write_text(META_PATH, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    global _index_cache
    _index_cache = None


def _load_index():
    global _index_cache
    faiss = _import_faiss()

    marker = META_PATH.read_text(encoding="utf-8")
    if _index_cache and _index_cache[0] == marker:
        return _index_cache[1], _index_cache[2]
    index = faiss.read_index(str(INDEX_PATH))
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    _index_cache = (marker, index, chunks)
    return index, chunks


def _silence_vision_aliases() -> None:
    """Служебные имена алиасов не импортируют torchvision.

    transformers 5 при загрузке кладёт в sys.modules пустые модули
    совместимости: ``image_processing_utils_fast`` и
    ``models.*.image_processing_*_fast``. Своего ``__path__`` у них нет,
    ``__file__`` специально равен None. Любое другое имя уходит в
    ``__getattr__`` и открывает настоящий модуль. У процессоров картинок
    этот модуль сразу делает ``import torchvision``.

    Сторож Streamlit на каждом обходе вызывает ``hasattr(module, "__path__")``.
    ``hasattr`` глотает только ``AttributeError``. ``ModuleNotFoundError``
    из отсутствующего torchvision пролетает наружу, и в терминал падает
    трассировка на каждый алиас — их больше ста. Поиску по PDF и прогнозу
    Chronos эти модули не нужны.

    Для имён вида ``__path__`` ``__getattr__`` теперь поднимает
    ``AttributeError``, и сторож идёт дальше. Обычное имя по-прежнему
    уходит в исходный алиас. Повторное исполнение ``__init__.py``
    заглушку стирает; его закрывает ``_guard_transformers_reimport``.
    """
    import sys

    def skip_dunder(original):
        def __getattr__(name):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return original(name)

        __getattr__._skips_dunder = True
        return __getattr__

    for name, module in list(sys.modules.items()):
        if module is None or not name.startswith("transformers"):
            continue
        original = module.__dict__.get("__getattr__")
        if original is None or getattr(original, "_skips_dunder", False):
            continue
        # Признак алиаса из _create_module_alias: файла нет нарочно,
        # чтобы hasattr(__file__) не открывал целевой модуль.
        if module.__dict__.get("__file__", "missing") is not None:
            continue
        module.__getattr__ = skip_dunder(original)
    _guard_transformers_reimport()


def _guard_transformers_reimport() -> None:
    """Повторный заход в ``transformers/__init__.py`` снова закрывает алиасы.

    ``processing_utils`` при первой загрузке вызывает
    ``direct_transformers_import``. Та функция исполняет ``__init__.py``
    ещё раз, мимо обычного импорта, и заново кладёт алиасы ``*_fast``
    в ``sys.modules``. Заглушка с первого импорта при этом пропадает.
    Так делают и поиск, и Chronos: ``modeling_bert`` и T5 оба тянут
    ``processing_utils``.

    Обёртка вешается сразу после первого импорта. ``transformers.utils``
    к этому моменту уже скопировал исходную функцию к себе: именно её
    потом берёт ``processing_utils``. Поэтому меняется имя и там, и в
    ``import_utils``. После второго исполнения алиасы закрываются опять.
    """
    import sys

    source = sys.modules.get("transformers.utils.import_utils")
    if source is None:
        return
    current = source.direct_transformers_import
    if not getattr(current, "_silences_vision_aliases", False):

        def wrapped(path, file="__init__.py", original=current):
            try:
                return original(path, file)
            finally:
                _silence_vision_aliases()

        wrapped._silences_vision_aliases = True
        current = wrapped

    # Пакет utils и уже загруженный processing_utils держат свою копию
    # имени. Пока там исходная функция, повторный заход заглушку сотрёт.
    for module_name in (
        "transformers.utils.import_utils",
        "transformers.utils",
        "transformers.processing_utils",
    ):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        if getattr(getattr(module, "direct_transformers_import", None), "_silences_vision_aliases", False):
            continue
        module.direct_transformers_import = current


def _install_vision_alias_guard() -> None:
    """Закрывает алиасы, как только ``transformers`` закончил загружаться.

    Поиск вызывает ``_silence_vision_aliases`` сразу после своего импорта.
    Этого мало: класс модели грузится позже и через ``processing_utils``
    исполняет пакет ещё раз. Крючок успевает повесить обёртку до этого.
    Сторож обходит ``sys.modules`` после конца скрипта. Если заглушки
    к тому моменту нет, каждый зрительный ``*_fast`` печатает
    ``No module named 'torchvision'``.

    Крючок стоит на ``sys.meta_path``. Чужое имя он не трогает. Для
    ``transformers`` подменяет загрузчик: пакет исполняется как обычно,
    затем алиасы закрываются — ещё внутри импорта.

    Повторный заход (сторож перечитал этот файл) второй крючок не вешает,
    но заглушку обновляет. Пакет мог загрузиться раньше, чем крючок
    появился в процессе.
    """
    import importlib.machinery
    import sys

    if any(getattr(finder, "_guards_vision_aliases", False) for finder in sys.meta_path):
        _silence_vision_aliases()
        return

    class _Loader:
        _guards_vision_aliases = True

        def __init__(self, inner):
            self._inner = inner

        def create_module(self, spec):
            create = getattr(self._inner, "create_module", None)
            if create is None:
                return None
            return create(spec)

        def exec_module(self, module):
            try:
                self._inner.exec_module(module)
            finally:
                _silence_vision_aliases()

    class _Finder:
        _guards_vision_aliases = True

        def find_spec(self, fullname, path, target=None):
            if fullname != "transformers":
                return None
            # PathFinder ищет пакет в sys.path сам. На время вызова крючок
            # убирается, иначе следующий find_spec снова зайдёт сюда.
            sys.meta_path.remove(self)
            try:
                spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            if getattr(spec.loader, "_guards_vision_aliases", False):
                return spec
            spec.loader = _Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, _Finder())
    if "transformers" in sys.modules:
        _silence_vision_aliases()


# Раньше любого поиска и прогноза: frontend/app.py импортирует этот модуль при старте.
_install_vision_alias_guard()


def _load_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from transformers import AutoTokenizer

        _silence_vision_aliases()
        _require_model()
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    return _tokenizer


def _load_model():
    global _model
    if _model is None:
        import torch
        from transformers import AutoModel

        _silence_vision_aliases()
        _require_model()
        # На диске веса float16, чтобы файл прошёл лимит git. Считаем в float32:
        # на CPU половинная точность для этого BERT не нужна и местами медленнее.
        _model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True).float().eval()
        torch.set_grad_enabled(False)
    return _model


def _require_model() -> None:
    if not (MODEL_DIR / "config.json").is_file() or not (MODEL_DIR / "model.safetensors").is_file():
        raise FileNotFoundError(
            "В репозитории нет модели models/rubert-mini-retriever. "
            "Веса должны лежать рядом с кодом, поиск в интернет за ними не ходит."
        )


def _pooling_mode() -> str:
    data = json.loads((MODEL_DIR / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
    if data.get("pooling_mode_cls_token"):
        return "cls"
    if data.get("pooling_mode_mean_tokens"):
        return "mean"
    raise ValueError("В 1_Pooling/config.json не задан CLS или mean pooling")


def _max_length() -> int:
    path = MODEL_DIR / "sentence_bert_config.json"
    if not path.exists():
        return 512
    return int(json.loads(path.read_text(encoding="utf-8")).get("max_seq_length") or 512)


def _embedding_dim() -> int:
    data = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    return int(data["hidden_size"])


def _normalize(matrix) -> None:
    import numpy as np

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    matrix /= norms


def _pdf_info(path: Path) -> tuple[int, str]:
    reader = _reader(path)
    title = ""
    if reader.metadata and reader.metadata.title:
        title = str(reader.metadata.title).replace("\x00", "").strip()[:200]
    return len(reader.pages), title


def _page_texts(path: Path) -> list[str]:
    return [_clean_text(page.extract_text() or "") for page in _reader(path).pages]


def _reader(path: Path):
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ValueError(f"PDF не читается: {exc}") from exc
    if reader.is_encrypted:
        raise ValueError("PDF закрыт паролем")
    if not reader.pages:
        raise ValueError("в PDF нет страниц")
    return reader


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\xa0", " ").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _safe_filename(name: str) -> str:
    name = Path(name).name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f/]", "", name).strip()
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return (name or "document.pdf")[:180]


def _unique_filename(name: str) -> str:
    candidate = name
    stem = Path(name).stem
    suffix = Path(name).suffix
    number = 2
    while (FILES_DIR / candidate).exists():
        candidate = f"{stem}-{number}{suffix}"
        number += 1
    return candidate


def _clamp_k(value) -> int:
    try:
        k = int(value)
    except (TypeError, ValueError):
        k = DEFAULT_K
    return min(MAX_K, max(1, k))


def _empty_search(query: str, k: int, note: str) -> dict:
    return {"query": query, "k": k, "fragments": [], "note": note}


def _core(meta: dict) -> dict:
    return {
        "model": meta.get("model"),
        "chunk_size": meta.get("chunk_size"),
        "files": meta.get("files"),
    }


def _read_core(path: Path, *, required: bool) -> dict | None:
    """Отпечаток из meta-файла.

    Битый снимок пропускается: база тогда считается заново. Битый JSON живой
    базы — ошибка. Этот файл пишет само приложение, и тихое «устарело» затёрло
    бы его без сигнала.
    """
    if not path.is_file():
        return None
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        if required:
            raise
        return None
    if not isinstance(meta, dict):
        if required:
            raise ValueError(f"В {path.name} ожидался объект с отпечатком базы")
        return None
    return _core(meta)


def _live_index_files_ready() -> bool:
    return INDEX_PATH.is_file() and CHUNKS_PATH.is_file() and META_PATH.is_file()


def _snapshot_files_ready() -> bool:
    return all((SNAPSHOT_DIR / name).is_file() for name in _SNAPSHOT_FILES)


def _copy_snapshot() -> None:
    """Кладёт три файла снимка в рабочую базу. Meta — последним.

    Пока `index_meta.json` не заменён, отпечаток старый или файла нет, и
    поиск не прочитает наполовину скопированные векторы как готовую базу.
    """
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    for name in _SNAPSHOT_FILES:
        target = FILES_DIR / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copyfile(SNAPSHOT_DIR / name, temporary)
        temporary.replace(target)
    global _index_cache
    _index_cache = None


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    report = ensure_index()
    print(
        f"фрагментов: {report['chunks']}, пересчитано: {report['rebuilt']}, "
        f"без текста: {', '.join(report['empty']) or 'нет'}"
    )


if __name__ == "__main__":
    main()
