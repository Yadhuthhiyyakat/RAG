"""Parse documents in docs/, chunk them, embed via Ollama, and upsert into ChromaDB."""

import hashlib
from pathlib import Path
import chromadb
import ollama
from pypdf import PdfReader

import config


def file_sha256(path: Path) -> str:
    """Return a SHA-256 hex digest for a file without loading large files all at once."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Return a list of (1-based page_number, text) tuples for .pdf, .md, or .txt."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [(1, text)] if text else []


def chunk_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping ~800-char chunks, skipping empty slices."""
    if not text.strip():
        return []
    step = max(1, size - overlap)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        # Prefer breaking on whitespace when not at the end of text
        if end < len(text):
            split_at = text.rfind(" ", start + step // 2, end)
            if split_at > start:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed document chunks in small batches using nomic's required prefix."""
    prefixed = [f"{config.EMBED_DOC_PREFIX}{t}" for t in texts]
    vectors: list[list[float]] = []
    for i in range(0, len(prefixed), config.EMBED_BATCH_SIZE):
        batch = prefixed[i : i + config.EMBED_BATCH_SIZE]
        try:
            resp = ollama.embed(model=config.EMBED_MODEL, input=batch)
        except Exception as exc:
            raise RuntimeError(
                f"Ollama embedding failed ({exc}). Make sure Ollama is running "
                f"(`systemctl start ollama`) and `{config.EMBED_MODEL}` is pulled "
                f"(`ollama pull {config.EMBED_MODEL}`)."
            ) from exc
        vectors.extend(resp["embeddings"])
    return vectors


def get_existing_hash(collection: chromadb.Collection, rel_path: str) -> str | None:
    """Look up the stored file hash for a source path, or None if not indexed."""
    existing = collection.get(where={"source": rel_path}, limit=1, include=["metadatas"])
    metadatas = existing.get("metadatas") or []
    if metadatas and metadatas[0]:
        return metadatas[0].get("file_hash")
    return None


def ingest_all(docs_dir: Path = config.DOCS_DIR) -> tuple[int, int, int]:
    """Walk docs_dir recursively and index new or modified files. Returns (indexed, skipped, chunks)."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    config.DB_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    collection = client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    files = sorted(
        p for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"No supported documents (.pdf, .md, .txt) found in {docs_dir}")
        return (0, 0, 0)

    indexed_files = skipped_files = total_chunks = 0
    for path in files:
        rel_path = path.relative_to(docs_dir).as_posix()
        digest = file_sha256(path)
        if get_existing_hash(collection, rel_path) == digest:
            print(f"[skip]  {rel_path} (unchanged)")
            skipped_files += 1
            continue

        # Remove stale chunks if this file was previously indexed and modified
        collection.delete(where={"source": rel_path})
        pages = extract_pages(path)
        ids, docs, metas = [], [], []
        for page_num, page_text in pages:
            for idx, chunk in enumerate(chunk_text(page_text)):
                ids.append(f"{rel_path}-{page_num}-{idx}")
                docs.append(chunk)
                metas.append({"source": rel_path, "page": page_num, "file_hash": digest})

        if not docs:
            print(f"[skip]  {rel_path} (empty)")
            skipped_files += 1
            continue

        print(f"[index] {rel_path} ({len(docs)} chunks)...")
        embeddings = embed_documents(docs)
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
        indexed_files += 1
        total_chunks += len(docs)

    print(f"\nDone: {indexed_files} indexed, {skipped_files} skipped, {total_chunks} new chunks.")
    return (indexed_files, skipped_files, total_chunks)


if __name__ == "__main__":
    try:
        ingest_all()
    except RuntimeError as err:
        print(f"Error: {err}")
        raise SystemExit(1)
