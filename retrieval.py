"""Retrieve top-k relevant chunks from ChromaDB and format them with citations."""

from dataclasses import dataclass
import chromadb
import ollama

import config


class EmptyDatabaseError(RuntimeError):
    """Raised when the vector store has no indexed chunks yet."""


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with its citation metadata and cosine distance."""

    text: str
    source: str
    page: int
    distance: float


def _get_collection() -> chromadb.Collection:
    """Open the persistent Chroma collection and verify it has indexed chunks."""
    if not config.DB_DIR.exists():
        raise EmptyDatabaseError("Vector database not found. Run `uv run python ingest.py` first.")
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    collection = client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if collection.count() == 0:
        raise EmptyDatabaseError("Vector database is empty. Run `uv run python ingest.py` first.")
    return collection


def embed_query(query: str) -> list[float]:
    """Embed a user query using nomic's required search_query prefix."""
    try:
        resp = ollama.embed(
            model=config.EMBED_MODEL,
            input=f"{config.EMBED_QUERY_PREFIX}{query}",
        )
    except Exception as exc:
        raise RuntimeError(
            f"Ollama embedding failed ({exc}). Ensure Ollama is running "
            f"(`systemctl start ollama`) and `{config.EMBED_MODEL}` is pulled "
            f"(`ollama pull {config.EMBED_MODEL}`)."
        ) from exc
    return resp["embeddings"][0]


def retrieve(query: str, top_k: int = config.TOP_K) -> list[RetrievedChunk]:
    """Return the top-k most relevant chunks from ChromaDB for the query."""
    collection = _get_collection()
    query_vec = embed_query(query)
    n_results = min(top_k, collection.count())
    result = collection.query(
        query_embeddings=[query_vec],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]

    chunks: list[RetrievedChunk] = []
    for text, meta, dist in zip(docs, metas, dists):
        chunks.append(
            RetrievedChunk(
                text=text,
                source=str(meta.get("source", "unknown")),
                page=int(meta.get("page", 1)),
                distance=float(dist),
            )
        )
    return chunks


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a prompt block labeled with [filename p#]."""
    blocks = [f"[{c.source} p{c.page}]\n{c.text}" for c in chunks]
    return "\n\n---\n\n".join(blocks)


def list_documents() -> dict[str, int]:
    """Return a sorted mapping of indexed source paths to their chunk counts."""
    collection = _get_collection()
    rows = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in rows.get("metadatas") or []:
        src = str((meta or {}).get("source", "unknown"))
        counts[src] = counts.get(src, 0) + 1
    return dict(sorted(counts.items()))


def get_file_chunks(filename: str, max_chunks: int = 6) -> tuple[str | None, list[RetrievedChunk], int]:
    """Fetch up to max_chunks ordered chunks for a file; returns (resolved_source, chunks, total)."""
    docs = list_documents()
    matches = [s for s in docs if s == filename] or [
        s for s in docs if s.endswith(f"/{filename}") or s.lower() == filename.lower()
    ]
    if len(matches) != 1:
        return (None, [], 0)

    source = matches[0]
    rows = _get_collection().get(where={"source": source}, include=["documents", "metadatas"])
    items: list[tuple[int, int, str]] = []
    for cid, text, meta in zip(rows.get("ids") or [], rows.get("documents") or [], rows.get("metadatas") or []):
        page = int((meta or {}).get("page", 1))
        try:
            idx = int(str(cid).rsplit("-", 1)[-1])
        except ValueError:
            idx = 0
        items.append((page, idx, text))
    items.sort(key=lambda x: (x[0], x[1]))
    chunks = [RetrievedChunk(text=t, source=source, page=p, distance=0.0) for p, _, t in items[:max_chunks]]
    return (source, chunks, len(items))
