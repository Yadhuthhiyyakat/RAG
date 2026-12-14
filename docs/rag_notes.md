# Hybrid RAG Study Notes

## Why Local Embeddings Matter
Running embeddings locally with `nomic-embed-text` keeps document indexing private and free of API costs. Nomic's embedding model requires task-specific prefixes:
- Use `search_document: ` before each chunk when indexing.
- Use `search_query: ` before the user's question when searching.

## Chunking Strategy
A chunk size of around 800 characters with a 150-character overlap balances retrieval precision and surrounding context. Overlap helps prevent key facts from being cut in half at chunk boundaries.

## Cosine Similarity in ChromaDB
ChromaDB defaults to L2 (Euclidean) distance unless configured otherwise. Setting `hnsw:space` to `cosine` aligns vector search with normalized semantic similarity, where smaller cosine distance means closer meaning.
