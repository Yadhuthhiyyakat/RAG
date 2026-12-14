# Chat with My Documents (Local Hybrid RAG)

A small, readable, LangChain-free **Retrieval-Augmented Generation (RAG)** study assistant written in plain Python.
- **Embeddings:** Local via Ollama (`nomic-embed-text`)
- **Vector Store:** Local persistent ChromaDB (`./db`, cosine distance)
- **Generation:** Gemini API (`gemini-3.5-flash-lite` via `google-genai`) or local fallback (`qwen2.5:3b` via Ollama)
- **Privacy:** Only the top-k retrieved chunks and your question are sent to Gemini—never whole documents.

---

## Setup on CachyOS (Arch Linux)

### 1. Install system tools
```bash
sudo pacman -S ollama uv
```

### 2. Enable and start Ollama
```bash
sudo systemctl enable --now ollama
```

### 3. Pull the required Ollama models
```bash
ollama pull nomic-embed-text
# Optional: pull the local LLM fallback if you want --backend local
ollama pull qwen2.5:3b
```

### 4. Install Python dependencies
```bash
uv sync
```

### 5. Configure your Gemini API key
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here
```

---

## Usage

### 1. Add your study files
Drop `.pdf`, `.md`, or `.txt` files anywhere inside `docs/` (subfolders are supported).

### 2. Index your documents
```bash
uv run python ingest.py
```
Re-running `ingest.py` automatically skips unchanged files (tracked by SHA-256 hash) and upserts updated ones.

### 3. Ask questions in the CLI
```bash
# Default: Gemini API
uv run python ask.py

# Local CPU fallback (no API key or internet required)
uv run python ask.py --backend local

# Single question mode
uv run python ask.py -q "What prefix does nomic-embed-text need?"
```

### 4. Launch the Web UI (Streamlit)
```bash
uv run streamlit run app.py
```

### 5. Evaluate Retrieval (Hit-Rate@5)
Add your own question/expected-source pairs to `eval_set.json` (`expected_page` is optional) and run:
```bash
uv run python eval.py
# Or test a different top-k:
uv run python eval.py --top-k 3
```
Change `CHUNK_SIZE`, `CHUNK_OVERLAP`, or `TOP_K` in `config.py` (re-run `ingest.py` after chunking changes), then re-run `eval.py` to measure the impact.

---

## Troubleshooting

- **`uv: command not found` or `ollama: command not found`**
  Install them on CachyOS with `sudo pacman -S ollama uv`.

- **`Ollama embedding failed` / connection refused**
  Check that the systemd service is running (`systemctl status ollama`) and start it with `sudo systemctl start ollama`. Confirm the model is pulled with `ollama list`; if missing, run `ollama pull nomic-embed-text`.

- **`GEMINI_API_KEY is missing`**
  Copy `.env.example` to `.env` and add a valid key, or switch to `--backend local`.

- **`Vector database is empty`**
  Make sure `.pdf`, `.md`, or `.txt` files are inside `docs/` and run `uv run python ingest.py`.

- **Gemini `429` rate limit**
  `llm.py` retries up to 3 times with exponential backoff (1s, 2s, 4s). If you still hit free-tier limits, wait a minute or use `--backend local`.
# RAG
