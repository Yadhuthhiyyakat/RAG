"""Central configuration for models, chunking, retrieval, and paths."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "db"
COLLECTION_NAME = "study_docs"

# Embedding & vector search
EMBED_MODEL = "nomic-embed-text"
EMBED_DOC_PREFIX = "search_document: "
EMBED_QUERY_PREFIX = "search_query: "
EMBED_BATCH_SIZE = 8  # Keep small to stay friendly to 12 GB RAM / CPU
TOP_K = 5

# Text chunking (character-based with overlap)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}

# LLM backends
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
LOCAL_MODEL = "qwen2.5:3b"
LOCAL_NUM_CTX = 4096

# Retry settings for Gemini 429 rate limits
MAX_RETRIES = 3
INITIAL_BACKOFF_SEC = 1.0
