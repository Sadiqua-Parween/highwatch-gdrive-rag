"""Centralized environment-driven configuration."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))

# Connector
SYNC_SOURCE = os.getenv("SYNC_SOURCE", "gdrive").lower()  # "gdrive" | "local"
LOCAL_DATA_DIR = os.getenv("LOCAL_DATA_DIR", "")
GDRIVE_FOLDER_ID = os.getenv("GDRIVE_FOLDER_ID", "")
GDRIVE_SERVICE_ACCOUNT_FILE = os.getenv("GDRIVE_SERVICE_ACCOUNT_FILE", "")
GDRIVE_OAUTH_CLIENT_FILE = os.getenv("GDRIVE_OAUTH_CLIENT_FILE", "")
GDRIVE_TOKEN_FILE = os.getenv("GDRIVE_TOKEN_FILE", str(BASE_DIR / "token.json"))

# Embedding
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama").lower()  # "ollama" | "sentence_transformers" | "fake"
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()  # "ollama" | "openai" | "fake"
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

# Search backend
SEARCH_BACKEND = os.getenv("SEARCH_BACKEND", "faiss").lower()  # "faiss" | "opensearch"
OPENSEARCH_URL = os.getenv("OPENSEARCH_URL", "http://localhost:9200").rstrip("/")
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "gdrive_rag_chunks")

# Chunking & RAG
CHUNK_TARGET_WORDS = int(os.getenv("CHUNK_TARGET_WORDS", "140"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "30"))
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.60"))

# Cache
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "300"))
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "128"))

# Persistence paths
STATE_FILE = DATA_DIR / "sync_state.json"
FAISS_DIR = DATA_DIR / "faiss"
RAW_DOCS_DIR = DATA_DIR / "raw_docs"
