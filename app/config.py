"""
Centralized configuration for CDQ 0301 RAG Chatbot.
All tunables are loaded from environment variables (see .env.example).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Provider ─────────────────────────────────────────────────────────
# "bosch_model_farm" or "openai"  (default: bosch_model_farm)
MODEL_PROVIDER: str = os.getenv("MODEL_PROVIDER", "bosch_model_farm")

# ── Bosch Model Farm ─────────────────────────────────────────────────
MODEL_FARM_API_KEY: str = os.getenv("MODEL_FARM_API_KEY", "")
MODEL_FARM_BASE_URL: str = os.getenv(
    "MODEL_FARM_BASE_URL", "https://aoai-farm.bosch-temp.com/api"
)
MODEL_FARM_HEADER_NAME: str = os.getenv(
    "MODEL_FARM_HEADER_NAME", "genaiplatform-farm-subscription-key"
)
API_VERSION: str = os.getenv("API_VERSION", "2025-04-01-preview")

# ── Proxy (px-proxy handles NTLM auth to the corporate proxy) ────────
PX_PROXY_URL: str = os.getenv("PX_PROXY_URL", "http://127.0.0.1:3128")

# ── OpenAI (fallback) ────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

# ── Models ───────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
GENERATION_MODEL: str = os.getenv("GENERATION_MODEL", "gpt-4o")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2000"))

# ── Source folder (recursive scan target) ────────────────────────────
SOURCE_FOLDER: str = os.getenv(
    "SOURCE_FOLDER",
    str(Path(__file__).resolve().parent.parent / "data" / "raw"),
)

# ── Chunking ─────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

# ── Retrieval ────────────────────────────────────────────────────────
TOP_K: int = int(os.getenv("TOP_K", "8"))
NORM_BOOST: float = float(os.getenv("NORM_BOOST", "0.12"))
SCORE_THRESHOLD: float = float(os.getenv("SCORE_THRESHOLD", "0.30"))

# ── Vector store ─────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
VECTORSTORE_DIR: Path = Path(
    os.getenv("VECTORSTORE_DIR", str(PROJECT_ROOT / "vectorstore"))
)
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "cdq0301")

# ── Logging ──────────────────────────────────────────────────────────
LOG_DIR: Path = PROJECT_ROOT / "logs"
LOG_FILE: Path = LOG_DIR / "rag.log"
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# ── Filename classification prefixes (case-insensitive) ─────────────
NORM_MAIN_PREFIX: str = "NORM_CDQ0301_Main"
NORM_ATTACHMENT_PREFIX: str = "NORM_CDQ0301_Attachment_"
SUPP_BOOKLET_PREFIX: str = "SUPP_Booklet_"

# ── Supported extensions ─────────────────────────────────────────────
SUPPORTED_EXTENSIONS: set = {".pdf", ".xlsx", ".xlsm", ".txt", ".csv"}
