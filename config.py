"""
config.py – Central configuration for DocChat.

All tuneable knobs live here so the rest of the codebase never
hard-codes a path, model name, or magic number.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR: Path = Path(__file__).parent
CHROMA_DIR: Path = ROOT_DIR / "chroma_db"
DATA_DIR: Path = ROOT_DIR / "data"

# ── Embedding model ────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

# ── ChromaDB ───────────────────────────────────────────────────────────────
CHROMA_COLLECTION: str = "docchat"

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 100

# ── Retrieval defaults (overridden by sidebar sliders) ─────────────────────
DEFAULT_K: int = 4
MIN_K: int = 1
MAX_K: int = 10
RELEVANCE_SCORE_THRESHOLD: float = 0.0   # cosine similarity lower-bound
# Note: langchain-chroma returns scores from -1 to 1. Keep at 0.0 to allow
# all positive-similarity results through. Raise only if you get noisy results.

# ── LLM ────────────────────────────────────────────────────────────────────
GEMINI_MODEL: str = "gemini-3.5-flash-lite"   # free-tier model (latest for new API keys)
DEFAULT_TEMPERATURE: float = 0.2
MIN_TEMPERATURE: float = 0.0
MAX_TEMPERATURE: float = 1.0

# ── UI ─────────────────────────────────────────────────────────────────────
APP_TITLE: str = "DocChat"
APP_ICON: str = "📄"
MAX_FILE_SIZE_MB: int = 50

# ── Evaluation ─────────────────────────────────────────────────────────────
EVAL_RESULTS_FILE: Path = ROOT_DIR / "evaluation_results.md"
