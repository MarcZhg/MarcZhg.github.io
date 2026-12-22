import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT / "output"))

MODEL_NAME = os.getenv("MODEL_NAME", "gpt-5.4-nano")
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "none")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))

NTFY_TOPIC = os.getenv("NTFY_TOPIC")

JUDGE_ENABLED = os.getenv("JUDGE_ENABLED", "true").lower() == "true"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-haiku-5-5")

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "https://marczhg.github.io").split(",")
    if origin.strip()
]