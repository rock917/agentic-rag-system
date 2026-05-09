"""
config.py
Central configuration for the Agentic RAG System.
All constants, paths, and settings live here so they can be tuned in one place.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================
# PROJECT PATHS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "documents"       # Where source docs live
VECTOR_DB_DIR = BASE_DIR / "data" / "chroma_db"  # Where ChromaDB persists

# Make sure these folders exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LLM SETTINGS (Groq - Free)
# ============================================================
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = "llama-3.3-70b-versatile"  # Free, powerful, fast on Groq
LLM_TEMPERATURE = 0.1  # Low temp = less hallucination, more factual

# ============================================================
# EMBEDDING SETTINGS (Local, Free)
# ============================================================
# all-MiniLM-L6-v2 is small (80MB), fast, and gives great semantic search results
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"  # Change to "cuda" if GPU available

# ============================================================
# CHUNKING SETTINGS
# ============================================================
CHUNK_SIZE = 800        # Characters per chunk
CHUNK_OVERLAP = 100     # Overlap to preserve context across chunks

# ============================================================
# RETRIEVAL SETTINGS
# ============================================================
TOP_K = 4                    # How many chunks to retrieve per query
SIMILARITY_THRESHOLD = 0.3   # Minimum relevance score (anti-hallucination)

# ============================================================
# VECTOR DB SETTINGS
# ============================================================
COLLECTION_NAME = "rag_documents"

# ============================================================
# AGENT SETTINGS
# ============================================================
MAX_CONVERSATION_HISTORY = 5  # Remember last 5 exchanges
