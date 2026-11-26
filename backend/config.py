"""Configuration. Importing the app does not download models or call an LLM."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
DATA_DIR = Path(os.getenv("XRAG_DATA_DIR", "data")).resolve()
MODEL = os.getenv("XRAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GENERATION_MODE = os.getenv("XRAG_GENERATION_MODE", "groq")
