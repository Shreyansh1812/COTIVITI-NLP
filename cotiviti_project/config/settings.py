import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=BASE_DIR / ".env")

# Paths
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CHROMA_DIR = Path(r"C:/Users/shrey/Downloads/Internship_2026/Cotiviti/ChromaDB")

# Ensure directories exist at runtime
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Model and processing settings
CHUNK_SIZE = 1000  # characters per chunk
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LiteLLM / Groq settings (environment variables)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LITELLM_MODEL = "groq/llama-3.1-8b-instant"

# Confidence thresholds (example)
CONFIDENCE_GREEN_THRESHOLD = 0.8
CONFIDENCE_RED_THRESHOLD = 0.4
