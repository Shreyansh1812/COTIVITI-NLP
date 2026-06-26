from sentence_transformers import SentenceTransformer
from pathlib import Path
import os

def load_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Load and return a SentenceTransformer model.

    The model is cached in the usual HuggingFace cache directory.
    """
    return SentenceTransformer(model_name)
