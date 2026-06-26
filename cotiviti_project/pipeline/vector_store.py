import os
from pathlib import Path
from typing import List, Dict, Any

import chromadb
from sentence_transformers import SentenceTransformer

# Import settings
try:
    from cotiviti_project.config.settings import CHROMA_DIR, EMBEDDING_MODEL
except ImportError:
    # Default fallback paths
    CHROMA_DIR = Path(r"C:/Users/shrey/Downloads/Internship_2026/Cotiviti/ChromaDB")
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Initialize Chroma client (persistent directory)
client = chromadb.PersistentClient(path=str(CHROMA_DIR))

# Collection names
DOCUMENT_COLLECTION = "clinical_documents"
ENTITY_COLLECTION = "clinical_entities"

def get_collection():
    """Retrieve (or create) the Chroma collection used for storing documents and metadata."""
    return client.get_or_create_collection(name=DOCUMENT_COLLECTION)

def get_entities_collection():
    """Retrieve (or create) the Chroma collection used for storing extracted/reviewed entities."""
    return client.get_or_create_collection(name=ENTITY_COLLECTION)

# Load embedding model once
_embedding_model = None

def _load_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model

def embed_texts(texts: List[str]):
    """Return a list of embeddings for the given list of strings using the configured model."""
    model = _load_embedding_model()
    # Ensure all elements are strings
    str_texts = [str(t) for t in texts]
    return model.encode(str_texts).tolist()

def store_chunks(
    doc_id: str,
    chunks: List[Any],
    metadata_list: List[Dict[str, Any]]
) -> None:
    """Store the text chunks and associated metadata in Chroma.

    Parameters
    ----------
    doc_id: str
        Identifier for the source PDF (e.g., filename without extension).
    chunks: List[Any]
        List of ``llama_index.Document`` objects (or any object with a ``text`` attribute).
    metadata_list: List[Dict[str, Any]]
        Parallel list of metadata dictionaries for each chunk.
    """
    collection = get_collection()
    texts = [chunk.text if hasattr(chunk, "text") else str(chunk) for chunk in chunks]
    embeddings = embed_texts(texts)
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    
    # Delete existing chunks for this document first to avoid duplicate keys on re-runs
    try:
        # Chroma supports deleting by metadata or ID prefix
        # Let's delete by ids since they are deterministic
        collection.delete(ids=ids)
    except Exception:
        pass

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadata_list,
    )

def query_collection(query: str, doc_id: str = None, top_k: int = 5) -> List[Dict[str, Any]]:
    """Simple similarity search against the stored chunks.

    Optionally filters by doc_id if provided.
    Returns a list of dictionaries containing ``id``, ``document``, ``metadata`` and ``distance``.
    """
    collection = get_collection()
    query_emb = embed_texts([query])[0]
    
    # Set up filter if doc_id is specified
    where_filter = {"doc_id": doc_id} if doc_id else None
    
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k,
        where=where_filter,
        include=['documents', 'metadatas', 'distances', 'ids']
    )
    
    # Re‑format to a flat list of dicts
    formatted = []
    if results and "ids" in results and len(results["ids"]) > 0:
        for i in range(len(results["ids"][0])):
            formatted.append({
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
    return formatted

def store_extracted_entities(doc_id: str, entities: List[Any]) -> None:
    """Store raw extracted entities in ChromaDB for persistence."""
    collection = get_entities_collection()
    
    # Delete existing entities for this doc_id
    try:
        collection.delete(where={"doc_id": doc_id})
    except Exception:
        pass
        
    if not entities:
        return
        
    texts = [e.text for e in entities]
    embeddings = embed_texts(texts)
    ids = [f"{doc_id}_entity_{i}" for i in range(len(entities))]
    metadatas = [{
        "doc_id": doc_id,
        "entity_type": e.entity_type,
        "confidence": float(e.confidence),
        "status": "extracted"
    } for e in entities]
    
    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )

def save_reviewed_entities(doc_id: str, edited_entities: List[Dict[str, Any]]) -> None:
    """Save finalized, reviewer-approved entities to ChromaDB."""
    collection = get_entities_collection()
    
    # Delete existing entities for this doc_id
    try:
        collection.delete(where={"doc_id": doc_id})
    except Exception:
        pass
        
    if not edited_entities:
        return
        
    texts = [e.get("text", "") for e in edited_entities]
    embeddings = embed_texts(texts)
    ids = [f"{doc_id}_entity_{i}" for i in range(len(edited_entities))]
    metadatas = [{
        "doc_id": doc_id,
        "entity_type": e.get("entity_type", ""),
        "confidence": float(e.get("confidence", 1.0)),
        "status": "reviewed"
    } for e in edited_entities]
    
    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )

def get_stored_entities(doc_id: str) -> List[Dict[str, Any]]:
    """Retrieve stored entities for a document."""
    collection = get_entities_collection()
    try:
        results = collection.get(
            where={"doc_id": doc_id},
            include=['documents', 'metadatas']
        )
        entities = []
        if results and "ids" in results:
            for i in range(len(results["ids"])):
                entities.append({
                    "id": results["ids"][i],
                    "text": results["documents"][i],
                    "entity_type": results["metadatas"][i]["entity_type"],
                    "confidence": results["metadatas"][i]["confidence"],
                    "status": results["metadatas"][i].get("status", "extracted")
                })
            return entities
    except Exception:
        pass
    return []
