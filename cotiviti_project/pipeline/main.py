import os
from pathlib import Path
from typing import List, Dict, Any

from .ocr import perform_ocr
from .chunker import chunk_text
from .nlp_extractor import extract_entities_from_chunks
from .confidence import compute_average_confidence
from .vector_store import store_chunks, store_extracted_entities
from .completeness import check_completeness, CompletenessResult

from cotiviti_project.utils.logger import get_logger

logger = get_logger(__name__)

def process_document(pdf_path: str) -> Dict[str, Any]:
    """Run the full pipeline on a single PDF.

    Returns a dictionary containing:
    - ``searchable_pdf``: path to OCR searchable PDF (or original if fallback)
    - ``plain_text``: extracted raw text
    - ``chunks``: list of LlamaIndex Document objects
    - ``entities``: list of ClinicalEntity objects
    - ``avg_confidence``: mean confidence across entities
    - ``completeness``: CompletenessResult instance
    """
    # 1. OCR
    logger.info(f"Starting OCR processing for document: {pdf_path}")
    searchable_pdf, plain_text = perform_ocr(pdf_path)
    logger.info(f"OCR completed: searchable PDF at {searchable_pdf}")

    # 2. Chunking
    logger.info("Starting text chunking...")
    chunks = chunk_text(plain_text)
    logger.info(f"Created {len(chunks)} text chunks")

    # 3. Entity extraction
    logger.info("Starting clinical entity extraction...")
    entities = extract_entities_from_chunks(chunks)
    logger.info(f"Extracted {len(entities)} clinical entities")

    # 4. Confidence scoring
    avg_conf = compute_average_confidence(entities)
    logger.info(f"Average confidence: {avg_conf:.3f}")

    # 5. Store chunks in Chroma
    doc_id = Path(pdf_path).stem
    # Build simple metadata for each chunk (e.g., chunk index)
    metadata = [{"doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]
    store_chunks(doc_id, chunks, metadata)
    logger.info("Chunks stored in ChromaDB")

    # 6. Store extracted entities in Chroma
    store_extracted_entities(doc_id, entities)
    logger.info("Entities stored in ChromaDB")

    # 7. Completeness check
    # Convert entities to plain dicts for validator (using model_dump() in Pydantic v2)
    entity_dicts = [e.model_dump() for e in entities]
    completeness: CompletenessResult = check_completeness(entity_dicts)
    logger.info(f"Completeness: {completeness.is_complete}, missing: {completeness.missing_fields}")

    return {
        "searchable_pdf": searchable_pdf,
        "plain_text": plain_text,
        "chunks": chunks,
        "entities": entities,
        "avg_confidence": avg_conf,
        "completeness": completeness,
    }
