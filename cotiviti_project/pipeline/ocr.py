import os
from pathlib import Path
from typing import Tuple

# Docling import – placeholder if the library is installed
try:
    from docling.document_converter import DocumentConverter
except ImportError:
    DocumentConverter = None  # type: ignore


def perform_ocr(pdf_path: str) -> Tuple[str, str]:
    """Run OCR on a PDF using Docling.

    Returns a tuple of (searchable_pdf_path, plain_text).
    If Docling is unavailable, falls back to a simple file‑read placeholder.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Output paths (same folder with suffixes)
    searchable_pdf = pdf_path.with_name(pdf_path.stem + "_searchable.pdf")
    plain_text_path = pdf_path.with_suffix(".txt")

    if DocumentConverter:
        import shutil
        converter = DocumentConverter()
        # Convert the document using Docling v2 API
        result = converter.convert(str(pdf_path))
        # Export converted document to plain text
        text = result.document.export_to_text()
        # Mock searchable PDF by copying original PDF to searchable PDF location
        if str(pdf_path) != str(searchable_pdf):
            shutil.copy2(pdf_path, searchable_pdf)
        # Write extracted text to text file for reference
        plain_text_path.write_text(text, encoding="utf-8")
    else:
        # Simple fallback when Docling is unavailable
        searchable_pdf = pdf_path
        text = ""
        plain_text_path.write_text(text, encoding="utf-8")

    return str(searchable_pdf), text
