"""Confidence scoring utilities.

The ``extract_entities_from_chunks`` function in ``nlp_extractor`` already returns
``ClinicalEntity`` objects that contain a ``confidence`` field supplied by the
LLM.  This module provides a thin wrapper that can be extended later (e.g.
averaging confidence per document, applying thresholds, or adding custom
metrics).
"""

from typing import List

from .nlp_extractor import ClinicalEntity


def compute_average_confidence(entities: List[ClinicalEntity]) -> float:
    """Return the mean confidence of a list of ``ClinicalEntity`` objects.

    If the list is empty the function returns ``0.0``.
    """
    if not entities:
        return 0.0
    return sum(e.confidence for e in entities) / len(entities)
