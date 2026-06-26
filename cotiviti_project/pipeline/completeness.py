from pydantic import BaseModel, model_validator
from typing import List, Dict, Any

# Define required clinical fields for the PoC (example)
REQUIRED_FIELDS = {"Diagnosis", "Medication", "Procedure"}

class CompletenessResult(BaseModel):
    missing_fields: List[str]
    is_complete: bool = False

    @model_validator(mode="after")
    def check_completeness(self) -> "CompletenessResult":
        """Set is_complete field based on whether there are missing required fields."""
        self.is_complete = len(self.missing_fields) == 0
        return self

def check_completeness(entities: List[Dict[str, Any]]) -> CompletenessResult:
    """Validate that required clinical entity types are present in the list of entities.

    Parameters
    ----------
    entities: List[Dict]
        List of extracted entity dictionaries (must contain ``entity_type`` key).
    """
    present = {e.get("entity_type") for e in entities if e.get("entity_type")}
    # Clean the casing (e.g. "Medication" matches "medication" if any)
    present_clean = {p.strip().capitalize() for p in present if p}
    missing = list(REQUIRED_FIELDS - present_clean)
    return CompletenessResult(missing_fields=missing)
