import os
import re
import random
from typing import List, Any
from pydantic import BaseModel, Field

# Configuration – import settings for model name and API key
try:
    from cotiviti_project.config.settings import LITELLM_MODEL, GROQ_API_KEY
except ImportError:
    LITELLM_MODEL = "groq/llama3-8b-8192"
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Define Instructor schema for clinical entities
class ClinicalEntity(BaseModel):
    entity_type: str = Field(..., description="Type of clinical entity, e.g., Diagnosis, Medication, Procedure")
    text: str = Field(..., description="Exact span text from the document")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score from LLM or rule matcher")

# Define container schema to extract multiple entities per chunk
class ClinicalEntities(BaseModel):
    entities: List[ClinicalEntity] = Field(default_factory=list, description="List of clinical entities extracted from the text")

def mock_extract_entities(text: str) -> List[ClinicalEntity]:
    """Fallback local clinical NLP rule-matcher to extract realistic entities without LLM.

    Scans the text for common clinical terms and produces formatted ClinicalEntity objects.
    """
    entities = []
    
    # Common clinical entities dictionaries
    meds = ["Metformin", "Lisinopril", "Albuterol", "Amlodipine", "Levothyroxine", 
            "Gabapentin", "Atorvastatin", "Amoxicillin", "Ibuprofen", "Aspirin", 
            "Insulin", "Warfarin", "Omeprazole", "Simvastatin", "Losartan", "Lipitor"]
            
    diags = ["Hypertension", "Diabetes", "Type 2 Diabetes Mellitus", "Asthma", 
             "Hyperlipidemia", "GERD", "Gastroesophageal Reflux", "COPD", 
             "Osteoarthritis", "Depression", "Chronic Kidney Disease", 
             "Atrial Fibrillation", "Coronary Artery Disease", "Hypothyroidism", "Pneumonia"]
             
    procs = ["Electrocardiogram", "ECG", "EKG", "Chest X-Ray", "X-Ray", "Colonoscopy", 
             "Echocardiogram", "Angioplasty", "MRI", "CT Scan", "Endoscopy", "Appendectomy", "Biopsy"]

    # Simple regex search for word boundaries
    for med in meds:
        pattern = re.compile(rf"\b{re.escape(med)}\b", re.IGNORECASE)
        for match in pattern.finditer(text):
            entities.append(ClinicalEntity(
                entity_type="Medication",
                text=match.group(0),
                confidence=round(random.uniform(0.85, 0.98), 2)
            ))
            
    for diag in diags:
        pattern = re.compile(rf"\b{re.escape(diag)}\b", re.IGNORECASE)
        for match in pattern.finditer(text):
            entities.append(ClinicalEntity(
                entity_type="Diagnosis",
                text=match.group(0),
                confidence=round(random.uniform(0.80, 0.96), 2)
            ))
            
    for proc in procs:
        pattern = re.compile(rf"\b{re.escape(proc)}\b", re.IGNORECASE)
        for match in pattern.finditer(text):
            entities.append(ClinicalEntity(
                entity_type="Procedure",
                text=match.group(0),
                confidence=round(random.uniform(0.75, 0.95), 2)
            ))
            
    return entities

def extract_entities_from_chunks(chunks: List[Any]) -> List[ClinicalEntity]:
    """Run clinical entity extraction on each text chunk.

    Uses LiteLLM + Instructor to extract structured clinical entities. If GROQ_API_KEY
    is not configured or if an API exception occurs, it falls back to a rule-based mock extractor.
    """
    # Decide if mock fallback is required (e.g. no key, or default placeholder key)
    use_mock = not GROQ_API_KEY or "api_key" in GROQ_API_KEY.lower() or GROQ_API_KEY.strip() == ""
    
    results: List[ClinicalEntity] = []
    
    if use_mock:
        from cotiviti_project.utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("GROQ_API_KEY not found or is a placeholder. Using local clinical rule-matcher fallback.")
        for chunk in chunks:
            text = chunk.text if hasattr(chunk, "text") else str(chunk)
            results.extend(mock_extract_entities(text))
        return results

    # Standard Instructor LLM Extraction setup
    import litellm
    import instructor
    
    try:
        client = instructor.from_litellm(litellm.completion, mode=instructor.Mode.JSON)
    except Exception as e:
        from cotiviti_project.utils.logger import get_logger
        logger = get_logger(__name__)
        logger.error(f"Failed to initialize LiteLLM client: {e}. Falling back to mock extractor.")
        for chunk in chunks:
            text = chunk.text if hasattr(chunk, "text") else str(chunk)
            results.extend(mock_extract_entities(text))
        return results

    for chunk in chunks:
        text = chunk.text if hasattr(chunk, "text") else str(chunk)
        prompt = (
            "You are an expert clinical NLP system. Extract clinical entities from the following text chunk. "
            "For each entity, determine the entity_type ('Diagnosis', 'Medication', or 'Procedure'), "
            "the exact span text (case-sensitive) as it appears in the text, and a confidence score between 0.0 and 1.0. "
            f"Text chunk:\n'''{text}'''"
        )
        try:
            response = client.chat.completions.create(
                model=LITELLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_model=ClinicalEntities,
            )
            results.extend(response.entities)
        except Exception as e:
            from cotiviti_project.utils.logger import get_logger
            logger = get_logger(__name__)
            logger.error(f"LLM extraction failed on chunk: {e}. Falling back to mock for this chunk.")
            results.extend(mock_extract_entities(text))
            
    return results
