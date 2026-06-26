import os
import sys
from pathlib import Path

# Ensure package root is in sys.path
package_root = str(Path(__file__).resolve().parents[1])
if package_root not in sys.path:
    sys.path.insert(0, package_root)

from cotiviti_project.pipeline.main import process_document
from cotiviti_project.pipeline.vector_store import get_stored_entities

def test_pipeline_integration():
    """Run an integration test of the full document processing pipeline."""
    print("Starting Integration Test...")
    
    # Locate a sample PDF file to run tests on
    pdf_path = Path(package_root) / "Intern_Assessment_Directions.pdf"
    if not pdf_path.is_file():
        print(f"Error: Sample PDF not found at {pdf_path}")
        sys.exit(1)
        
    print(f"Using sample PDF: {pdf_path}")
    
    try:
        # Run pipeline
        result = process_document(str(pdf_path))
        
        print("\n--- Pipeline Results ---")
        print(f"Searchable PDF Path: {result.get('searchable_pdf')}")
        print(f"Extracted Chunks: {len(result.get('chunks', []))}")
        print(f"Extracted Entities: {len(result.get('entities', []))}")
        print(f"Average Confidence: {result.get('avg_confidence'):.4f}")
        
        completeness = result.get('completeness')
        if completeness:
            print(f"Is Complete: {completeness.is_complete}")
            print(f"Missing Fields: {completeness.missing_fields}")
        else:
            print("Completeness Result: None")
            
        # Verify persistence in ChromaDB
        doc_id = pdf_path.stem
        stored_entities = get_stored_entities(doc_id)
        print(f"ChromaDB Stored Entities count: {len(stored_entities)}")
        
        # Simple assertions
        assert len(result.get("chunks", [])) > 0, "No chunks created"
        assert result.get("searchable_pdf") is not None, "No searchable PDF output path"
        assert completeness is not None, "Completeness check not executed"
        
        print("\nIntegration test PASSED successfully!")
        
    except Exception as e:
        print(f"\nIntegration test FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    test_pipeline_integration()
