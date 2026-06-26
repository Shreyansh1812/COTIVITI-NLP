import streamlit as st
from pathlib import Path
import json
import pandas as pd

# Ensure package root is in sys.path
import sys
package_root = str(Path(__file__).resolve().parents[2])
if package_root not in sys.path:
    sys.path.insert(0, package_root)

from cotiviti_project.pipeline.completeness import check_completeness
from cotiviti_project.pipeline.vector_store import query_collection, save_reviewed_entities, get_stored_entities
from cotiviti_project.config.settings import CONFIDENCE_GREEN_THRESHOLD, CONFIDENCE_RED_THRESHOLD
from cotiviti_project.utils.logger import get_logger

logger = get_logger(__name__)

def load_css():
    """Load external CSS stylesheet for premium styling."""
    css_path = Path(__file__).parent / "style.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

def show_dashboard_page():
    """Render the high-fidelity clinical document reviewer dashboard."""
    load_css()
    
    # 1. Validation of Session State
    if "pipeline_result" not in st.session_state:
        st.markdown("<div class='gradient-header'>Reviewer Dashboard</div>", unsafe_allow_html=True)
        st.info("No active document session. Please upload and process a clinical PDF first.")
        if st.button("Go to Upload Page", type="primary"):
            st.query_params["page"] = "upload"
            st.rerun()
        st.stop()

    # Get cached results
    result = st.session_state["pipeline_result"]
    doc_id = st.session_state["current_doc_id"]
    file_name = st.session_state.get("uploaded_file_name", "document.pdf")
    
    # Initialize editable entities in session state if not done
    if "editable_entities" not in st.session_state:
        # Load from Chroma if we have reviewed entities, otherwise use pipeline results
        stored = get_stored_entities(doc_id)
        if stored:
            st.session_state["editable_entities"] = stored
        else:
            st.session_state["editable_entities"] = [e.model_dump() for e in result.get("entities", [])]

    # --- SIDEBAR & ACTIONS ---
    with st.sidebar:
        st.markdown(f"### Review Session")
        st.markdown(f"**Document ID:** `{doc_id}`")
        st.markdown(f"**File Name:** {file_name}")
        
        # Statistics
        chunks_count = len(result.get("chunks", []))
        st.markdown(f"**Text Chunks:** {chunks_count}")
        st.markdown(f"**Total Entities:** {len(st.session_state['editable_entities'])}")
        
        st.markdown("---")
        st.markdown("### Action Panel")
        
        # Save Button
        if st.button("💾 Save Changes to ChromaDB", type="primary", use_container_width=True):
            try:
                save_reviewed_entities(doc_id, st.session_state["editable_entities"])
                st.success("Successfully saved all reviewed entities to ChromaDB!")
                logger.info(f"Saved reviewed entities for {doc_id} to ChromaDB.")
            except Exception as e:
                st.error(f"Error saving to ChromaDB: {e}")
                logger.error(f"Failed to save reviewed entities: {e}")
                
        # Export Button (Download final report)
        # Prepare export dictionary
        export_data = {
            "document_id": doc_id,
            "file_name": file_name,
            "searchable_pdf_path": result.get("searchable_pdf"),
            "average_confidence": result.get("avg_confidence"),
            "is_complete": result.get("completeness").is_complete if result.get("completeness") else False,
            "entities": st.session_state["editable_entities"]
        }
        json_string = json.dumps(export_data, indent=2)
        st.download_button(
            label="📥 Export Reviewed JSON Report",
            file_name=f"clinical_review_{doc_id}.json",
            mime="application/json",
            data=json_string,
            use_container_width=True
        )
        
        st.markdown("---")
        
        # Reset Button
        if st.button("📤 Process Another Document", use_container_width=True):
            # Clear state and route to upload
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.query_params["page"] = "upload"
            st.rerun()

    # --- MAIN REVIEWER SCREEN ---
    st.markdown("<div class='gradient-header'>Clinical Review Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='gradient-subheader'>Review, edit and verify extracted clinical entities, completeness checks, and evidence citations.</div>", unsafe_allow_html=True)
    
    # 2. Document Metrics / Overview Row
    st.markdown("### 1. Document Overview")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Confidence Score Card
        avg_conf = result.get("avg_confidence", 0.0)
        # Recalculate average confidence based on current list state
        current_entities = st.session_state["editable_entities"]
        if current_entities:
            avg_conf = sum(float(e.get("confidence", 0.0)) for e in current_entities) / len(current_entities)
            
        if avg_conf >= CONFIDENCE_GREEN_THRESHOLD:
            conf_badge = f'<span class="badge-pill badge-success">High ({avg_conf:.2f})</span>'
        elif avg_conf >= CONFIDENCE_RED_THRESHOLD:
            conf_badge = f'<span class="badge-pill badge-warning">Medium ({avg_conf:.2f})</span>'
        else:
            conf_badge = f'<span class="badge-pill badge-danger">Low ({avg_conf:.2f})</span>'
            
        st.markdown(
            f"""
            <div class="custom-card">
                <h5>Average Extraction Confidence</h5>
                <h2>{avg_conf:.2%}</h2>
                <div>{conf_badge}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    with col2:
        # Completeness Validator Card
        completeness = check_completeness(st.session_state["editable_entities"])
        if completeness.is_complete:
            comp_badge = '<span class="badge-pill badge-success">Verified Complete</span>'
            comp_details = "All required fields (Diagnosis, Medication, Procedure) are present."
        else:
            comp_badge = '<span class="badge-pill badge-danger">Incomplete Evidence</span>'
            missing_str = ", ".join(completeness.missing_fields)
            comp_details = f"Missing required fields: <strong>{missing_str}</strong>"
            
        st.markdown(
            f"""
            <div class="custom-card">
                <h5>Completeness Status</h5>
                <h2>{"COMPLETE" if completeness.is_complete else "INCOMPLETE"}</h2>
                <div>{comp_badge}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    with col3:
        # File Source Card
        st.markdown(
            f"""
            <div class="custom-card">
                <h5>Source Document PDF</h5>
                <p style="margin-bottom: 2px;"><strong>Original:</strong> {file_name}</p>
                <p style="margin-top: 2px; font-size:0.85rem; color:#64748B; word-break: break-all;">
                    <strong>Path:</strong> {result.get('searchable_pdf')}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Render alert for missing fields
    if not completeness.is_complete:
        missing_pills = "".join([f'<span class="badge-pill badge-warning">{f}</span>' for f in completeness.missing_fields])
        st.markdown(
            f"""
            <div style="background-color: #FEF3C7; border-left: 4px solid #D97706; padding: 16px; border-radius: 8px; margin-bottom: 24px;">
                <h5 style="color: #92400E; margin-top: 0;">⚠️ Missing Required Clinical Fields</h5>
                <p style="color: #B45309; margin-bottom: 8px; font-size: 0.95rem;">
                    The pipeline expects at least one extraction for each clinical field. Please verify if they are present in the text, or add them manually in the table below.
                </p>
                <div>{missing_pills}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 3. Two-Column Review Layout (Left: Table, Right: Evidence Highlights)
    col_table, col_evidence = st.columns([3, 2])
    
    with col_table:
        st.markdown("### 2. Extracted Entities Review")
        st.markdown("Double-click any cell to edit details. You can add or delete rows using the toolbar.")
        
        # Load entities into DataFrame
        df_entities = pd.DataFrame(st.session_state["editable_entities"])
        if df_entities.empty:
            # Fallback blank template structure
            df_entities = pd.DataFrame(columns=["text", "entity_type", "confidence"])
            
        # Ensure correct columns order and representation
        if "text" not in df_entities.columns:
            df_entities["text"] = ""
        if "entity_type" not in df_entities.columns:
            df_entities["entity_type"] = "Diagnosis"
        if "confidence" not in df_entities.columns:
            df_entities["confidence"] = 1.0
            
        # Keep only required columns for clean editing
        df_clean = df_entities[["text", "entity_type", "confidence"]].copy()
        
        # Streamlit Data Editor with schema formatting
        edited_df = st.data_editor(
            df_clean,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "text": st.column_config.TextColumn(
                    "Clinical Entity Text",
                    help="The exact span or word extracted from the medical document",
                    required=True,
                    placeholder="Enter entity name..."
                ),
                "entity_type": st.column_config.SelectboxColumn(
                    "Clinical Field Category",
                    help="Clinical classification",
                    options=["Diagnosis", "Medication", "Procedure"],
                    required=True,
                    default="Diagnosis"
                ),
                "confidence": st.column_config.NumberColumn(
                    "Confidence Score",
                    help="Extraction confidence value (0.0 to 1.0)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    format="%.2f",
                    default=1.0
                )
            }
        )
        
        # Sync changes back to session state
        # Convert DataFrame back to list of dicts
        st.session_state["editable_entities"] = edited_df.to_dict(orient="records")

    with col_evidence:
        st.markdown("### 3. Evidence & Semantic Citations")
        st.markdown("Select an entity to run a ChromaDB search and locate its exact location and contextual sentence in the source text chunks.")
        
        # Entity selector dropdown
        entity_texts = [e.get("text") for e in st.session_state["editable_entities"] if e.get("text")]
        
        if entity_texts:
            selected_entity = st.selectbox("Select entity to link to source evidence:", list(set(entity_texts)))
            
            if selected_entity:
                st.markdown(f"**Evidence matches for** `{selected_entity}`:")
                
                # Similarity search query against ChromaDB
                evidence_results = query_collection(selected_entity, doc_id=doc_id, top_k=3)
                
                if evidence_results:
                    for i, res in enumerate(evidence_results):
                        doc_text = res["document"]
                        distance = res["distance"]
                        chunk_idx = res["metadata"].get("chunk_index", "N/A")
                        
                        # Match and highlight query keyword in the document chunk (case-insensitive highlight)
                        try:
                            # Highlight term using HTML span wrapper
                            highlighted_text = re_sub_case_insensitive(selected_entity, doc_text)
                        except Exception:
                            highlighted_text = doc_text
                            
                        st.markdown(
                            f"""
                            <div class="evidence-box">
                                <div style="font-size: 0.8rem; color: #64748B; margin-bottom: 6px;">
                                    <strong>Source Chunk #{chunk_idx}</strong> | 
                                    Distance Match: {distance:.4f}
                                </div>
                                <div style="color: #1E293B;">
                                    ... {highlighted_text} ...
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                else:
                    st.info("No close context chunks found in ChromaDB.")
        else:
            st.info("Add or extract clinical entities first to display evidence links.")

def re_sub_case_insensitive(pattern: str, text: str) -> str:
    """Helper to highlight patterns in a case-insensitive manner."""
    import re
    # Wrap matches in span highlight class
    compiled_pattern = re.compile(rf"({re.escape(pattern)})", re.IGNORECASE)
    return compiled_pattern.sub(r'<span class="evidence-highlight">\1</span>', text)

if __name__ == "__main__":
    show_dashboard_page()
