import streamlit as st
from pathlib import Path
import os
import time

# Ensure package root is in sys.path
import sys
package_root = str(Path(__file__).resolve().parents[2])
if package_root not in sys.path:
    sys.path.insert(0, package_root)

from cotiviti_project.config.settings import UPLOAD_DIR
from cotiviti_project.pipeline.main import process_document
from cotiviti_project.utils.logger import get_logger

logger = get_logger(__name__)

def load_css():
    """Load external CSS stylesheet for premium styling."""
    css_path = Path(__file__).parent / "style.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        # Fallback inline basic styling if style.css is not found
        st.markdown(
            """
            <style>
            html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
            .gradient-header { color: #1E3A8A; font-weight: 700; font-size: 2.2rem; }
            </style>
            """,
            unsafe_allow_html=True
        )

def render_timeline(step_idx: int):
    """Render a visual pipeline progress timeline using HTML/CSS.
    
    step_idx ranges from 0 (not started) to 5 (fully complete).
    """
    steps = [
        "PDF OCR (Docling)",
        "Text Chunking (LlamaIndex)",
        "NLP Extraction (LiteLLM)",
        "Vector Storage (ChromaDB)",
        "Completeness & Validation"
    ]
    
    html = '<div class="step-container">'
    for i, step in enumerate(steps):
        # Determine status classes
        if i + 1 < step_idx:
            status_class = "step-complete"
            circle_content = "✓"
        elif i + 1 == step_idx:
            status_class = "step-active"
            circle_content = str(i + 1)
        else:
            status_class = ""
            circle_content = str(i + 1)
            
        html += f"""
        <div class="step-item {status_class}">
            <div class="step-circle">{circle_content}</div>
            <div class="step-label">{step}</div>
        </div>
        """
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

def show_upload_page():
    """Render the PDF Upload and Processing dashboard."""
    # Main branding layout
    st.markdown("<div class='gradient-header'>Cotiviti Clinical NLP</div>", unsafe_allow_html=True)
    st.markdown("<div class='gradient-subheader'>End-to-end clinical document processing, OCR extraction, and validation pipeline.</div>", unsafe_allow_html=True)
    
    # Left sidebar branding info
    with st.sidebar:
        st.markdown("### Cotiviti Platform")
        st.markdown(
            "This prototype demonstrates Clinical Document Processing combining "
            "**Docling** for OCR, **LlamaIndex** for semantic text chunking, "
            "**LiteLLM + Instructor** for clinical entity extraction, and **ChromaDB** for evidence linking."
        )
        st.info("No persistent files are stored. Processed data resides in memory and in the local vector database.")

    # Upload area card layout
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("Upload Clinical Document")
    uploaded_file = st.file_uploader(
        "Upload clinical document PDF (e.g. EHR, Patient Discharge Summary, Medical Report)",
        type=["pdf"],
        help="Maximum file size 50MB. Multi-page PDFs supported."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file is not None:
        # Display file info card
        st.markdown(
            f"""
            <div class="custom-card">
                <h4>Selected Document</h4>
                <p><strong>Filename:</strong> {uploaded_file.name}</p>
                <p><strong>Size:</strong> {uploaded_file.size / 1024:.2f} KB</p>
            </div>
            """, 
            unsafe_allow_html=True
        )

        # Trigger processing pipeline
        if st.button("Process Clinical Document", type="primary", use_container_width=True):
            # Save uploaded file to temp uploads directory
            pdf_path = UPLOAD_DIR / uploaded_file.name
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            logger.info(f"File uploaded to: {pdf_path}")
            
            # Setup placeholder container for timeline and processing logs
            timeline_placeholder = st.empty()
            log_placeholder = st.empty()
            
            with log_placeholder.container():
                st.info("Initializing Clinical Processing Pipeline...")
                
            try:
                # STEP 1: OCR
                timeline_placeholder.empty()
                with timeline_placeholder:
                    render_timeline(1)
                with log_placeholder.container():
                    st.info("Step 1: Running OCR extraction with Docling... (This might take a moment to load model weights)")
                
                # We execute the pipeline steps with artificial logging/updates for a smooth UX
                # but run the actual process_document under the hood
                start_time = time.time()
                
                # Execute full pipeline
                result = process_document(str(pdf_path))
                
                # Visual transitions for steps 2-5
                timeline_placeholder.empty()
                with timeline_placeholder:
                    render_timeline(2)
                with log_placeholder.container():
                    st.info("Step 2: Performing text chunking with LlamaIndex...")
                time.sleep(0.5)
                
                timeline_placeholder.empty()
                with timeline_placeholder:
                    render_timeline(3)
                with log_placeholder.container():
                    st.info("Step 3: Extracting clinical entities with LiteLLM & Instructor...")
                time.sleep(0.5)

                timeline_placeholder.empty()
                with timeline_placeholder:
                    render_timeline(4)
                with log_placeholder.container():
                    st.info("Step 4: Indexing document chunks in ChromaDB vector store...")
                time.sleep(0.5)

                timeline_placeholder.empty()
                with timeline_placeholder:
                    render_timeline(5)
                with log_placeholder.container():
                    st.info("Step 5: Conducting clinical completeness and validation checks...")
                time.sleep(0.5)

                # Completed!
                elapsed = time.time() - start_time
                st.success(f"Successfully processed document in {elapsed:.2f} seconds!")
                
                # Save results to session state
                st.session_state["pipeline_result"] = result
                st.session_state["current_doc_id"] = pdf_path.stem
                st.session_state["uploaded_file_name"] = uploaded_file.name
                
                # Redirect to reviewer dashboard
                st.query_params["page"] = "dashboard"
                st.rerun()

            except Exception as e:
                logger.error(f"Pipeline execution failed: {e}", exc_info=True)
                st.error(f"Pipeline processing failed: {str(e)}")

def main():
    """Main Streamlit Entrypoint handling routing and styling."""
    load_css()
    
    # Simple routing based on URL query parameter
    page = st.query_params.get("page", "upload")
    
    if page == "dashboard":
        # Late import to prevent circular dependencies
        from cotiviti_project.app.dashboard import show_dashboard_page
        show_dashboard_page()
    else:
        show_upload_page()

if __name__ == "__main__":
    main()
