# ==========================================
# FILE: app.py (CLEANED FINAL PRODUCTION PATCH)
# ==========================================

import streamlit as st
import pandas as pd
from components.preprocessor import (
    DataInputSystem,
    TextPreprocessor,
    SummarizationEngine,
    compute_deep_abstractive_summary,
    init_neural_pipeline_resources
)

# 1. System Core Initialization
st.set_page_config(
    page_title="SUMMARIZER AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Production CSS Strict Injector (High Contrast Fix & Light Grey Theme)
st.markdown("""
    <style>
    /* Global Base Layer: Major Black */
    .stApp { 
        background-color: #0B0C10 !important; 
        color: #F1F5F9 !important; 
    }
    h1, h2, h3, h4, h5, h6, span, label, p { 
        color: #FFFFFF !important; 
    }
    
    /* Control Panel Anchor */
    [data-testid="stSidebar"] { 
        background-color: #12131C !important; 
        border-right: 2px solid #475569; 
    }
    
    /* Structural Components: Light Grey Card Overrides */
    div[data-baseweb="tab-panel"], 
    div[data-testid="stFileUploader"] { 
        # background-color: #E2E8F0 !important; 
        color: #000000 !important; 
        # border-radius: 8px !important; 
        # border: 2px solid #94A3B8 !important;
        padding: 15px !important;
    }
    
    /* CRITICAL TEXT CONTRAST FIX: Target ALL states (active, focused, disabled) */
    .stTextArea textarea, textarea {
        background-color: #E2E8F0 !important; 
        color: #000000 !important; 
        -webkit-text-fill-color: #000000 !important; /* Force black on Safari/Chrome disabled states */
        font-weight: 600 !important;
        font-size: 15px !important;
        border: 1px solid #94A3B8 !important;
    }
    
    /* Fix for disabled textareas specifically in comparison columns */
    .stTextArea textarea:disabled {
        background-color: #E2E8F0 !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        opacity: 1 !important;
    }

    /* Tabs Styling Header */
    button[data-baseweb="tab"] {
        color: #94A3B8 !important;
    }
    button[aria-selected="true"] {
        color: #FFFFFF !important;
        border-bottom-color: #E2E8F0 !important;
    }
    
    /* Performance Metrics Grid Panel */
    div[data-testid="stMetric"] {
        background-color: #E2E8F0 !important;
        padding: 1.2rem !important;
        border-radius: 8px !important;
        border: 1px solid #94A3B8 !important;
    }
    
    /* Metrics Internal Typography Weights */
    div[data-testid="stMetricValue"] { 
        color: #0F172A !important; 
        font-weight: 700 !important; 
    }
    div[data-testid="stMetricLabel"] { 
        color: #334155 !important; 
        font-weight: 600 !important;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Dynamic Session State Management (Resolves Backend File Freeze/Stuck Issue)
if 'current_file_identifier' not in st.session_state:
    st.session_state.current_file_identifier = None
if 'active_text_corpus' not in st.session_state:
    st.session_state.active_text_corpus = ""

# 4. Sidebar Control Panel
st.sidebar.title("SUMMARIZER AI Panel")
st.sidebar.caption("Teyzix Internship Task 1 - Production Build")

st.sidebar.markdown("---")
st.sidebar.subheader("Neural Infrastructure")
try:
    with st.sidebar.spinner("Syncing Transformer models..."):
        init_neural_pipeline_resources()
    st.sidebar.success("T5 Engine: Connected")
except Exception as e:
    st.sidebar.error(f"Engine Down: {e}")

st.sidebar.markdown("---")
st.sidebar.subheader("Pipeline Architecture")

engine_tier = st.sidebar.radio(
    "Select Track Model Target:",
    ["Extractive Algorithmic", "Abstractive Deep Learning"]
)

if engine_tier == "Extractive Algorithmic":
    heuristic_mode = st.sidebar.selectbox(
        "Scoring Engine Matrix:",
        ["Combined Heuristics Engine", "Frequency Vector", "TF-IDF Matrix", "Positional Profile"]
    )
    compression_factor = st.sidebar.slider("Extraction Length Cut-off (%):", 10, 70, 30, step=5)
    button_label = "Generate Summary"
else:
    abstractive_length = st.sidebar.selectbox(
        "Generative Semantic Bounds:",
        ["Compact Summary (Short)", "Balanced Insight (Medium)", "Comprehensive Analysis (Long)"]
    )
    button_label = "Initialize Abstractive Synthesis Engine"

# 5. Main Framework Layout
st.title("SUMMARIZER AI")
st.markdown("<p style='color: #94A3B8;'>Production layout with high contrast validation matrix.</p>", unsafe_allow_html=True)

src_tab1, src_tab2 = st.tabs(["Ingest Document Stream (.TXT / .PDF)", "Live Paragraph Text Input Field"])
current_raw_text = ""

with src_tab1:
    uploaded_doc = st.file_uploader("Upload asset target:", type=["txt", "pdf"], key="file_pipeline_uploader", label_visibility="collapsed")
    if uploaded_doc is not None:
        # Dynamic check to verify if a completely separate file has arrived
        file_stamp = f"{uploaded_doc.name}_{uploaded_doc.size}"
        if st.session_state.current_file_identifier != file_stamp:
            st.session_state.current_file_identifier = file_stamp
            
        file_ext = uploaded_doc.name.split(".")[-1].lower()
        try:
            if file_ext == "txt":
                current_raw_text = DataInputSystem.extract_from_txt(uploaded_doc)
            elif file_ext == "pdf":
                current_raw_text = DataInputSystem.extract_from_pdf(uploaded_doc)
            st.session_state.active_text_corpus = current_raw_text
            st.success(f"New Stream Loaded: {uploaded_doc.name}")
        except Exception as failure:
            st.error(str(failure))
    else:
        if st.session_state.current_file_identifier is not None:
            st.session_state.current_file_identifier = None
            st.session_state.active_text_corpus = ""

with src_tab2:
    manual_text = st.text_area("Paste data text blocks directly:", height=180, placeholder="Waiting for raw input string validation...", key="manual_text_area_input", label_visibility="collapsed")
    if manual_text.strip():
        current_raw_text = manual_text.strip()
        st.session_state.active_text_corpus = current_raw_text

# Pull safe processing reference from state vector matrix
final_active_corpus = st.session_state.active_text_corpus

# 6. Corpus Analytical Metrics (Always Live & Dynamic)
st.markdown("---")
st.subheader("Corpus Analytical Matrix State")

char_len = len(final_active_corpus) if final_active_corpus else 0
col1, col2, col3, col4 = st.columns(4)
col1.metric("Raw Characters Count", char_len)
col2.metric("Sentences Detected", len(final_active_corpus.split('.')) - 1 if final_active_corpus else 0)
col3.metric("Linguistic Tokens", len(final_active_corpus.split()) if final_active_corpus else 0)
col4.metric("Pipeline Input Status", "Data Channel Active" if final_active_corpus else "Stream Empty")

st.markdown("---")

# Execution processing trigger
trigger_pipeline = st.button(button_label, type="primary", use_container_width=True)

if trigger_pipeline:
    if not final_active_corpus:
        st.error("Processing Execution Aborted: Ingest a valid text document source stream or fill text boxes first.")
    else:
        preprocessor = TextPreprocessor()
        engine = SummarizationEngine(preprocessor)
        
        with st.spinner("Processing token maps and cleaning layers..."):
            pipeline_data = preprocessor.execute_pipeline(final_active_corpus)
            
        if len(pipeline_data["sentences"]) < 3:
            st.error("Execution Exception: Source text sequence length is below minimal matrix depth (Need 3+ sentences).")
        else:
            final_summary_output = ""
            show_rankings = False
            
            if engine_tier == "Extractive Algorithmic":
                with st.spinner("Executing mathematical calculation vectors..."):
                    ranked_sentences = engine.score_and_rank(pipeline_data, heuristic_mode)
                    target_count = max(1, int(len(ranked_sentences) * (compression_factor / 100)))
                    top_sliced = ranked_sentences[:target_count]
                    chronological_summary = sorted(top_sliced, key=lambda x: x["index"])
                    final_summary_output = " ".join([item["sentence"] for item in chronological_summary])
                    show_rankings = True
            else:
                with st.spinner("Synthesizing neural model decoder tokens..."):
                    final_summary_output = compute_deep_abstractive_summary(final_active_corpus, abstractive_length)

            # 7. Real-Time System Dual View Validation Interface
            st.subheader("Real-Time System High-Fidelity Validation Display")
            view_col1, view_col2 = st.columns(2)
            
            with view_col1:
                st.write("Original Ingested Source Block")
                st.text_area("Original View Stream Only", value=final_active_corpus, height=350, disabled=True, key="view_original_text_box", label_visibility="collapsed")
                
            with view_col2:
                st.write("Computed AI Condensed Output Target")
                st.text_area("Summary View Stream Only", value=final_summary_output, height=350, disabled=True, key="view_summary_text_box", label_visibility="collapsed")
                
                st.download_button(
                    label="Export Computed Asset Stream (.txt)",
                    data=final_summary_output,
                    file_name="computed_summary_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            
            if show_rankings:
                st.markdown("---")
                st.subheader("Math Algorithmic Density Rankings")
                df_scores = pd.DataFrame(ranked_sentences)[["index", "score", "sentence"]].rename(
                    columns={"index": "Sentence Order ID", "score": "Weight Rank Metric", "sentence": "String Node Segment"}
                )
                st.dataframe(df_scores, use_container_width=True, height=220)