"""
app/main.py

Streamlit application entry point.
This file will grow in later phases. For now it is a verified placeholder
that confirms the project structure and imports work correctly.
"""

import streamlit as st

st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📄",
    layout="wide",
)

st.title("📄 RAG Document Chatbot")
st.markdown(
    """
    **Project scaffold is ready.**
    The full UI will be built in Phase 7.

    Layers being built in upcoming phases:
    - LLM provider abstraction
    - Embedding provider abstraction
    - Document ingestion & chunking
    - Vector store (FAISS)
    - RAG orchestration pipeline
    - Full chat interface
    """
)
