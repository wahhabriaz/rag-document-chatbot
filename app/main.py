"""
app/main.py

Streamlit UI for the RAG Document Chatbot.

Run with:
    streamlit run app/main.py

Layout:
    Sidebar  — provider selection, file upload, document processing, stats
    Main     — chat interface with source attribution per response

Session state keys:
    messages              : list of chat message dicts (role, content, sources)
    pipeline              : built RAGPipeline instance
    documents_processed   : bool — True once the index is built
    processing_stats      : dict of chunk/page/file counts
    active_llm_provider   : provider name used when building the current index
    active_embedding_provider : provider name used for current embeddings
"""

import os
import sys

# Ensure the project root is on sys.path when Streamlit is launched from
# inside the app/ directory (Streamlit adds the script's directory, not root).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

import time

import config.settings as settings
from config.validator import check_provider, get_all_statuses
from core.embeddings import (
    get_embedding_provider,
    list_supported_providers as list_embedding_providers,
)
from core.ingestion import (
    SUPPORTED_EXTENSIONS,
    chunk_documents,
    get_chunk_stats,
    load_documents,
    save_uploaded_file,
)
from core.llm import (
    get_llm_provider,
    list_supported_providers as list_llm_providers,
)
from core.rag import build_rag_pipeline
from core.retrieval import build_retriever
from core.vectorstore import build_vectorstore
from utils.helpers import logger

# ── Page configuration ────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal CSS — polish without overriding Streamlit's theme system
st.markdown(
    """
    <style>
    /* Soften the source chunk background */
    .source-chunk {
        background: #f8f9fb;
        border-left: 3px solid #d0d3db;
        padding: 10px 14px;
        border-radius: 0 6px 6px 0;
        font-size: 0.84rem;
        color: #444;
        line-height: 1.55;
    }
    /* Tighten sidebar metric labels */
    [data-testid="stMetricLabel"] { font-size: 0.78rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Session state ─────────────────────────────────────────────────────────────

def init_session_state() -> None:
    """Initialise all session state keys with safe defaults on first run."""
    defaults: dict = {
        "messages": [],
        "pipeline": None,
        "documents_processed": False,
        "processing_stats": {},
        "active_llm_provider": None,
        "active_embedding_provider": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ── Document processing ───────────────────────────────────────────────────────

def process_documents(
    uploaded_files: list,
    llm_provider_name: str,
    embedding_provider_name: str,
) -> bool:
    """
    Run the full ingestion → embedding → pipeline build sequence.

    Saves uploaded files to disk, loads and chunks them, generates
    embeddings, builds the FAISS index, and stores the pipeline in
    session state.

    Args:
        uploaded_files:        List of Streamlit UploadedFile objects.
        llm_provider_name:     Name of the chosen LLM provider.
        embedding_provider_name: Name of the chosen embedding provider.

    Returns:
        True on success, False if any step failed (errors shown inline).
    """
    start_time = time.time()
    progress = st.progress(0, text="Saving uploaded files…")

    # ── Step 1: Save files ────────────────────────────────────────────────────
    file_paths: list[str] = []
    for uploaded_file in uploaded_files:
        path = save_uploaded_file(uploaded_file, settings.UPLOAD_DIR)
        file_paths.append(path)

    # ── Step 2: Load documents ────────────────────────────────────────────────
    progress.progress(15, text="Loading documents…")
    documents = load_documents(file_paths)

    if not documents:
        st.error(
            "No content could be extracted from the uploaded files. "
            "Check that the files are not empty or password-protected."
        )
        progress.empty()
        return False

    # ── Step 3: Chunk documents ───────────────────────────────────────────────
    progress.progress(30, text="Chunking documents…")
    chunks = chunk_documents(documents)
    stats = get_chunk_stats(chunks)

    # ── Step 4: Embeddings ────────────────────────────────────────────────────
    progress.progress(50, text=f"Generating embeddings  ({embedding_provider_name})…")
    try:
        embedding_provider = get_embedding_provider(embedding_provider_name)
        embeddings = embedding_provider.get_embeddings()
    except ValueError as exc:
        st.error(f"Embedding configuration error: {exc}")
        progress.empty()
        return False

    # ── Step 5: Vector store ──────────────────────────────────────────────────
    progress.progress(70, text="Building FAISS index…")
    try:
        vector_store = build_vectorstore(chunks, embeddings)
        retriever = build_retriever(vector_store)
    except Exception as exc:
        st.error(f"Failed to build vector store: {exc}")
        progress.empty()
        return False

    # ── Step 6: LLM ──────────────────────────────────────────────────────────
    progress.progress(85, text=f"Initialising LLM  ({llm_provider_name})…")
    try:
        llm_provider = get_llm_provider(llm_provider_name)
        llm = llm_provider.get_llm()
    except ValueError as exc:
        st.error(f"LLM configuration error: {exc}")
        progress.empty()
        return False

    # ── Step 7: RAG pipeline ──────────────────────────────────────────────────
    progress.progress(95, text="Assembling RAG pipeline…")
    pipeline = build_rag_pipeline(llm=llm, retriever=retriever)

    progress.progress(100, text="Done!")
    progress.empty()

    elapsed = round(time.time() - start_time, 1)

    # Persist results to session state
    st.session_state.pipeline = pipeline
    st.session_state.documents_processed = True
    st.session_state.processing_stats = {
        **stats,
        "num_files": len(file_paths),
        "num_pages": len(documents),
        "processing_time_sec": elapsed,
    }
    st.session_state.active_llm_provider = llm_provider_name
    st.session_state.active_embedding_provider = embedding_provider_name

    logger.info(
        "Pipeline ready — provider: %s, embeddings: %s, chunks: %d",
        llm_provider_name,
        embedding_provider_name,
        stats["total_chunks"],
    )
    return True


# ── Provider status ───────────────────────────────────────────────────────────

def _render_provider_status(
    llm_provider_name: str,
    embedding_provider_name: str,
) -> None:
    """
    Show a compact status row for the two selected providers and surface
    any missing-credential errors with actionable setup hints.

    Args:
        llm_provider_name:       Currently selected LLM provider.
        embedding_provider_name: Currently selected embedding provider.
    """
    llm_status = check_provider(llm_provider_name)
    emb_status = check_provider(embedding_provider_name)

    # Compact indicator row — one line per selected provider
    def _indicator(label: str, configured: bool, status_label: str) -> str:
        icon = "✅" if configured else "❌"
        return f"{icon} **{label}** — {status_label}"

    st.markdown(
        _indicator("LLM", llm_status.configured, llm_status.status_label)
    )
    # Only show the embedding line separately if it's a different provider
    if embedding_provider_name != llm_provider_name:
        st.markdown(
            _indicator(
                "Embeddings",
                emb_status.configured,
                emb_status.status_label,
            )
        )

    # Actionable error box — shown only for the selected providers
    missing = []
    if not llm_status.configured:
        missing.append(("LLM", llm_status.hint))
    if not emb_status.configured and embedding_provider_name != llm_provider_name:
        missing.append(("Embeddings", emb_status.hint))

    for role, hint in missing:
        st.error(f"**{role} setup required**\n\n{hint}", icon="🔑")


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> tuple[str, str]:
    """
    Render the full sidebar and return the selected provider names.

    Returns:
        Tuple of (llm_provider_name, embedding_provider_name).
    """
    with st.sidebar:
        st.title("📄 RAG Chatbot")
        st.markdown("---")

        # ── Provider configuration ────────────────────────────────────────────
        st.subheader("⚙️ Configuration")

        llm_providers = list_llm_providers()
        default_llm = (
            settings.LLM_PROVIDER
            if settings.LLM_PROVIDER in llm_providers
            else llm_providers[0]
        )
        llm_provider_name: str = st.selectbox(
            "LLM Provider",
            options=llm_providers,
            index=llm_providers.index(default_llm),
            help="The language model used to generate answers.",
        )

        embedding_providers = list_embedding_providers()
        default_embedding = (
            settings.EMBEDDING_PROVIDER
            if settings.EMBEDDING_PROVIDER in embedding_providers
            else embedding_providers[0]
        )
        embedding_provider_name: str = st.selectbox(
            "Embedding Provider",
            options=embedding_providers,
            index=embedding_providers.index(default_embedding),
            help="The model used to convert text into vectors for search.",
        )

        # ── Provider status indicators ────────────────────────────────────────
        _render_provider_status(llm_provider_name, embedding_provider_name)

        # Warn if provider changed after documents were already processed
        provider_changed = st.session_state.documents_processed and (
            llm_provider_name != st.session_state.active_llm_provider
            or embedding_provider_name != st.session_state.active_embedding_provider
        )
        if provider_changed:
            st.warning(
                "Provider changed. Re-upload and re-process your documents "
                "to apply the new settings.",
                icon="⚠️",
            )

        st.markdown("---")

        # ── File upload ───────────────────────────────────────────────────────
        st.subheader("📁 Upload Documents")

        accepted_types = [ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS]
        uploaded_files = st.file_uploader(
            f"Accepted: {', '.join(SUPPORTED_EXTENSIONS)}",
            type=accepted_types,
            accept_multiple_files=True,
            label_visibility="visible",
        )

        if uploaded_files:
            providers_ready = (
                check_provider(llm_provider_name).configured
                and check_provider(embedding_provider_name).configured
            )
            process_clicked = st.button(
                "⚡ Process Documents",
                use_container_width=True,
                type="primary",
                disabled=not providers_ready,
                help=(
                    None if providers_ready
                    else "Configure both providers before processing."
                ),
            )
            if process_clicked:
                success = process_documents(
                    uploaded_files,
                    llm_provider_name,
                    embedding_provider_name,
                )
                if success:
                    stats = st.session_state.processing_stats
                    st.success(
                        f"✅ Ready! Indexed **{stats['num_files']}** file(s) "
                        f"→ **{stats['total_chunks']}** chunks "
                        f"in {stats.get('processing_time_sec', '?')}s.",
                    )
        else:
            st.info("Upload one or more documents to get started.", icon="ℹ️")

        # ── Index stats ───────────────────────────────────────────────────────
        if st.session_state.documents_processed:
            st.markdown("---")
            st.subheader("📊 Index Stats")
            stats = st.session_state.processing_stats
            col1, col2 = st.columns(2)
            col1.metric("Files", stats.get("num_files", 0))
            col2.metric("Chunks", stats.get("total_chunks", 0))
            col1.metric("Pages", stats.get("num_pages", 0))
            col2.metric("Avg Chunk", f"{stats.get('avg_chunk_length', 0)} ch")
            st.caption(f"Built in {stats.get('processing_time_sec', '?')}s")

            st.markdown("---")
            st.caption(
                f"**LLM:** `{st.session_state.active_llm_provider}`  \n"
                f"**Embeddings:** `{st.session_state.active_embedding_provider}`"
            )

        # ── Actions ───────────────────────────────────────────────────────────
        st.markdown("---")
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return llm_provider_name, embedding_provider_name


# ── Source attribution ────────────────────────────────────────────────────────

def render_source_documents(sources: list) -> None:
    """
    Render retrieved source chunks inside a collapsed expander.

    Args:
        sources: List of LangChain Document objects used to answer.
    """
    if not sources:
        return

    with st.expander(f"📚 Sources  ({len(sources)} chunk(s))", expanded=False):
        for i, doc in enumerate(sources, start=1):
            raw_source = doc.metadata.get("source", "Unknown")
            source_name = os.path.basename(raw_source)
            page = doc.metadata.get("page", "")
            location = (
                f"{source_name} — page {int(page) + 1}"
                if page != ""
                else source_name
            )

            st.markdown(f"**Source {i}:** `{location}`")
            st.markdown(
                f'<div class="source-chunk">{doc.page_content.strip()}</div>',
                unsafe_allow_html=True,
            )
            if i < len(sources):
                st.markdown(" ")


# ── Chat rendering ────────────────────────────────────────────────────────────

def render_chat_messages() -> None:
    """Render all messages stored in session state."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_source_documents(message["sources"])


def handle_chat_input() -> None:
    """
    Render the chat input widget and process a new user question.

    Disabled automatically when no documents have been processed yet.
    """
    placeholder = (
        "Ask a question about your documents…"
        if st.session_state.documents_processed
        else "Process your documents first to enable the chat…"
    )

    prompt: str | None = st.chat_input(
        placeholder,
        disabled=not st.session_state.documents_processed,
    )

    if not prompt:
        return

    if not st.session_state.pipeline:
        st.warning("No pipeline available. Please process your documents first.")
        return

    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and stream the assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer…"):
            try:
                response = st.session_state.pipeline.query(prompt)
                answer = response.answer
                sources = response.sources
            except Exception as exc:
                logger.error("Pipeline query failed: %s", exc)
                answer = (
                    "Sorry, I encountered an error while generating an answer. "
                    f"Details: {exc}"
                )
                sources = []

        st.markdown(answer)
        render_source_documents(sources)

    # Persist the assistant message with its sources for history display
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    """Application entry point — orchestrates layout and state."""
    init_session_state()
    render_sidebar()

    # ── Header ────────────────────────────────────────────────────────────────
    st.title("📄 RAG Document Chatbot")
    st.caption(
        "Upload your documents, then ask questions. "
        "Every answer is grounded in your uploaded content."
    )

    # ── Welcome screen (no documents processed yet) ───────────────────────────
    if not st.session_state.documents_processed:
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        col1.info("**Step 1**\nSelect your LLM and embedding providers in the sidebar.")
        col2.info("**Step 2**\nUpload one or more PDF, DOCX, or TXT documents.")
        col3.info("**Step 3**\nClick **Process Documents**, then start chatting.")
        return

    # ── Empty chat hint ───────────────────────────────────────────────────────
    if not st.session_state.messages:
        st.markdown("---")
        st.info(
            "Documents are indexed and ready. Type your first question below.",
            icon="💬",
        )

    # ── Chat interface ────────────────────────────────────────────────────────
    render_chat_messages()
    handle_chat_input()


main()
