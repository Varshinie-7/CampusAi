"""Streamlit interface for the CampusAI document assistant."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import streamlit as st
from chromadb.errors import ChromaError

from modules.chatbot import ChatAnswer, ChatbotError, answer_question
from modules.embeddings import encode_texts
from modules.pdf_processor import PDFProcessingError, chunk_pages, extract_pages
from modules.vector_store import ChromaVectorStore

st.set_page_config(
    page_title="CampusAI | Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #17243b;
        --muted: #64748b;
        --brand: #3759d7;
        --line: #e6eaf2;
        --surface: #f7f8fc;
    }
    html, body, [class*="css"] {
        font-family: 'Segoe UI', sans-serif;
        color: var(--ink);
    }
    .stApp { background: #fbfcfe; }
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; letter-spacing: -0.035em; }
    h1 { font-size: clamp(2.1rem, 4vw, 3.25rem) !important; }
    section[data-testid="stSidebar"] {
        background: #f6f7fb;
        border-right: 1px solid var(--line);
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 2.7rem;
        transition: all .15s ease;
    }
    div.stButton > button[kind="primary"] {
        background: var(--brand);
        border-color: var(--brand);
    }
    div[data-testid="stChatMessage"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: .8rem 1rem;
        background: white;
    }
    .eyebrow {
        color: var(--brand);
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .subtitle { color: var(--muted); font-size: 1.08rem; margin-top: -.6rem; }
    .welcome-card {
        background: linear-gradient(135deg, #f1f4ff 0%, #f8faff 65%, #fff 100%);
        border: 1px solid #e1e7ff;
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        margin: 1.2rem 0 1.6rem;
    }
    .welcome-card strong { color: var(--ink); }
    .source-label {
        color: var(--muted);
        font-size: .82rem;
        font-weight: 600;
        margin-top: .75rem;
    }
    @media (max-width: 700px) {
        .welcome-card { padding: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_vector_store() -> ChromaVectorStore:
    return ChromaVectorStore(Path("data/chroma"))


try:
    vector_store = get_vector_store()
except (ChromaError, OSError, sqlite3.Error) as error:
    st.error(f"Could not open the local document database: {error}")
    st.stop()

if "pending_documents" not in st.session_state:
    st.session_state.pending_documents = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "upload_widget_version" not in st.session_state:
    st.session_state.upload_widget_version = 0


def remove_document(source: str) -> None:
    vector_store.remove_document(source)
    st.session_state.pending_documents.pop(source, None)


with st.sidebar:
    st.markdown("## 📚 CampusAI")
    st.caption("Intelligent Document Assistant")

    api_key = os.getenv("GEMINI_API_KEY")
    with st.expander("Gemini API configuration (optional)"):
        key_input = st.text_input(
            "Gemini API key",
            type="password",
            help="Optional. Without a key, CampusAI uses Demo Mode and quotes retrieved document excerpts.",
        )
        if key_input:
            os.environ["GEMINI_API_KEY"] = key_input
            api_key = key_input

    gemini_available = bool(
        api_key and api_key != "your_gemini_api_key_here"
    )
    mode_options = ["Demo Mode"]
    if gemini_available:
        mode_options.append("Gemini")
    assistant_mode = st.radio(
        "Answer mode",
        mode_options,
        key="assistant_mode",
    )
    if assistant_mode == "Demo Mode":
        st.info(
            "Demo Mode is active. No API key is needed; answers quote passages "
            "retrieved from your uploaded PDFs."
        )
    else:
        st.caption("Gemini is enabled. Answers use the retrieved passages as context.")

    if st.button("＋  New chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.markdown("### Upload documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"upload_{st.session_state.upload_widget_version}",
        help="PDFs are processed locally. Only document text and embeddings are saved in the local index.",
    )
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.getvalue()
            name = Path(uploaded_file.name).name
            if not name.lower().endswith(".pdf") or b"%PDF-" not in file_bytes[:1024]:
                st.error(f"{uploaded_file.name} is not a valid PDF.")
                continue
            st.session_state.pending_documents[name] = file_bytes

    if st.session_state.pending_documents and st.button(
        "Process documents",
        type="primary",
        use_container_width=True,
    ):
        for source, pdf_bytes in list(st.session_state.pending_documents.items()):
            try:
                with st.spinner(f"Processing {source}..."):
                    pages = extract_pages(pdf_bytes, source)
                    chunks = chunk_pages(pages)
                    embeddings = encode_texts([chunk.text for chunk in chunks])
                    vector_store.replace_document(
                        source,
                        chunks,
                        embeddings.tolist(),
                    )
                st.session_state.pending_documents.pop(source)
                st.success(f"Processed {source}.")
            except PDFProcessingError as error:
                st.error(f"{source}: {error}")
            except (
                ChromaError,
                OSError,
                RuntimeError,
                ValueError,
                sqlite3.Error,
            ) as error:
                st.error(f"Could not process {source}: {error}")
        st.session_state.upload_widget_version += 1

    st.markdown("### Your documents")
    stored_sources = vector_store.list_sources()
    pending_sources = set(st.session_state.pending_documents)
    if not stored_sources and not pending_sources:
        st.caption("Your document list is empty.")
    for source in sorted(set(stored_sources).union(pending_sources)):
        is_stored = source in stored_sources
        label = "Indexed" if is_stored else "Ready to process"
        col_name, col_remove = st.columns([5, 1])
        col_name.text(source)
        col_name.caption(label)
        if col_remove.button("×", key=f"remove_{source}", help=f"Remove {source}"):
            try:
                remove_document(source)
            except (ChromaError, sqlite3.Error) as error:
                st.error(f"Could not remove {source}: {error}")
            else:
                st.session_state.upload_widget_version += 1
                st.rerun()

    if stored_sources and st.button("Clear all documents", use_container_width=True):
        try:
            vector_store.clear()
            st.session_state.pending_documents.clear()
            st.session_state.upload_widget_version += 1
            st.success("All indexed documents were removed.")
        except (ChromaError, sqlite3.Error) as error:
            st.error(f"Could not clear the document collection: {error}")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    with st.expander("About CampusAI"):
        st.write(
            "CampusAI searches your uploaded PDFs and uses their excerpts to answer "
            "questions. It will say when the indexed documents do not contain the answer."
        )
        st.caption("Embeddings and the vector index are stored locally. Gemini receives the question and retrieved excerpts.")

st.markdown('<p class="eyebrow">CampusAI · Document intelligence</p>', unsafe_allow_html=True)
st.title("Your Documents. Your Answers.")
st.markdown(
    '<p class="subtitle">Upload your documents and get accurate, source-based answers.</p>',
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="welcome-card">
        <strong>Welcome to your research workspace.</strong><br>
        Add PDFs in the sidebar, process them, then ask a question. Answers are grounded
        in relevant document passages, with source pages shown for review.
    </div>
    """,
    unsafe_allow_html=True,
)

for item in st.session_state.chat_history:
    if item["role"] == "error":
        st.error(item["content"])
        continue
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item.get("sources"):
            st.markdown("**Sources**")
            for source in item["sources"]:
                st.text(f"{source['source']} · page {source['page']}")

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    try:
        result: ChatAnswer = answer_question(
            question,
            vector_store,
            demo_mode=assistant_mode == "Demo Mode",
        )
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources": [
                    {"source": source.source, "page": source.page}
                    for source in result.sources
                ],
            }
        )
    except (
        ChatbotError,
        ChromaError,
        OSError,
        RuntimeError,
        ValueError,
        sqlite3.Error,
    ) as error:
        st.session_state.chat_history.append(
            {"role": "error", "content": f"Unable to answer this question: {error}"}
        )
    st.rerun()
