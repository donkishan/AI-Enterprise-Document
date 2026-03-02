import streamlit as st
import os
import time
import hashlib
import pickle

from ingestion.pdf_loader import extract_text_from_pdf
from ingestion.text_chunker import chunk_text
from rag.pipeline import RAGPipeline

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="Enterprise AI Assistant",
    layout="wide"
)

st.title("📄 Enterprise AI Document Assistant")

# ----------------------------
# SESSION STATE INIT
# ----------------------------
if "rag" not in st.session_state:
    st.session_state.rag = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "document_loaded" not in st.session_state:
    st.session_state.document_loaded = False

# ----------------------------
# SIDEBAR
# ----------------------------
st.sidebar.header("⚙ Retrieval Settings")

top_k = st.sidebar.slider("Top-K Chunks", 1, 10, 5)

st.sidebar.markdown("---")
st.sidebar.info("Upload a PDF to start querying.")

# ----------------------------
# FILE UPLOAD
# ----------------------------
uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])

UPLOAD_FOLDER = "uploads"
INDEX_FOLDER = "indexes"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(INDEX_FOLDER, exist_ok=True)


def get_file_hash(file_bytes):
    return hashlib.md5(file_bytes).hexdigest()


if uploaded_file:

    file_bytes = uploaded_file.getbuffer()
    file_hash = get_file_hash(file_bytes)

    file_path = os.path.join(UPLOAD_FOLDER, uploaded_file.name)
    index_dir = os.path.join(INDEX_FOLDER, file_hash)

    with open(file_path, "wb") as f:
        f.write(file_bytes)

    # Create RAG with document-specific index folder
    rag = RAGPipeline(index_dir=index_dir)

    # Extract & chunk only if index does not exist
    if not os.path.exists(os.path.join(index_dir, "index.faiss")):

        with st.spinner("Extracting text..."):
            text = extract_text_from_pdf(file_path)

        if not text.strip():
            st.error("No extractable text found.")
            st.stop()

        with st.spinner("Chunking document..."):
            chunks = chunk_text(text)

        with st.spinner("Building vector index..."):
            rag.build_index(chunks)

        st.success("Document indexed and saved.")

    else:
        # Load existing index
        rag.build_index(["dummy"])  # triggers load internally
        st.success("Loaded existing index.")

    st.session_state.rag = rag
    st.session_state.document_loaded = True

# ----------------------------
# CHAT INTERFACE
# ----------------------------
if st.session_state.document_loaded:

    st.markdown("---")
    st.subheader("💬 Ask Questions")

    query = st.chat_input("Ask a question about the document")

    if query:

        rag = st.session_state.rag
        start_time = time.time()

        # Single unified pipeline call
        with st.spinner("Generating answer..."):
            answer, contexts = rag.answer(query, top_k=top_k)

        latency = round(time.time() - start_time, 2)

        # Confidence estimation (simple heuristic)
        confidence = round(len(contexts) / top_k, 2)

        # Hallucination check
        combined_context = " ".join(contexts).lower()
        hallucination = answer.lower() not in combined_context

        # Store chat
        st.session_state.chat_history.append({
            "question": query,
            "answer": answer,
            "latency": latency,
            "confidence": confidence,
            "hallucination": hallucination,
            "contexts": contexts
        })
    # ----------------------------
    # DISPLAY CHAT HISTORY
    # ----------------------------
    for chat in reversed(st.session_state.chat_history):

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])

            st.markdown(
                f"⏱ `{chat['latency']}s` | "
                f"📊 Confidence: `{round(chat['confidence'],2)}`"
            )

            if chat["hallucination"]:
                st.warning("⚠ Potential hallucination detected.")

            with st.expander("📚 Retrieved Context"):
                for i, chunk in enumerate(chat["contexts"]):
                    st.markdown(f"**Chunk {i+1}:**")
                    st.write(chunk)

else:
    st.info("Upload a PDF document to begin.")