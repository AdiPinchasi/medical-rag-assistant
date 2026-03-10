import streamlit as st
import tempfile
import os
from rag_pipeline import load_documents, build_vectorstore, build_rag_chain, ask_question

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Document Assistant",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Medical Document Q&A Assistant")
st.markdown("Upload a medical PDF (clinical guideline, research paper, report) and ask questions about it.")

# ── Session state ──────────────────────────────────────────────────────────────
if "chain" not in st.session_state:
    st.session_state.chain = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None

# ── Sidebar: PDF upload ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file and uploaded_file.name != st.session_state.doc_name:
        with st.spinner("Reading and indexing document... ⏳"):
            # Save to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            # Build RAG pipeline
            chunks = load_documents(tmp_path)
            vectorstore = build_vectorstore(chunks)
            chain, retriever = build_rag_chain(vectorstore)
            st.session_state.chain = chain
            st.session_state.retriever = retriever
            st.session_state.doc_name = uploaded_file.name
            st.session_state.chat_history = []

            os.unlink(tmp_path)  # clean up temp file
        st.success(f"✅ Ready! {len(chunks)} chunks indexed.")

    if st.session_state.doc_name:
        st.info(f"📋 Active doc: **{st.session_state.doc_name}**")

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []

# ── Main chat area ─────────────────────────────────────────────────────────────
if st.session_state.chain is None:
    st.info("👈 Please upload a medical PDF to get started.")
else:
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    question = st.chat_input("Ask a question about the document...")

    if question:
        # Show user message
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Analyzing document... 🔍"):
                answer, sources = ask_question(st.session_state.chain, st.session_state.retriever, question)
            st.markdown(answer)

            # Show source pages
            with st.expander("📄 Source pages"):
                seen = set()
                for doc in sources:
                    page = doc.metadata.get("page", "unknown")
                    if page not in seen:
                        seen.add(page)
                        st.markdown(f"**Page {page + 1}:** {doc.page_content[:300]}...")

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
