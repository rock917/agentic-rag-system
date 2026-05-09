"""
app.py
Streamlit web UI for the Agentic RAG system.
Run with: streamlit run app.py
"""

import streamlit as st
from src.config import (
    VECTOR_DB_DIR, COLLECTION_NAME, EMBEDDING_MODEL, EMBEDDING_DEVICE,
    GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE,
    TOP_K, SIMILARITY_THRESHOLD, MAX_CONVERSATION_HISTORY
)
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm_handler import LLMHandler
from src.agent import RAGAgent


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Agentic RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# INITIALIZE AGENT (cached so it doesn't reload on every interaction)
# ============================================================
@st.cache_resource(show_spinner="🚀 Initializing AI agent...")
def init_agent():
    """Set up the full RAG pipeline. Cached for performance."""
    vector_store = VectorStore(
        persist_dir=VECTOR_DB_DIR,
        collection_name=COLLECTION_NAME,
        embedding_model=EMBEDDING_MODEL,
        device=EMBEDDING_DEVICE
    )
    retriever = Retriever(
        vector_store=vector_store,
        top_k=TOP_K,
        similarity_threshold=SIMILARITY_THRESHOLD
    )
    llm_handler = LLMHandler(
        api_key=GROQ_API_KEY,
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE
    )
    agent = RAGAgent(
        retriever=retriever,
        llm_handler=llm_handler,
        max_history=MAX_CONVERSATION_HISTORY
    )
    return agent, vector_store.count()


# ============================================================
# SESSION STATE
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# HEADER
# ============================================================
st.title("🤖 Agentic RAG Chatbot")
st.caption("Ask questions about your documents. Answers are grounded in the source material.")


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("⚙️ System Status")

    if not GROQ_API_KEY:
        st.error("❌ GROQ_API_KEY not set!")
        st.markdown("""
        1. Get free key: [console.groq.com](https://console.groq.com)
        2. Create `.env` file in project root
        3. Add: `GROQ_API_KEY=your_key`
        """)
        st.stop()

    try:
        agent, doc_count = init_agent()
        st.success(f"✅ Agent ready")
        st.metric("Indexed chunks", doc_count)
    except Exception as e:
        st.error(f"Failed to initialize: {e}")
        st.info("Have you run `python ingest.py`?")
        st.stop()

    if doc_count == 0:
        st.warning("⚠️ No documents in vector DB. Run `python ingest.py` first.")
        st.stop()

    st.divider()
    st.subheader("🔧 Configuration")
    st.code(f"""
LLM: {LLM_MODEL}
Embeddings: {EMBEDDING_MODEL.split('/')[-1]}
Top-K: {TOP_K}
Threshold: {SIMILARITY_THRESHOLD}
    """, language="text")

    st.divider()
    if st.button("🔄 Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        agent.reset_memory()
        st.rerun()

    st.divider()
    st.markdown("### 📖 About")
    st.markdown("""
    This system uses **Agentic RAG**:
    - 🔍 Retrieves relevant context
    - 🛡️ Refuses to answer if no relevant info found
    - 🧠 Remembers conversation history
    - 📚 Cites sources for every answer
    """)


# ============================================================
# CHAT HISTORY DISPLAY
# ============================================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources used"):
                for src in msg["sources"]:
                    st.markdown(f"- `{src}`")
        if msg.get("chunks"):
            with st.expander("🔍 Retrieved context (debug)"):
                for i, chunk in enumerate(msg["chunks"], 1):
                    st.markdown(f"**Chunk {i}** — `{chunk['source']}` (score: {chunk['score']:.3f})")
                    st.text(chunk["content"][:300] + "...")


# ============================================================
# CHAT INPUT
# ============================================================
if user_input := st.chat_input("Ask a question about your documents..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            result = agent.chat(user_input)

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander("📚 Sources used"):
                for src in result["sources"]:
                    st.markdown(f"- `{src}`")

        if result["retrieved_chunks"]:
            with st.expander("🔍 Retrieved context (debug)"):
                for i, chunk in enumerate(result["retrieved_chunks"], 1):
                    st.markdown(f"**Chunk {i}** — `{chunk['source']}` (score: {chunk['score']:.3f})")
                    st.text(chunk["content"][:300] + "...")

        # Save assistant message with metadata
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "chunks": result["retrieved_chunks"]
        })
