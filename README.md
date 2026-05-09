# Agentic RAG System

A production-ready Agentic Retrieval-Augmented Generation (RAG) platform for document intelligence and question answering. The system ingests unstructured documents, builds a persistent semantic index, and generates grounded responses using retrieved context to ensure high factual accuracy and minimize hallucinations.

Designed with modular components for document processing, vector search, agent orchestration, and conversational interfaces, the platform can be deployed as both a command-line application and a web-based chat system.

---

## Core Capabilities

- Multi-format document ingestion (PDF, TXT, CSV)
- Context-preserving text chunking with configurable overlap
- Local embedding generation using Sentence Transformers
- Persistent semantic vector storage with ChromaDB
- Similarity-based retrieval with confidence thresholding
- Grounded response generation using Groq-hosted Llama models
- Source attribution for every answer
- Command-line and web-based interfaces


---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────┐
│                  USER INTERFACE (Streamlit )            │
└────────────────────────────┬─────────────────────────────────┘
                             │
                  ┌──────────▼───────────┐
                  │     RAG AGENT        │
                  │  (Decision Engine)   │
                  └──────────┬───────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌────────────────┐  ┌──────────────────┐  ┌────────────────┐
│   RETRIEVER    │  │   LLM HANDLER    │  │     MEMORY     │
│ (ChromaDB +    │  │  (Groq + strict  │  │ (Conversation  │
│  threshold)    │  │   system prompt) │  │   context)     │
└────────┬───────┘  └──────────────────┘  └────────────────┘
         │
         ▼
┌────────────────┐
│  VECTOR STORE  │
│   (ChromaDB)   │
└────────────────┘
```

---

## Project Structure

```text
agentic-rag-system/
│
├── data/
│   ├── documents/          # Source documents to ingest
│   └── chroma_db/          # Persistent vector database
│
├── src/
│   ├── config.py           # Central configuration and constants
│   ├── document_loader.py  # PDF, TXT, and CSV loading utilities
│   ├── chunker.py          # Recursive text splitting logic
│   ├── vector_store.py     # ChromaDB wrapper and persistence layer
│   ├── retriever.py        # Semantic search and threshold filtering
│   ├── llm_handler.py      # Groq LLM integration and prompts
│   └── agent.py            # Orchestration, routing, and memory
│
├── ingest.py               # Document ingestion pipeline
├── main.py                 # Command-line chat interface
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
└── README.md               # Project documentation
```

---

## File Responsibilities

### `ingest.py`
Executes the offline indexing pipeline:
1. Loads documents from `data/documents/`
2. Splits them into overlapping chunks
3. Generates embeddings
4. Stores vectors and metadata in ChromaDB

### `src/config.py`
Defines all configurable parameters such as chunk size, overlap, retrieval depth, similarity threshold, and model names.

### `src/document_loader.py`
Provides format-specific loaders for PDF, TXT, and CSV files and normalizes extracted text.

### `src/chunker.py`
Splits large documents into semantically coherent chunks to improve retrieval accuracy.

### `src/vector_store.py`
Initializes and manages the ChromaDB collection, embedding model, and persistence.

### `src/retriever.py`
Performs similarity search and filters low-confidence results before they reach the language model.

### `src/llm_handler.py`
Builds strict prompts and sends grounded context to the Groq-hosted LLM.

### `src/agent.py`
Coordinates retrieval, decision-making, memory updates, and source citation assembly.

### `main.py`
Provides a terminal-based interface for querying the knowledge base.

### `app.py`
Implements a Streamlit chat UI with conversation history and source display.

---

## Processing Workflow

1. Documents are placed in `data/documents/`
2. `ingest.py` loads and chunks the content
3. Embeddings are generated locally
4. Vectors are stored in ChromaDB
5. User submits a query via CLI or web UI
6. The agent retrieves the most relevant chunks
7. Results below the similarity threshold are discarded
8. The LLM generates an answer strictly from retrieved context
9. Sources are returned with the response
10. Conversation memory is updated for follow-up questions

---

## Anti-Hallucination Strategy

| Layer | Mechanism |
|------|-----------|
| Retrieval Filtering | Removes chunks below the similarity threshold |
| Empty-Context Refusal | Returns a refusal when no relevant evidence is found |
| Strict Prompting | Instructs the model to answer only from provided context |
| Low Temperature | Encourages deterministic, factual responses |

Fallback response:

> I don't have enough information in the provided documents to answer that question.

---

## Technology Stack

| Layer | Technology |
|------|------------|
| Programming Language | Python 3.10+ |
| LLM Inference | Groq (Llama 3.3 70B Versatile) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | ChromaDB |
| Orchestration Framework | LangChain |
| Web Interface | Streamlit |
| Configuration | python-dotenv |

---

## Configuration Parameters

| Parameter | Default | Purpose |
|----------|---------|---------|
| `CHUNK_SIZE` | 800 | Number of characters per chunk |
| `CHUNK_OVERLAP` | 100 | Shared context between chunks |
| `TOP_K` | 4 | Number of retrieved chunks |
| `SIMILARITY_THRESHOLD` | 0.3 | Minimum relevance score |
| `LLM_TEMPERATURE` | 0.1 | Response determinism |

---

## Quick Start

```bash
git clone <repository-url>
cd agentic-rag-system

python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate   # Linux/macOS

pip install -r requirements.txt
```

Create a `.env` file and add:

```env
GROQ_API_KEY=your_api_key_here
```

Add documents to:

```text
data/documents/
```

Build the vector index:

```bash
python ingest.py
```

Launch the web interface:

```bash
streamlit run app.py
```

Or use the command-line interface:

```bash
python main.py
```

---

## Scalability Roadmap

- Hybrid search (semantic + keyword)
- Cross-encoder reranking
- Redis caching
- FastAPI deployment
- Streaming responses
- Multi-user namespaces
- Incremental document updates
- Monitoring and analytics

---

## License

MIT