"""
ingest.py
Run this ONCE to ingest all documents into the vector database.
Usage:
    python ingest.py            # Add new documents
    python ingest.py --reset    # Clear DB and re-ingest everything
"""

import sys
import argparse
from src.config import (
    DATA_DIR, VECTOR_DB_DIR, COLLECTION_NAME,
    EMBEDDING_MODEL, EMBEDDING_DEVICE,
    CHUNK_SIZE, CHUNK_OVERLAP
)
from src.document_loader import DocumentLoader
from src.chunker import TextChunker
from src.vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into vector DB")
    parser.add_argument("--reset", action="store_true",
                        help="Clear existing DB before ingesting")
    args = parser.parse_args()

    print("=" * 60)
    print("📥 AGENTIC RAG — DOCUMENT INGESTION PIPELINE")
    print("=" * 60 + "\n")

    # Step 1: Load all documents
    print("STEP 1/3: Loading documents...")
    loader = DocumentLoader(DATA_DIR)
    documents = loader.load_all()

    if not documents:
        print(f"❌ No documents found in {DATA_DIR}")
        print(f"   Please add PDF/TXT/CSV files to that folder and try again.")
        sys.exit(1)

    # Step 2: Chunk them
    print("STEP 2/3: Chunking documents...")
    chunker = TextChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = chunker.chunk_documents(documents)

    # Step 3: Embed and store
    print("STEP 3/3: Embedding and storing in vector DB...")
    vector_store = VectorStore(
        persist_dir=VECTOR_DB_DIR,
        collection_name=COLLECTION_NAME,
        embedding_model=EMBEDDING_MODEL,
        device=EMBEDDING_DEVICE
    )

    if args.reset:
        vector_store.reset()

    vector_store.add_chunks(chunks)

    print("=" * 60)
    print(f"✅ INGESTION COMPLETE — {vector_store.count()} chunks indexed")
    print("=" * 60)
    print("\nNext step: run `streamlit run app.py` or `python main.py`")


if __name__ == "__main__":
    main()
