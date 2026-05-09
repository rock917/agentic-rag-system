"""
vector_store.py
Wrapper around ChromaDB for storing and retrieving document embeddings.
ChromaDB is chosen because it's:
  - Free, open-source, runs locally (no API costs)
  - Persistent (survives restarts)
  - Built-in similarity search
"""

from typing import List, Dict
from pathlib import Path
import chromadb
from chromadb.config import Settings
from langchain_huggingface import HuggingFaceEmbeddings


class VectorStore:
    """Manages document embeddings using ChromaDB."""

    def __init__(self, persist_dir: Path, collection_name: str,
                 embedding_model: str, device: str = "cpu"):
        self.persist_dir = str(persist_dir)
        self.collection_name = collection_name

        # Initialize the embedding model (downloads once, then cached locally)
        print(f"🧠 Loading embedding model: {embedding_model}...")
        self.embedder = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True}  # Better cosine similarity
        )

        # Initialize persistent ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )

        # Get or create the collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Cosine similarity for text
        )
        print(f"✅ Vector store ready (existing items: {self.collection.count()})\n")

    def add_chunks(self, chunks: List[Dict]) -> None:
        """Embed and store chunks in the vector database."""
        if not chunks:
            print("⚠️  No chunks to add.")
            return

        print(f"🔢 Generating embeddings for {len(chunks)} chunks...")

        # Extract data for ChromaDB
        ids = [f"chunk_{i}_{chunk['source']}_{chunk['metadata'].get('chunk_id', 0)}"
               for i, chunk in enumerate(chunks)]
        texts = [chunk["content"] for chunk in chunks]

        # Flatten metadata (ChromaDB requires flat dicts with primitive values)
        metadatas = []
        for chunk in chunks:
            meta = {"source": chunk["source"]}
            for k, v in chunk["metadata"].items():
                # Only keep primitive types
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v
            metadatas.append(meta)

        # Generate embeddings in batch
        embeddings = self.embedder.embed_documents(texts)

        # Store in ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"✅ Added {len(chunks)} chunks. Total in DB: {self.collection.count()}\n")

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        """
        Search for the most relevant chunks given a query.
        Returns chunks with their relevance scores.
        """
        # Embed the query using the same model
        query_embedding = self.embedder.embed_query(query)

        # Run similarity search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        # Reshape results into a clean list
        retrieved = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                # Convert distance to similarity score (cosine: similarity = 1 - distance)
                similarity = 1 - dist
                retrieved.append({
                    "content": doc,
                    "source": meta.get("source", "unknown"),
                    "metadata": meta,
                    "score": round(similarity, 4)
                })

        return retrieved

    def reset(self) -> None:
        """Delete the entire collection — useful for re-ingesting fresh."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print("🗑️  Vector store cleared.\n")

    def count(self) -> int:
        return self.collection.count()
