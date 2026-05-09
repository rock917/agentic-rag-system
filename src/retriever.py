"""
retriever.py
Retrieves relevant context for a user query.
Critical anti-hallucination layer: filters out low-quality matches BEFORE
sending them to the LLM. If nothing is relevant enough, the agent will
honestly say "I don't know" instead of making things up.
"""

from typing import List, Dict, Tuple
from src.vector_store import VectorStore


class Retriever:
    """Retrieves context with relevance filtering."""

    def __init__(self, vector_store: VectorStore, top_k: int = 4,
                 similarity_threshold: float = 0.3):
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(self, query: str) -> Tuple[List[Dict], bool]:
        """
        Retrieve top-K relevant chunks for the query.
        Returns (chunks, has_relevant_context) tuple.

        has_relevant_context is False if no chunk passes the similarity threshold —
        this signals the agent to refuse answering rather than hallucinate.
        """
        # Get raw results from vector store
        results = self.vector_store.search(query, top_k=self.top_k)

        if not results:
            return [], False

        # Filter by similarity threshold (anti-hallucination guardrail)
        relevant = [r for r in results if r["score"] >= self.similarity_threshold]

        has_relevant = len(relevant) > 0
        return relevant, has_relevant

    def format_context(self, chunks: List[Dict]) -> str:
        """
        Format retrieved chunks into a clean context string for the LLM.
        Includes source citations so the LLM (and user) can verify claims.
        """
        if not chunks:
            return ""

        context_parts = []
        for i, chunk in enumerate(chunks, start=1):
            source_info = chunk["source"]
            if "page" in chunk["metadata"]:
                source_info += f" (page {chunk['metadata']['page']})"
            elif "row" in chunk["metadata"]:
                source_info += f" (row {chunk['metadata']['row']})"

            context_parts.append(
                f"[Source {i}: {source_info}]\n{chunk['content']}"
            )

        return "\n\n---\n\n".join(context_parts)
