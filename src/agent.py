"""
agent.py
The agentic layer. This is what makes our RAG system "Agentic RAG".
Instead of blindly retrieving + generating, the agent:
  1. Decides what to do based on the query (tool routing)
  2. Maintains conversation memory
  3. Refuses to hallucinate when no relevant context is found
  4. Returns structured responses with sources
"""

from typing import Dict, List
from collections import deque
from src.retriever import Retriever
from src.llm_handler import LLMHandler


class RAGAgent:
    """
    Agentic RAG system that orchestrates retrieval, reasoning, and generation.

    Tools available to the agent:
      - retrieve_context: search the vector DB for relevant chunks
      - answer_with_context: generate factual answer from retrieved chunks
      - refuse_to_answer: politely decline when no relevant info is found
    """

    def __init__(self, retriever: Retriever, llm_handler: LLMHandler,
                 max_history: int = 5):
        self.retriever = retriever
        self.llm_handler = llm_handler
        # Conversation memory: deque automatically drops oldest when full
        self.chat_history: deque = deque(maxlen=max_history * 2)  # *2 for user+assistant pairs

    def chat(self, user_query: str) -> Dict:
        """
        Main entry point. Process a user query through the full agent pipeline.

        Returns a dict with:
          - answer: the LLM's response
          - sources: list of documents used
          - retrieved_chunks: raw chunks for debugging/transparency
          - action_taken: which "tool" the agent chose (for explainability)
        """
        # Quick safety check on input
        if not user_query or not user_query.strip():
            return {
                "answer": "Please ask a question.",
                "sources": [],
                "retrieved_chunks": [],
                "action_taken": "rejected_empty_query"
            }

        # ===== TOOL 1: RETRIEVE =====
        # The agent decides: "Let me search the knowledge base first"
        chunks, has_relevant = self.retriever.retrieve(user_query)

        # ===== TOOL 2: DECISION =====
        # The agent reasons: "Did I find anything useful?"
        if not has_relevant:
            # Agent decides: refuse rather than hallucinate
            answer = self.llm_handler.generate_no_context_response(user_query)
            result = {
                "answer": answer,
                "sources": [],
                "retrieved_chunks": [],
                "action_taken": "refused_no_relevant_context"
            }
        else:
            # ===== TOOL 3: GENERATE WITH CONTEXT =====
            context = self.retriever.format_context(chunks)
            history_list = list(self.chat_history)

            answer = self.llm_handler.generate_answer(
                query=user_query,
                context=context,
                chat_history=history_list
            )

            # Extract unique sources for citation display
            sources = list({chunk["source"] for chunk in chunks})

            result = {
                "answer": answer,
                "sources": sources,
                "retrieved_chunks": chunks,
                "action_taken": "answered_from_context"
            }

        # ===== UPDATE MEMORY =====
        self.chat_history.append({"role": "user", "content": user_query})
        self.chat_history.append({"role": "assistant", "content": result["answer"]})

        return result

    def reset_memory(self) -> None:
        """Clear conversation history — useful between sessions."""
        self.chat_history.clear()

    def get_history(self) -> List[Dict]:
        """Return current conversation history."""
        return list(self.chat_history)
