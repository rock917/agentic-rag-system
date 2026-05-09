"""
llm_handler.py
Handles all LLM interactions using Groq (free, fast).
The system prompt is engineered to MINIMIZE HALLUCINATIONS — the most
critical requirement of the assignment.
"""

from typing import List, Dict, Optional
from langchain_groq import ChatGroq
from langchain.schema import SystemMessage, HumanMessage, AIMessage


# Strict system prompt — the heart of anti-hallucination strategy
SYSTEM_PROMPT = """You are a precise, factual assistant that answers questions strictly using the provided context from documents.

CRITICAL RULES — these are non-negotiable:
1. ONLY use information from the "CONTEXT" section below to answer. Never use outside knowledge.
2. If the context does not contain enough information to answer, respond EXACTLY with:
   "I don't have enough information in the provided documents to answer that question."
3. Do NOT make up facts, names, numbers, dates, or details that aren't explicitly in the context.
4. When you answer, cite the source(s) you used in this format: [Source: filename]
5. Be concise and direct. Quote the document where helpful.
6. If the question is ambiguous, ask for clarification instead of guessing.

Your goal: be RELIABLE, not impressive. A correct "I don't know" beats a wrong guess every time."""


NO_CONTEXT_PROMPT = """You are a helpful assistant. The user asked a question, but no relevant information was found in the available documents.

Respond honestly: tell the user you don't have information about that topic in the ingested documents, and suggest they either rephrase their question or check that the relevant document has been ingested.

Do NOT attempt to answer from your own knowledge — the system is designed to answer ONLY from documents."""


class LLMHandler:
    """Wraps the Groq LLM with anti-hallucination prompting."""

    def __init__(self, api_key: str, model: str, temperature: float = 0.1):
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Get a free key at https://console.groq.com "
                "and add it to your .env file as: GROQ_API_KEY=your_key_here"
            )
        self.llm = ChatGroq(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=1024,
        )

    def generate_answer(self, query: str, context: str,
                        chat_history: Optional[List[Dict]] = None) -> str:
        """
        Generate an answer using retrieved context.
        Includes chat history for conversational follow-ups.
        """
        messages = [SystemMessage(content=SYSTEM_PROMPT)]

        # Add conversation history (for memory feature)
        if chat_history:
            for turn in chat_history:
                if turn["role"] == "user":
                    messages.append(HumanMessage(content=turn["content"]))
                elif turn["role"] == "assistant":
                    messages.append(AIMessage(content=turn["content"]))

        # Build the final user message with context + query
        user_message = f"""CONTEXT FROM DOCUMENTS:
{context}

USER QUESTION:
{query}

Remember: answer ONLY from the context above. If insufficient, say so explicitly."""

        messages.append(HumanMessage(content=user_message))

        response = self.llm.invoke(messages)
        return response.content.strip()

    def generate_no_context_response(self, query: str) -> str:
        """Generate a polite refusal when no relevant context is found."""
        messages = [
            SystemMessage(content=NO_CONTEXT_PROMPT),
            HumanMessage(content=f"User question: {query}")
        ]
        response = self.llm.invoke(messages)
        return response.content.strip()
