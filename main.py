"""
main.py
Simple CLI interface for the Agentic RAG system.
Usage:
    python main.py
"""

from src.config import (
    VECTOR_DB_DIR, COLLECTION_NAME, EMBEDDING_MODEL, EMBEDDING_DEVICE,
    GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE,
    TOP_K, SIMILARITY_THRESHOLD, MAX_CONVERSATION_HISTORY
)
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm_handler import LLMHandler
from src.agent import RAGAgent


def main():
    print("=" * 60)
    print("🤖 AGENTIC RAG CHATBOT (CLI)")
    print("=" * 60)

    # Initialize all components
    print("\nInitializing system...\n")
    vector_store = VectorStore(
        persist_dir=VECTOR_DB_DIR,
        collection_name=COLLECTION_NAME,
        embedding_model=EMBEDDING_MODEL,
        device=EMBEDDING_DEVICE
    )

    if vector_store.count() == 0:
        print("❌ Vector DB is empty. Run `python ingest.py` first.")
        return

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

    print("\n✅ Ready! Ask questions about your documents.")
    print("   Commands: 'reset' to clear memory, 'exit' to quit.\n")

    while True:
        try:
            query = input("👤 You: ").strip()

            if not query:
                continue
            if query.lower() in ("exit", "quit", "q"):
                print("👋 Goodbye!")
                break
            if query.lower() == "reset":
                agent.reset_memory()
                print("🔄 Conversation memory cleared.\n")
                continue

            print("\n🤖 Agent: ", end="", flush=True)
            result = agent.chat(query)
            print(result["answer"])

            if result["sources"]:
                print(f"\n📚 Sources: {', '.join(result['sources'])}")
            print(f"🔧 Action: {result['action_taken']}\n")
            print("-" * 60)

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()
