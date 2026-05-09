# 📄 Project Write-Up — Agentic RAG System

## 1. Architecture Decisions

### Why an "Agentic" approach over plain RAG?
Plain RAG always retrieves and always generates. This causes hallucinations when the question is outside the document scope — the LLM still tries to "be helpful" and invents answers. My **Agentic RAG** adds a decision layer: the agent inspects retrieval quality first and chooses between three actions:
1. **Answer with context** (retrieval found relevant chunks)
2. **Refuse** (no chunk passes similarity threshold)
3. **Use memory** (follow-up questions consider conversation history)

This directly addresses the assignment's most important requirement: minimize hallucinations.

### Why ChromaDB over FAISS or Weaviate?
The assignment allowed all three. I chose ChromaDB because:
- **Persistent by default** — survives restarts without manual save/load (FAISS doesn't)
- **Zero-config** — no separate server needed (Weaviate requires Docker)
- **Built-in metadata filtering** — needed for source citations
- Anyone can run it instantly with no setup

### Why Groq + Llama 3.3 over OpenAI?
- **Completely free tier** — zero cost for evaluators to run my code
- **Fastest inference available** — ~10x faster than GPT-4 for the same task
- **Open-weight model** — the company isn't locked into a proprietary vendor
- **OpenAI-compatible API** — easy to swap if needed

### Why local embeddings (sentence-transformers)?
- **Free** — no API costs at scale
- **Private** — documents never leave the user's machine
- **Fast** — `all-MiniLM-L6-v2` runs at thousands of chunks/sec on CPU
- **Good enough** — performs within 5% of larger models on retrieval benchmarks

### Why chunk size 800 with 100 overlap?
Through reasoning about the trade-off:
- Too small (< 300): loses context, retrieval returns fragments without meaning
- Too big (> 1500): embeddings get diluted, retrieval misses specific facts
- 800 chars ≈ 150-200 words ≈ ~1 paragraph — semantically coherent
- 100 overlap prevents losing information at chunk boundaries

### Why temperature 0.1?
The LLM should be **factual, not creative**. Lower temperature = more deterministic output = closer adherence to context. 0.1 (not 0.0) leaves a tiny bit of natural language flexibility.

---

## 2. Anti-Hallucination Strategy (4 Layers)

Hallucinations happen when the LLM fills gaps with invented info. My system blocks this at four layers:

| # | Layer | How it works |
|---|-------|--------------|
| 1 | **Similarity threshold** | Retrieval drops any chunk with cosine similarity < 0.3 |
| 2 | **Empty-context refusal** | If all chunks are filtered out, the agent never calls the LLM with a "make something up" prompt — it returns a structured refusal |
| 3 | **Strict system prompt** | LLM is told 5 explicit rules including "respond EXACTLY with [refusal phrase] when context is insufficient" |
| 4 | **Low temperature (0.1)** | Forces factual decoding over creative completion |

Combined effect: the system would rather say "I don't know" than guess. This is the correct trade-off for a knowledge-base assistant.

---

## 3. Limitations of My Approach

I want to be transparent about what this system **cannot** do well:

1. **English-centric** — `all-MiniLM-L6-v2` is multilingual but performs ~30% worse on non-English queries. For production, I'd switch to `multilingual-e5-large`.

2. **No reranking** — I rely on pure cosine similarity. A cross-encoder reranker (like `bge-reranker-base`) would improve precision by 10-15% but doubles latency.

3. **Lossy CSV ingestion** — Each row is converted to "Column: value | ..." text. This works for tabular data but loses structure for numerical analysis. A SQL agent would handle this better.

4. **Single-collection design** — All documents share one vector space. For multi-tenant or domain-separated use cases, I'd add namespace support.

5. **No streaming responses** — The user waits for the full answer. Streaming tokens would improve perceived speed.

6. **Conversation memory is naive** — I keep last 5 turns verbatim. For long sessions, summarization-based memory would be more efficient and token-cheap.

7. **PDF extraction is basic** — `pypdf` struggles with multi-column layouts, scanned PDFs, and complex tables. For production, I'd add OCR fallback (`unstructured` or `pymupdf`).

8. **No source verification** — The LLM cites sources, but I don't programmatically verify that the cited claim actually appears in the cited chunk. A claim-verification step could catch the rare cases where the LLM still drifts.

9. **Threshold tuning is manual** — `0.3` was chosen heuristically. For a real deployment, I'd tune this on a labeled eval set.

10. **Cold start cost** — First query loads the embedding model (~10s). Subsequent queries are fast. A warm-up endpoint would mitigate this.

---

## 4. Suggestions for Scaling the System

### Short-term wins (1-2 weeks of work)
1. **Add reranking** — cross-encoder reranker after retrieval → +10-15% precision
2. **Hybrid search** — combine semantic (ChromaDB) + lexical (BM25) → better on queries with rare keywords
3. **Streaming responses** — convert to async + stream LLM tokens to Streamlit
4. **Query caching** — Redis cache for {query → answer} on repeated questions

### Medium-term (1-2 months)
5. **Migrate to Pinecone or Qdrant Cloud** — for horizontal scaling beyond one machine
6. **Larger embedding model** — `bge-large` (1024-dim) for better semantic resolution
7. **OCR + layout-aware PDF parsing** — using `unstructured.io` or AWS Textract
8. **Incremental ingestion API** — REST endpoints to add/update/delete documents on the fly
9. **Evaluation harness** — labeled QA test set + automated regression tests on retrieval and generation quality

### Long-term (production-ready)
10. **Multi-modal RAG** — index image content with CLIP embeddings; let the agent retrieve images alongside text
11. **Multi-tenant namespacing** — per-user/per-org document isolation
12. **Authentication + rate limiting** — FastAPI + JWT + per-tenant quotas
13. **Observability** — log retrieval scores, refusal rates, latency p50/p95/p99 to Grafana
14. **Active learning loop** — collect user feedback (👍/👎) and use it to retrain the reranker
15. **Multi-agent orchestration** — break into specialized sub-agents (retriever agent, fact-checker agent, summarizer agent) for complex multi-hop questions

---

## 5. What I Learned

Building this taught me that **good RAG is more about restraint than capability**. The temptation is to make the system answer *every* question impressively. But the right design is one that **knows when to refuse** — that's what makes it trustworthy. Every line of my anti-hallucination code is essentially asking the system to be humbler.

I also learned to value **modularity**: keeping `document_loader`, `chunker`, `vector_store`, `retriever`, `llm_handler`, and `agent` as separate concerns means each can be swapped independently. Want to use Pinecone instead of ChromaDB? Replace one file. Want OpenAI instead of Groq? Replace one file. This is the discipline the assignment's "modular and well-structured" requirement was really about.
