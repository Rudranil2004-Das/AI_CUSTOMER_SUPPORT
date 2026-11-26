# AI Customer Support Assistant (RAG)

A support chatbot that answers **only from a knowledge base**. It retrieves the relevant policy from Pinecone, asks a Groq-hosted Llama model to answer from those passages, and shows the sources it used.

**Stack:** Python, Pinecone (vector DB + hosted embeddings), Groq API, Streamlit.

## How it works

```
Question -> rewrite follow-ups -> embed (Pinecone) -> top-k search -> score filter
         -> prompt with numbered passages -> Groq (streamed) -> citation check -> answer + sources
```

| Concept | Where |
|---|---|
| Chunking by heading | `rag/chunker.py` |
| Embeddings + indexing | `rag/embeddings.py`, `ingest.py` |
| Retrieval + score threshold | `rag/retriever.py` |
| Prompt engineering | `SYSTEM_PROMPT` in `rag/generator.py` |
| Context management | `_trim()` keeps the last 6 messages; `rewrite_query()` makes follow-ups searchable |
| Hallucination reduction | score threshold, no-LLM fallback, "answer only from context" rules, temperature 0.1, citation sanitizer, uncited-answer warning |
| Source citations | `[1]`, `[2]` markers mapped to the Sources panel |
| UI | `app.py` |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Add your `PINECONE_API_KEY` and `GROQ_API_KEY` to `.env`.

## Run

```bash
python ingest.py                # creates the index and uploads the knowledge base
streamlit run app.py
```

You can also click **Rebuild index** in the app sidebar instead of running `ingest.py`.

## Try these

- What is your refund policy?
- My order is delayed. What can I do?
- I can't log in to my account
- Is there a refund on a cancelled pre-order? (follow-up style: ask "how long does it take?" afterwards)
- What's the capital of France? (should decline and offer human support)

## Tune and test

Run `python eval_retrieval.py`. It prints the top match and score for each test question, including off-topic ones. Pick a **minimum score** above the off-topic scores and below the on-topic ones, then set it in `rag/config.py` (or the sidebar slider).

## Use your own knowledge base

Replace the files in `data/knowledge_base/` with your own Markdown. Use one `# Title` and `## Section` headings, then run `python ingest.py --reset`. Update `COMPANY`, `SUPPORT_EMAIL` and `SUPPORT_PHONE` in `rag/config.py`.

## Notes

- The embedding model is `multilingual-e5-large` (1024 dimensions) via Pinecone inference, so no separate embedding provider is needed.
- If Groq retires the default model, set `GROQ_MODEL` in `.env` to a current one.
- Deploy on Streamlit Community Cloud by adding both keys under App settings > Secrets.

## Ideas to extend

Hybrid search (keywords + vectors), a reranker, answer feedback buttons (thumbs up/down logged to a file), PDF ingestion, and a ticket-handoff form when the assistant can't answer.
