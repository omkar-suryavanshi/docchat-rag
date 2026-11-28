# 📄 DocChat — chat with your PDFs (hybrid RAG with citations)

Upload PDFs and ask questions. DocChat finds the most relevant passages using **hybrid search**
(BM25 keywords + sentence embeddings, merged with Reciprocal Rank Fusion) and answers with
**citations to the exact file and page**. It works without an API key using an extractive mode,
or with any OpenAI-compatible LLM (Groq, OpenAI, Gemini, Ollama).

## Retrieval benchmark: SQuAD v1.1 (2,067 Wikipedia paragraphs, 3,000 questions)

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Latency |
|---|---:|---:|---:|---:|---:|
| BM25 (keywords, built from scratch) | **75.9%** | 91.6% | 94.8% | **0.828** | 0.5 ms |
| Dense (all-MiniLM-L6-v2 + FAISS) | 63.1% | 87.4% | 91.9% | 0.733 | 10 ms |
| **Hybrid (RRF)** | 73.4% | **93.3%** | **96.4%** | 0.819 | 10 ms |

**What I learned:**
- Hybrid search gives the best **Recall@5/10**. That matters most for RAG, because the LLM reads the top-k passages.
- BM25 is best at **rank 1** on SQuAD, because its questions often reuse the passage's exact words.
  Dense embeddings help more when users paraphrase.
- Neither method alone is best on every metric, which is why combining them pays off.

Reproduce: `python evaluate.py --questions 3000` (writes `results/retrieval_benchmark.json`).

## Features

- PDF ingestion with page tracking and overlapping word chunks (no sentence lost at a boundary)
- BM25 implemented from scratch with an inverted index
- Dense retrieval with normalised embeddings and FAISS inner-product search
- Reciprocal Rank Fusion to combine both rankings
- Grounded answers with `[n]` citations, plus a fallback if the LLM is unavailable
- Streamlit chat UI: upload files, switch retrieval modes, inspect sources
- Unit tests for chunking, BM25, tokenisation and RRF

## Run it

```bash
pip install -r requirements.txt
python make_sample_docs.py     # optional: 4 demo PDFs from Wikipedia
streamlit run app.py
```

Optional LLM answers (e.g. a free Groq key):

```bash
# PowerShell
$env:LLM_BASE_URL="https://api.groq.com/openai/v1"; $env:LLM_API_KEY="<your key>"; $env:LLM_MODEL="llama-3.1-8b-instant"
```

## How it works

```
PDF -> pages -> 180-word chunks (40 overlap) -> BM25 index + embedding index (FAISS)
question -> BM25 top-50 + dense top-50 -> RRF -> top-k passages -> LLM (or extractive) -> answer + [citations]
```

## Project structure

```
docchat/ingest.py      PDF loading, cleaning, chunking
docchat/retrieval.py   BM25, dense index, RRF, HybridRetriever
docchat/generate.py    LLM answer with citations / extractive fallback
app.py                 Streamlit UI
evaluate.py            SQuAD retrieval benchmark
tests/                 unit tests (pytest)
```

## Limitations & next steps

- Extractive mode sometimes returns sentence fragments, and it can't say "I don't know". LLM mode handles both.
- Add a cross-encoder re-ranker on the top-20 to improve Recall@1.
- Evaluate end-to-end answer quality, not just retrieval (e.g. faithfulness checks).
- Support scanned PDFs with OCR.
