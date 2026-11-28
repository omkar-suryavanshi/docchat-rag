"""Turn retrieved chunks into an answer.

* If an OpenAI-compatible LLM is configured (env vars below), it writes a grounded
  answer that cites sources like [1], [2].
* Otherwise it falls back to an extractive answer: the sentences from the retrieved
  chunks that are most similar to the question. No API key needed.

Env vars (works with Groq, OpenAI, Gemini's OpenAI endpoint, Ollama, LM Studio...):
  LLM_BASE_URL  e.g. https://api.groq.com/openai/v1   or  http://localhost:11434/v1
  LLM_API_KEY   your key (any string for local servers)
  LLM_MODEL     e.g. llama-3.1-8b-instant
"""
from __future__ import annotations

import os
import re

import httpx
import numpy as np

SYSTEM = ("You answer questions using ONLY the numbered context passages. "
          "Cite passages like [1] or [2] after each claim. If the answer is not in the context, "
          "say you don't know. Be concise.")


def llm_configured() -> bool:
    return bool(os.getenv("LLM_BASE_URL") and os.getenv("LLM_MODEL"))


def build_prompt(question: str, contexts: list[dict]) -> str:
    blocks = [f"[{i}] ({c['source']}, p.{c['page']}) {c['text']}" for i, c in enumerate(contexts, 1)]
    return "Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


def llm_answer(question: str, contexts: list[dict], timeout: float = 60) -> str:
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    resp = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY', 'none')}"},
        json={"model": os.environ["LLM_MODEL"], "temperature": 0.1,
              "messages": [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": build_prompt(question, contexts)}]},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def extractive_answer(question: str, contexts: list[dict], encode, top_n: int = 3) -> str:
    """Pick the sentences closest in meaning to the question, tagged with their passage number."""
    sents, tags = [], []
    for i, c in enumerate(contexts, 1):
        for s in re.split(r"(?<=[.!?])\s+", c["text"]):
            if len(s.split()) >= 5:
                sents.append(s.strip())
                tags.append(i)
    if not sents:
        return "I couldn't find an answer in the documents."
    sims = encode(sents) @ encode([question])[0]
    best = sorted(np.argsort(-sims)[:top_n])          # keep original reading order
    return " ".join(f"{sents[j]} [{tags[j]}]" for j in best)


def answer(question: str, contexts: list[dict], encode) -> tuple[str, str]:
    """Returns (answer_text, mode) where mode is 'llm' or 'extractive'."""
    if llm_configured():
        try:
            return llm_answer(question, contexts), "llm"
        except Exception as e:  # network / quota problems -> still give an answer
            return extractive_answer(question, contexts, encode) + f"\n\n_(LLM unavailable: {e})_", "extractive"
    return extractive_answer(question, contexts, encode), "extractive"
