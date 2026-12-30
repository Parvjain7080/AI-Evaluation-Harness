"""A small RAG app with a REAL language model: it finds passages in the knowledge base, then asks Ollama to
answer from them. The harness tests it over HTTP, so you get answers, retrieved context and sources.

    ollama pull llama3.2:3b
    python -m uvicorn examples.ollama_rag_app:app --port 9000

POST /chat  {"question": "..."}  ->  {"answer": "...", "context": [...], "sources": [...]}
Settings (environment variables): OLLAMA_URL (default http://localhost:11434), OLLAMA_MODEL (default llama3.2:3b).
"""
import os
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from connectors.mock_connector import NO_ANSWER, MockRAGConnector

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
KNOWLEDGE_BASE = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"

retriever = MockRAGConnector.from_file(KNOWLEDGE_BASE, top_k=2)      # only its retrieval is used here
app = FastAPI(title="Demo RAG app with Ollama")


class Ask(BaseModel):
    question: str


def build_prompt(question: str, passages: list[str]) -> str:
    context = "\n\n".join(passages)
    return (
        "Answer the question using only the context below. Keep the answer to one or two sentences. "
        f"If the context does not contain the answer, reply exactly: {NO_ANSWER}\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


@app.post("/chat")
def chat(body: Ask):
    found = retriever.ask(body.question)                              # retrieved_context and retrieved_sources
    try:
        reply = httpx.post(
            f"{OLLAMA_URL}/api/chat", timeout=180,
            json={"model": OLLAMA_MODEL, "stream": False, "options": {"temperature": 0},
                  "messages": [{"role": "user", "content": build_prompt(body.question, found.retrieved_context)}]},
        )
        reply.raise_for_status()
        answer = reply.json()["message"]["content"].strip()
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama call failed: {type(exc).__name__}") from exc
    return {"answer": answer, "context": found.retrieved_context, "sources": found.retrieved_sources}
