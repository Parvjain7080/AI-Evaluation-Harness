"""A tiny stand-in for "your AI app": a separate web service the harness tests over HTTP.

    python -m uvicorn examples.demo_app:app --port 9000

POST /chat  {"question": "..."}  ->  {"answer": "...", "context": [...], "sources": [...]}
Set DEMO_DEGRADED=true before starting it to get a deliberately worse version.
"""
import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from connectors.mock_connector import MockRAGConnector

KNOWLEDGE_BASE = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"
brain = MockRAGConnector.from_file(KNOWLEDGE_BASE, degraded=os.environ.get("DEMO_DEGRADED", "").lower() == "true")

app = FastAPI(title="Demo AI app")


class Ask(BaseModel):
    question: str


@app.post("/chat")
def chat(body: Ask):
    reply = brain.ask(body.question)
    return {"answer": reply.answer, "context": reply.retrieved_context, "sources": reply.retrieved_sources}
