"""A small keyword-overlap RAG app that needs no models, used for demos and tests.

It is deliberately simple. `degraded=True` ranks the worst passages first, which gives the
regression detector (Phase 4) a version that is reliably worse than the normal one.
"""
import json
import re
import time
from pathlib import Path

from connectors.base import AppConnector, AppResponse

NO_ANSWER = "The provided context does not contain enough information to answer this question."
STOPWORDS = frozenset(
    "a an the is are was were of to in on at for and or by with from as it its this that "
    "what which who whom how why when where does do did can be been has have had name any many much".split()
)


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


class MockRAGConnector(AppConnector):
    name = "mock-rag"

    def __init__(self, documents: list[dict], top_k: int = 2, degraded: bool = False):
        self.top_k = top_k
        self.degraded = degraded
        self._docs = [(d["doc_id"], d["text"], _tokens(d["text"])) for d in documents]

    @classmethod
    def from_file(cls, path: Path, **kwargs) -> "MockRAGConnector":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), **kwargs)

    def ask(self, question: str) -> AppResponse:
        started = time.perf_counter()
        wanted = _tokens(question)
        ranked = sorted(self._docs, key=lambda d: len(wanted & d[2]), reverse=not self.degraded)
        top = ranked[: self.top_k]

        if not self.degraded and len(wanted & top[0][2]) == 0:
            answer = NO_ANSWER
        else:
            sentences = re.split(r"(?<=[.!?])\s+", top[0][1])
            answer = max(sentences, key=lambda s: len(wanted & _tokens(s)))

        context = [text for _, text, _ in top]
        return AppResponse(
            answer=answer,
            retrieved_context=context,
            retrieved_sources=[doc_id for doc_id, _, _ in top],
            latency_ms=(time.perf_counter() - started) * 1000,
            # rough word counts, only so the token columns have something to show
            prompt_tokens=len(question.split()) + sum(len(c.split()) for c in context),
            completion_tokens=len(answer.split()),
        )
