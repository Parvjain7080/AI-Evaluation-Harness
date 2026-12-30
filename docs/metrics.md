# Metrics

Every metric returns a score from 0 to 1 where **higher is better**, plus a short reason. A test case
passes when every metric that applies to it meets its threshold. Metrics that don't apply (for example
a retrieval metric on a case where nothing was retrieved) are skipped, not scored as zero.

List them with `GET /evaluation/metrics`. Run LLM-judged ones by naming them in `POST /runs`:

```json
{"dataset_id": 1, "app_name": "demo", "connector": {"type": "mock"},
 "metrics": ["answer_token_f1", "deepeval_faithfulness", "ragas_context_recall"],
 "thresholds": {"deepeval_faithfulness": 0.7}, "limit_cases": 10}
```

## Lexical metrics (no model, run by default)

| Metric | Inputs | Scoring | Limits |
|---|---|---|---|
| `answer_token_f1` | answer, expected answer | F1 of overlapping words, after lowercasing and dropping punctuation and a/an/the | Compares words, not meaning. A correct answer in different words scores low. |
| `source_hit_rate` | expected sources, retrieved sources | share of expected sources that were retrieved | Needs the app to report source ids that match the dataset. |
| `abstains_when_unanswerable` | answer, category | 1 if the answer contains a refusal phrase, else 0, only on `unanswerable` cases | Phrase list is English only; a refusal worded differently counts as an answer. |

## DeepEval metrics (judged by the local Ollama model)

| Metric | Inputs | What the judge does | Limits |
|---|---|---|---|
| `deepeval_answer_relevancy` | question, answer | splits the answer into statements, judges each as relevant or not | measures relevance, not truth |
| `deepeval_faithfulness` | answer, retrieved context | extracts claims from the answer, checks each against the context | only as good as claim extraction; skipped when nothing was retrieved |
| `deepeval_contextual_precision` | question, expected answer, retrieved context | judges each chunk's relevance, rewards relevant chunks ranked first | chunk order matters; needs an expected answer |
| `deepeval_contextual_recall` | expected answer, retrieved context | checks whether each statement of the expected answer is supported by the context | needs a complete expected answer |
| `deepeval_no_hallucination` | answer, `expected_context` | compares the answer with the reference context; 1.0 = agrees, lower = contradicts | uses the dataset's expected context, not what was retrieved. In deepeval 4.x higher is better; older releases inverted it, which is why the version is pinned |
| `deepeval_answer_correctness` | question, answer, expected answer | GEval with a fixed rubric: contradictions and missing key facts lower the score, wording is ignored | a rubric-based judgement; can vary between runs |

## RAGAS metrics (judged by the local Ollama model)

| Metric | Inputs | What the judge does | Limits |
|---|---|---|---|
| `ragas_faithfulness` | question, answer, retrieved context | claims in the answer that can be inferred from the context | skipped when nothing was retrieved |
| `ragas_context_precision` | question, expected answer, retrieved context | relevance of each chunk, weighted towards early ranks | needs an expected answer |
| `ragas_context_recall` | question, expected answer, retrieved context | share of expected-answer statements supported by the context | needs an expected answer |
| `ragas_factual_correctness` | answer, expected answer | breaks both into claims and scores agreement (F1) | long answers produce many judge calls |
| `ragas_answer_relevancy` | question, answer | judge writes questions the answer would fit; score is their embedding similarity to the real question | needs sentence-transformers (`pip install -r requirements-embeddings.txt`); downloads an embedding model on first use |

## About the judge

- The judge is a model served by Ollama (`EVAL_JUDGE_MODEL`, default `llama3.1:8b`). Nothing leaves your machine, and telemetry from both libraries is switched off.
- **Speed**: every LLM metric makes several judge calls per test case. Start with `limit_cases` of 5 to 10.
- **Reliability**: small models (under about 7B) often return malformed JSON or disagree with themselves between runs. A case where a metric fails shows `status: error` with the reason, and its other scores are kept. Treat LLM-judged scores as a signal, not ground truth, and compare runs made with the same judge.
- **Different judges give different numbers.** Don't compare a run judged by one model with a run judged by another.
- `GET /evaluation/judge` tells you whether Ollama is reachable and the model is installed. `POST /runs` refuses LLM metrics up front if it isn't.
