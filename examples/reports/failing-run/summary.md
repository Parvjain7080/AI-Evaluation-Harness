## Evaluation quality gate: ❌ FAILED

`demo-rag` @ `2.0-degraded` on `golden-qa v1.0`: 0/104 cases passed, overall score 0.013.

### Failed checks

- **min_overall_score**: overall score 0.013, minimum 0.400
- **min_pass_rate**: pass rate 0.000, minimum 0.350
- **min_score:retrieval_quality**: retrieval_quality 0.000, minimum 0.900
- **overall_drop**: overall score 0.446 to 0.013 (-0.433), allowed drop 0.020
- **score_drop:answer_correctness**: answer_correctness 0.370 to 0.038 (-0.332), allowed drop 0.050
- **score_drop:retrieval_quality**: retrieval_quality 0.968 to 0.000 (-0.968), allowed drop 0.050
- **pass_rate_drop**: pass rate 0.423 to 0.000 (-0.423), allowed drop 0.050
- **regressed_cases**: 91 test cases got worse, allowed 3

### Against the baseline

| measure | baseline | this run | change |
|---|---|---|---|
| overall_score | 0.446 | 0.013 | -0.433 |
| pass_rate | 0.423 | 0.000 | -0.423 |
| answer_correctness | 0.370 | 0.038 | -0.332 |
| hallucination_resistance | 0.000 | 0.000 | +0.000 |
| retrieval_quality | 0.968 | 0.000 | -0.968 |

91 test cases got worse, 0 got fixed.


### Suggestions

- This run failed the quality gate. Don't ship it until the failed checks listed in this report are resolved, or the gate is changed on purpose.
- Retrieval quality is low: relevant documents are often missed or ranked low. Try smaller chunks with some overlap, a larger top_k, a stronger embedding model, or hybrid keyword plus vector search.
- Answers often differ from the expected answers. Review the prompt, and check whether the golden answers are worded very differently (word-overlap metrics penalise rewording).
- The app answers questions it should decline, or accepts false premises. Add an explicit instruction to refuse when the context lacks the answer, and keep testing the unanswerable and hallucination categories.
- 91 test cases got worse than the baseline; the regression section lists the worst first, and it is the quickest place to find what changed.
- answer_correctness fell from 0.37 to 0.04 against the baseline.
- retrieval_quality fell from 0.97 to 0.00 against the baseline.

The full HTML, JSON and CSV reports are in the `evaluation-reports` artifact of this workflow run.
