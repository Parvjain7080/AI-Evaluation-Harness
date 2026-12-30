## Evaluation quality gate: ✅ PASSED

`demo-rag` @ `1.1-good` on `golden-qa v1.0`: 44/104 cases passed, overall score 0.446.

### Against the baseline

| measure | baseline | this run | change |
|---|---|---|---|
| overall_score | 0.446 | 0.446 | +0.000 |
| pass_rate | 0.423 | 0.423 | +0.000 |
| answer_correctness | 0.370 | 0.370 | +0.000 |
| hallucination_resistance | 0.000 | 0.000 | +0.000 |
| retrieval_quality | 0.968 | 0.968 | +0.000 |

0 test cases got worse, 0 got fixed.


### Suggestions

- Answers often differ from the expected answers. Review the prompt, and check whether the golden answers are worded very differently (word-overlap metrics penalise rewording).
- The app answers questions it should decline, or accepts false premises. Add an explicit instruction to refuse when the context lacks the answer, and keep testing the unanswerable and hallucination categories.

The full HTML, JSON and CSV reports are in the `evaluation-reports` artifact of this workflow run.
