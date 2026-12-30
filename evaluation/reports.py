"""Evaluation reports as JSON, CSV or HTML, built from plain dicts (no database access here).

Everything that ends up in the HTML is escaped, and CSV cells that a spreadsheet could read as a
formula are prefixed with a quote, because questions and answers come from outside the program.
"""
import csv
import html
import io
import json
from datetime import datetime, timezone

from evaluation.regression import rolled_up_scores

MAX_TEXT = 400
FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def build_report(run: dict, results: list[dict], comparison: dict | None) -> dict:
    """run is RunOut as a dict, results are ResultOut dicts, comparison is ComparisonOut or None."""
    summary = run.get("summary") or {}
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run,
        "dimensions": rolled_up_scores(summary.get("metric_averages", {})),
        "thresholds": (run.get("config") or {}).get("thresholds", {}),
        "gate": run.get("verdict_details"),
        "comparison": comparison,
        "failed_cases": [r for r in results if r["status"] != "passed"],
        "results": results,
    }
    report["recommendations"] = recommendations(report)
    return report


def recommendations(report: dict) -> list[str]:
    """Rule-based suggestions. They point at where to look; they are not a diagnosis."""
    run, dims, out = report["run"], report["dimensions"], []
    total = run.get("total_cases") or 0

    if run.get("verdict") == "failed":
        out.append("This run failed the quality gate. Don't ship it until the failed checks listed in this report are resolved, or the gate is changed on purpose.")
    if total and (run.get("error_cases") or 0) / total > 0.05:
        out.append(f"{run['error_cases']} of {total} test cases ended in an error. Check that the app (or the judge model) is reachable and answering in the expected format before trusting any score.")
    if dims.get("faithfulness", 1) < 0.7:
        out.append("Faithfulness is low: answers contain claims the retrieved context doesn't support. Tell the model to answer only from the context and to say so when it can't, and lower its temperature.")
    if dims.get("retrieval_quality", 1) < 0.7:
        out.append("Retrieval quality is low: relevant documents are often missed or ranked low. Try smaller chunks with some overlap, a larger top_k, a stronger embedding model, or hybrid keyword plus vector search.")
    if dims.get("answer_correctness", 1) < 0.6:
        out.append("Answers often differ from the expected answers. Review the prompt, and check whether the golden answers are worded very differently (word-overlap metrics penalise rewording).")
    if dims.get("answer_relevancy", 1) < 0.7:
        out.append("Answers drift away from the question. Ask for direct, concise answers and remove unrelated context from the prompt.")
    if dims.get("hallucination_resistance", 1) < 0.7:
        out.append("The app answers questions it should decline, or accepts false premises. Add an explicit instruction to refuse when the context lacks the answer, and keep testing the unanswerable and hallucination categories.")

    comparison = report.get("comparison")
    if comparison:
        if comparison["regressed_count"]:
            out.append(f"{comparison['regressed_count']} test cases got worse than the baseline; the regression section lists the worst first, and it is the quickest place to find what changed.")
        for d in comparison["dimensions"]:
            if d["change"] is not None and d["change"] <= -0.1:
                out.append(f"{d['name']} fell from {d['baseline']:.2f} to {d['candidate']:.2f} against the baseline.")
    for check in (report.get("gate") or {}).get("checks", []):
        if check["status"] == "failed" and check["name"] in ("latency_increase", "token_increase", "cost_increase"):
            out.append(f"{check['message'].capitalize()}. Look at model size, top_k and prompt length.")
    if not out:
        out.append("No problems found by these checks. Compare against a baseline to catch regressions as the app changes.")
    return out


# ---------- JSON / CSV ----------

def to_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False, default=str)


def _safe_cell(value):
    if isinstance(value, str) and value.startswith(FORMULA_START):
        return "'" + value
    return value


def to_csv(report: dict) -> str:
    results = report["results"]
    metric_names = sorted({name for r in results for name in r["scores"]})
    columns = ["case_id", "category", "status", *metric_names, "latency_ms", "prompt_tokens",
               "completion_tokens", "error", "question", "expected_answer", "actual_answer"]
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    for r in results:
        row = {**r, **{m: r["scores"].get(m) for m in metric_names}}
        writer.writerow([_safe_cell(row.get(c)) if c in ("question", "expected_answer", "actual_answer", "error", "case_id")
                         else row.get(c) for c in columns])
    return buffer.getvalue()


# ---------- HTML ----------

_CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1c1f24;--muted:#667085;--line:#e4e7ec;--card:#f7f8fa;--ok:#157f3d;--bad:#b42318;--warn:#a15c07}
@media(prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#e8eaed;--muted:#9aa1ad;--line:#2b2f36;--card:#1c1f25;--ok:#4cc27a;--bad:#f2766b;--warn:#e0a244}}
*{box-sizing:border-box}body{margin:0;padding:2rem 1rem;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1000px;margin:0 auto}h1{font-size:1.5rem;margin:.2rem 0}h2{font-size:1.1rem;margin:2rem 0 .6rem}
.muted{color:var(--muted)}.badge{display:inline-block;padding:.15rem .7rem;border-radius:99px;font-weight:600;font-size:.85rem;border:1px solid currentColor}
.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:.6rem}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.7rem .9rem}
.card b{display:block;font-size:1.3rem}table{width:100%;border-collapse:collapse;font-size:.9rem}th,td{text-align:left;padding:.4rem .6rem;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}.scroll{overflow-x:auto}.case{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.6rem .9rem;margin:.5rem 0}
.case p{margin:.2rem 0}ul{padding-left:1.2rem}code{font-size:.85em}
"""


def _e(value) -> str:
    return html.escape("" if value is None else str(value))


def _clip(value, limit: int = MAX_TEXT) -> str:
    text = "" if value is None else str(value)
    return _e(text if len(text) <= limit else text[:limit] + "…")


def _num(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _signed(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:+.{digits}f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _case_block(r: dict) -> str:
    scores = ", ".join(f"{_e(k)} {v:.2f}" for k, v in r["scores"].items()) or "no scores"
    reasons = "; ".join(f"{_e(k)}: {_clip(v, 160)}" for k, v in r["reasons"].items() if v)
    error = f'<p class="bad">Error: {_clip(r["error"])}</p>' if r.get("error") else ""
    return (
        f'<div class="case"><b>{_e(r["case_id"])}</b> <span class="muted">{_e(r["category"])} · {_e(r["status"])}</span>'
        f'<p><b>Q:</b> {_clip(r["question"])}</p><p><b>Expected:</b> {_clip(r["expected_answer"])}</p>'
        f'<p><b>Got:</b> {_clip(r["actual_answer"])}</p><p class="muted">{scores}</p>'
        + (f'<p class="muted">{reasons}</p>' if reasons else "") + error + "</div>"
    )


def to_html(report: dict) -> str:
    run, summary = report["run"], report["run"].get("summary") or {}
    verdict = run.get("verdict")
    badge_class = {"passed": "ok", "failed": "bad"}.get(verdict, "muted")
    badge = f'<span class="badge {badge_class}">{_e((verdict or "no verdict").upper())}</span>'
    results = report["results"]
    parts: list[str] = []

    parts.append(f"<h1>Evaluation report: {_e(run['app_name'])} {_e(run['app_version'])} {badge}</h1>")
    parts.append(f'<p class="muted">Run {_e(run["id"])} · generated {_e(report["generated_at"])}</p>')

    cards = [
        ("Overall score", _num(run.get("overall_score"))), ("Pass rate", _num(summary.get("pass_rate"))),
        ("Cases", f"{run['passed_cases']}/{run['total_cases']} passed"), ("Failed", str(run["failed_cases"])),
        ("Errors", str(run["error_cases"])), ("Avg latency", f"{_num(summary.get('avg_latency_ms'), 1)} ms"),
        ("Duration", f"{_num(run.get('duration_s'), 1)} s"),
    ]
    parts.append('<div class="cards">' + "".join(f'<div class="card"><span class="muted">{_e(k)}</span><b>{_e(v)}</b></div>' for k, v in cards) + "</div>")

    judge = (run.get("config") or {}).get("judge_model")
    info = [("App model", run["model_name"]), ("Dataset", f"{run['dataset_name']} v{run['dataset_version']}"),
            ("Status", run["status"]), ("Started", run.get("started_at")), ("Finished", run.get("finished_at")),
            ("Judge model", judge or "none (lexical metrics only)"), ("Total tokens", summary.get("total_tokens")),
            ("Estimated cost (USD)", summary.get("estimated_cost_usd"))]
    parts.append("<h2>Run information</h2>" + _table(["", ""], [[_e(k), _e(v if v is not None else "n/a")] for k, v in info]))

    averages = summary.get("metric_averages", {})
    thresholds = report["thresholds"]
    if averages:
        rows = [[_e(m), _num(v), _num(thresholds.get(m), 2)] for m, v in sorted(averages.items())]
        parts.append("<h2>Metric scores</h2>" + _table(["Metric", "Average", "Pass threshold"], rows))
        parts.append("<h2>Quality dimensions</h2>" + _table(["Dimension", "Average"], [[_e(k), _num(v)] for k, v in sorted(report["dimensions"].items())]))

    gate = report.get("gate")
    if gate:
        icon = {"passed": '<span class="ok">passed</span>', "failed": '<span class="bad">FAILED</span>', "skipped": '<span class="muted">skipped</span>'}
        rows = [[_e(c["name"]), icon.get(c["status"], _e(c["status"])), _e(c["message"])] for c in gate["checks"]]
        parts.append("<h2>Quality gate</h2>" + _table(["Check", "Result", "Detail"], rows))

    cmp = report.get("comparison")
    if cmp:
        parts.append(f"<h2>Regression analysis</h2><p>Compared with <b>{_e(cmp['baseline_label'])}</b> ({'from the baseline file' if cmp['baseline_run_id'] is None else 'run ' + str(cmp['baseline_run_id'])}) on {cmp['compared_cases']} shared test cases.</p>")
        for w in cmp["warnings"]:
            parts.append(f'<p class="warn">Warning: {_e(w)}</p>')

        def delta_row(d):
            cls = "bad" if (d["change"] or 0) < 0 else ("ok" if (d["change"] or 0) > 0 else "")
            return [_e(d["name"]), _num(d["baseline"]), _num(d["candidate"]), f'<span class="{cls}">{_signed(d["change"])}</span>']

        rows = [delta_row(cmp["overall"]), delta_row(cmp["pass_rate"])] + [delta_row(d) for d in cmp["dimensions"]]
        parts.append(_table(["Measure", "Baseline", "This run", "Change"], rows))
        parts.append("<p class='muted'>Latency, tokens and cost: " + "; ".join(
            f"{_e(d['name'])} {_num(d['baseline'], 2)} to {_num(d['candidate'], 2)}" for d in (cmp["latency_ms"], cmp["tokens"], cmp["cost_usd"])) + "</p>")
        if cmp["regressed_cases"]:
            parts.append(f"<h3>Test cases that got worse ({cmp['regressed_count']})</h3>" + _table(
                ["Case", "Category", "Was", "Now", "Score change"],
                [[_e(c["case_id"]), _e(c["category"]), _e(c["baseline_status"]), _e(c["candidate_status"]), _signed(c["score_change"])]
                 for c in cmp["regressed_cases"][:15]]))
        if cmp["fixed_count"]:
            parts.append(f"<p class='ok'>{cmp['fixed_count']} test cases that failed in the baseline now pass.</p>")

    failed = report["failed_cases"]
    parts.append(f"<h2>Failed test cases ({len(failed)})</h2>")
    parts.extend(_case_block(r) for r in failed[:30])
    if len(failed) > 30:
        parts.append(f'<p class="muted">{len(failed) - 30} more are in the JSON and CSV reports.</p>')
    if not failed:
        parts.append('<p class="ok">None.</p>')

    halluc = [r for r in failed if r["category"] == "hallucination"][:5]
    if halluc:
        parts.append("<h2>Hallucination examples</h2>")
        parts.extend(_case_block(r) for r in halluc)

    with_hits = [r for r in results if "source_hit_rate" in r["scores"]]
    good = [r for r in with_hits if r["scores"]["source_hit_rate"] >= 1.0][:3]
    bad = [r for r in with_hits if r["scores"]["source_hit_rate"] < 1.0][:5]
    if with_hits:
        def retrieval_row(r):
            return [_e(r["case_id"]), _clip(r["question"], 120), _e(", ".join(r["retrieved_sources"]) or "none"), f"{r['scores']['source_hit_rate']:.2f}"]
        parts.append("<h2>Retrieval examples</h2><h3>Relevant document retrieved</h3>" + _table(["Case", "Question", "Retrieved sources", "Hit rate"], [retrieval_row(r) for r in good]))
        parts.append("<h3>Relevant document missed</h3>" + (_table(["Case", "Question", "Retrieved sources", "Hit rate"], [retrieval_row(r) for r in bad]) if bad else "<p class='ok'>None.</p>"))

    parts.append("<h2>Recommendations</h2><p class='muted'>Rule-based suggestions: places to look, not a diagnosis.</p><ul>"
                 + "".join(f"<li>{_e(r)}</li>" for r in report["recommendations"]) + "</ul>")

    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Evaluation report: run {_e(run['id'])}</title><style>{_CSS}</style></head><body><main>{''.join(parts)}</main></body></html>")


RENDERERS = {
    "json": (to_json, "application/json"),
    "csv": (to_csv, "text/csv; charset=utf-8"),
    "html": (to_html, "text/html; charset=utf-8"),
}
