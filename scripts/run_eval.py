"""Part 2 evidence: run the evaluation and write reports/evaluation.md.

    python scripts/run_eval.py                # everything (needs an API key)
    python scripts/run_eval.py --no-llm       # classification + routing only
    python scripts/run_eval.py --negative-control

Classification and routing run offline; only response quality needs a key.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd                                        # noqa: E402

from trustline import database as db                       # noqa: E402
from trustline.config import LLM_MODEL, REPORTS_DIR, has_api_key   # noqa: E402
from trustline.evaluation import (                         # noqa: E402
    classification_report,
    confusion_matrix,
    evaluate_classification,
    evaluate_responses,
    evaluate_routing,
    run_negative_control,
    summarize,
)
from trustline.orchestrator import SupportDesk             # noqa: E402

REPORT_PATH = REPORTS_DIR / "evaluation.md"


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the TrustLine agents.")
    parser.add_argument("--no-llm", action="store_true", help="rule-based mode only")
    parser.add_argument("--negative-control", action="store_true",
                        help="also prove the grader rejects wrong replies")
    parser.add_argument("--skip-responses", action="store_true",
                        help="skip the QAEvalChain pass even with a key")
    args = parser.parse_args()

    db.init_db()
    if not db.list_customers():
        db.seed_database()

    use_llm = not args.no_llm and has_api_key()
    desk = SupportDesk.create(use_llm=use_llm, write_logs=True)
    print(f"Mode: {desk.mode}  Model: {LLM_MODEL if use_llm else '(none)'}")

    print("1/3 classification ...", flush=True)
    classification = evaluate_classification(desk)
    print("2/3 routing ...", flush=True)
    routing = evaluate_routing(desk)

    responses = None
    if use_llm and not args.skip_responses:
        print("3/3 response quality ...", flush=True)
        responses = evaluate_responses(desk)
    else:
        print("3/3 response quality skipped (no key or --skip-responses)")

    stats = summarize(classification, routing, responses)

    lines = [
        "# TrustLine - evaluation report",
        "",
        f"Mode: **{desk.mode}**" + (f" (`{LLM_MODEL}`)" if use_llm else ""),
        "",
        "## Summary",
        "",
    ]
    for section, block in stats.items():
        lines.append(f"**{section}**")
        lines += [f"- {k}: {v}" for k, v in block.items()]
        lines.append("")

    lines += [
        "## 1. Classification test-case coverage",
        "",
        f"{len(classification)} labelled messages, including deliberately awkward "
        "cases (praise wrapping an open issue, an angry status enquiry, a problem "
        "phrased as a question).",
        "",
        "### Per-label scores", "", md(classification_report(classification)), "",
        "### Confusion matrix (rows = expected, columns = predicted)", "",
        md(confusion_matrix(classification).reset_index()), "",
    ]
    misses = classification[~classification["correct"]]
    lines += ["### Misclassified", "",
              md(misses[["message", "expected", "predicted", "tests"]])
              if len(misses) else "None.", ""]

    lines += [
        "## 2. Agent routing success rate",
        "",
        "A case counts as routed successfully only when the right agent ran **and** "
        "the database side effect is correct: a complaint inserted an unresolved "
        "ticket whose number appears in the reply; a status query reported the "
        "status the row actually holds; praise wrote nothing.",
        "",
        md(routing[["message", "expected_agent", "actual_agent", "db_action",
                    "routed_successfully", "requirement"]]),
        "",
    ]

    if responses is not None:
        lines += [
            "## 3. Response quality (QAEvalChain + rubric)",
            "",
            "QAEvalChain grades whether the reply carries the same outcome as the "
            "reference. The rubric pass scores empathy, clarity and policy "
            "compliance out of 5 - policy meaning the reply promised no refund, "
            "compensation or resolution time, and invented no facts.",
            "",
            md(responses[["message", "classification", "qa_eval_grade", "empathy",
                          "clarity", "policy", "rubric_note"]]),
            "", "### Replies", "",
        ]
        for _, row in responses.iterrows():
            lines += [f"**{row['message']}**", "", f"> {row['reply']}", ""]

    if args.negative_control:
        if desk.llm is None:
            lines += ["## Negative control", "", "Skipped: needs an API key.", ""]
        else:
            print("negative control ...", flush=True)
            control = run_negative_control(desk.llm)
            lines += [
                "## Negative control",
                "",
                "Known-bad replies fed straight to the grader. A perfect score above "
                "is only meaningful if this table shows the harness rejecting them.",
                "", md(control), "",
            ]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    classification.to_csv(REPORTS_DIR / "classification_results.csv", index=False)
    routing.to_csv(REPORTS_DIR / "routing_results.csv", index=False)
    if responses is not None:
        responses.to_csv(REPORTS_DIR / "response_results.csv", index=False)

    print(f"\nWrote {REPORT_PATH}")
    for section, block in stats.items():
        print(f"  {section}: {block}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
