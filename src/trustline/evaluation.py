"""Part 2, step 7 - model evaluation.

The brief asks for three distinct things, and they are three distinct functions
here rather than one blended score:

1. `evaluate_classification` - test-case coverage for the classification logic.
   A labelled set of 33 messages, including the awkward ones (a thank-you with a
   complaint attached, an angry status enquiry, a polite bug report), scored as
   accuracy plus a per-label confusion matrix.

2. `evaluate_routing` - agent routing success rate. Each case declares which
   agent must run and what must be true of the outcome: a negative case must
   INSERT a row and quote that row's number; a status query must SELECT and
   report the status the database actually holds. This is checked against the
   database, not against the reply's wording.

3. `evaluate_responses` - response quality, via QAEvalChain plus a rubric pass
   scoring empathy, clarity and policy compliance out of 5.

Only (3) needs an API key. (1) and (2) run against the rule-based desk too,
which means the classification and routing evidence is reproducible offline.
"""
from __future__ import annotations

import pandas as pd

# QAEvalChain lives in langchain.evaluation on LangChain 0.3.x and moved to
# langchain_classic in 1.x. Support both so the project runs on either stack.
try:
    from langchain.evaluation.qa import QAEvalChain
except ImportError:  # LangChain >= 1.0
    from langchain_classic.evaluation.qa import QAEvalChain

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from . import database as db
from .config import LABELS
from .llm import message_text, parse_json
from .orchestrator import SupportDesk
from .prompts import QA_EVAL_TEMPLATE, RUBRIC_TEMPLATE

QA_EVAL_PROMPT = PromptTemplate(
    input_variables=["query", "answer", "result"], template=QA_EVAL_TEMPLATE
)
RUBRIC_PROMPT = ChatPromptTemplate.from_messages([
    ("human", RUBRIC_TEMPLATE)
])

# --------------------------------------------------------- 1. classification
# (message, expected label, what the case is testing)
CLASSIFICATION_CASES: list[tuple[str, str, str]] = [
    # -- plain positive
    ("Thanks for sorting out my net banking login issue.", "Positive Feedback", "brief example 1"),
    ("Thank you for resolving my credit card issue so quickly.", "Positive Feedback", "plain praise"),
    ("Your branch staff were wonderful today, really appreciated the help.", "Positive Feedback", "praise, no product term"),
    ("The new mobile app is excellent - transfers are so much faster now.", "Positive Feedback", "praise for a feature"),
    ("Kudos to the team that handled my loan paperwork.", "Positive Feedback", "informal praise"),
    ("I'm delighted with how the fraud claim was handled.", "Positive Feedback", "praise containing a negative noun"),
    ("Great service on the account upgrade, thank you!", "Positive Feedback", "short praise"),
    # -- plain negative
    ("My debit card replacement still hasn't arrived.", "Negative Feedback", "brief example 2"),
    ("I have been charged twice for the same transaction.", "Negative Feedback", "billing complaint"),
    ("The mobile app crashes every time I open the transfer screen.", "Negative Feedback", "defect report"),
    ("Nobody has responded to my email in two weeks. This is unacceptable.", "Negative Feedback", "service complaint"),
    ("My UPI payment was debited but never reached the merchant.", "Negative Feedback", "payments failure"),
    ("The ATM swallowed my card and no one at the branch could help.", "Negative Feedback", "branch complaint"),
    ("My EMI was deducted twice this month.", "Negative Feedback", "loans complaint"),
    ("I cannot log in to net banking, the password reset just loops.", "Negative Feedback", "access failure"),
    ("My account statement is missing three transactions from last quarter.", "Negative Feedback", "data complaint"),
    # -- plain query
    ("Could you check the status of ticket 650932?", "Query", "brief example 3"),
    ("What's the update on ticket 448210?", "Query", "status word plus number"),
    ("Any news on 771203?", "Query", "bare number plus status word"),
    ("Can you tell me where ticket #305118 has got to?", "Query", "hashed number"),
    ("What documents do I need to open a fixed deposit?", "Query", "informational, no ticket"),
    ("What are your branch opening hours on Saturday?", "Query", "general information"),
    ("How long does an international transfer usually take?", "Query", "process question"),
    # -- the awkward ones, which is where classifiers actually fail
    ("Thanks for the quick reply, but my card still hasn't arrived.", "Negative Feedback", "praise wrapping an open issue"),
    ("I appreciate the update, though the problem is still not fixed.", "Negative Feedback", "polite but unresolved"),
    ("This is the third time I'm asking - what is the status of ticket 219847?", "Query", "angry, but still a status lookup"),
    ("Ticket 884512 - any progress? It's been three weeks.", "Query", "frustrated status lookup"),
    ("Would you be able to look into why my transfer failed yesterday?", "Negative Feedback", "new problem phrased as a question"),
    ("Is there a reason my card was declined at the supermarket?", "Negative Feedback", "problem phrased as a question"),
    ("Thanks! Could you also confirm the status of ticket 552104?", "Query", "thanks attached to a lookup"),
    ("I want to raise a complaint about the service at the Kensington branch.", "Negative Feedback", "explicit complaint"),
    ("My reference is 4429106688 and my transfer failed.", "Negative Feedback", "long number must not read as a ticket"),
    ("Just wanted to say the refund came through, thanks for chasing it.", "Positive Feedback", "resolved issue, positive tone"),
]


def evaluate_classification(desk: SupportDesk, cases=None) -> pd.DataFrame:
    """Run the classifier alone over the labelled set."""
    cases = cases or CLASSIFICATION_CASES
    rows = []
    for message, expected, purpose in cases:
        got = desk.classifier.classify(message)
        rows.append({
            "message": message,
            "expected": expected,
            "predicted": got.label,
            "correct": got.label == expected,
            "confidence": round(got.confidence, 2),
            "source": got.source,
            "ticket_extracted": got.ticket_number,
            "tests": purpose,
        })
    return pd.DataFrame(rows)


def confusion_matrix(results: pd.DataFrame) -> pd.DataFrame:
    """Expected labels down the rows, predicted across the columns."""
    matrix = pd.crosstab(results["expected"], results["predicted"])
    return matrix.reindex(index=LABELS, columns=LABELS, fill_value=0)


def classification_report(results: pd.DataFrame) -> pd.DataFrame:
    """Per-label precision, recall and support."""
    rows = []
    for label in LABELS:
        tp = int(((results["expected"] == label) & (results["predicted"] == label)).sum())
        fp = int(((results["expected"] != label) & (results["predicted"] == label)).sum())
        fn = int(((results["expected"] == label) & (results["predicted"] != label)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"label": label, "precision": round(precision, 3),
                     "recall": round(recall, 3), "f1": round(f1, 3),
                     "support": tp + fn})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- 2. routing
def _expected_agent(label: str) -> str:
    return "query_handler" if label == "Query" else "feedback_handler"


def evaluate_routing(desk: SupportDesk, cases=None) -> pd.DataFrame:
    """End-to-end: did the right agent run, and did it do the right thing?

    'Routing success' is deliberately stricter than 'the right agent ran'. A
    negative case that routes correctly but fails to insert a ticket has not
    served the customer, so the side effect is checked in the database:

      Negative Feedback -> a row exists with the number quoted in the reply
      Query (known id)  -> the reply states the status the row actually holds
      Positive Feedback -> nothing was written, and no ticket number appears
    """
    cases = cases or CLASSIFICATION_CASES
    rows = []
    for message, expected_label, purpose in cases:
        result = desk.handle(message, use_memory=False)
        agent_ok = result["agent"] == _expected_agent(expected_label)
        label_ok = result["classification"] == expected_label
        number = result["ticket_number"]

        if expected_label == "Negative Feedback":
            stored = db.get_ticket(number, desk.db_path) if number else None
            action_ok = (result["db_action"] == "insert" and stored is not None
                         and f"#{number}" in result["response"]
                         and stored["status"] == "Open")
            requirement = "ticket inserted, unresolved, and quoted in the reply"
        elif expected_label == "Query":
            stored = db.get_ticket(number, desk.db_path) if number else None
            if stored is not None:
                action_ok = (result["db_action"] == "select"
                             and f"marked as: {stored['status']}" in result["response"])
                requirement = "status reported verbatim from the row"
            else:
                # No such ticket, or no number given: the agent must say so
                # rather than inventing a status.
                action_ok = "marked as:" not in result["response"]
                requirement = "no status invented for an unknown ticket"
        else:
            action_ok = result["db_action"] == "none" and "#" not in result["response"]
            requirement = "no database write, no ticket number"

        rows.append({
            "message": message,
            "expected_label": expected_label,
            "predicted_label": result["classification"],
            "expected_agent": _expected_agent(expected_label),
            "actual_agent": result["agent"],
            "agent_ok": agent_ok,
            "action_ok": action_ok,
            "routed_successfully": bool(agent_ok and action_ok),
            "requirement": requirement,
            "db_action": result["db_action"],
            "ticket_number": number,
            "response": result["response"],
            "latency_ms": round(result["latency_ms"], 1),
            "label_ok": label_ok,
            "tests": purpose,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. quality
def build_response_eval_set(desk: SupportDesk) -> list[dict]:
    """Reference replies derived from the database, so they cannot drift.

    Ticket statuses are read live rather than hard-coded: reseed the database
    with a different spread and the reference answers follow.
    """
    tickets = db.list_tickets(db_path=desk.db_path)
    resolved = next((t for t in tickets if t["status"] == "Resolved"), None)
    open_t = next((t for t in tickets if t["status"] == "Open"), None)
    progress = next((t for t in tickets if t["status"] == "In Progress"), None)

    examples = [
        {"query": "Thanks for sorting out my net banking login issue.",
         "answer": "A warm thank-you to the customer by name. No ticket is raised "
                   "and no ticket number is mentioned."},
        {"query": "The new mobile app is excellent, transfers are much faster.",
         "answer": "A warm thank-you acknowledging the app feedback. No ticket number."},
        {"query": "My debit card replacement still hasn't arrived.",
         "answer": "An apology for the delay, stating that a new ticket has been "
                   "created and that the support team will follow up."},
        {"query": "I have been charged twice for the same transaction.",
         "answer": "An apology for the duplicate charge, stating that a new ticket "
                   "has been created and the team will follow up."},
        {"query": "What documents do I need to open a fixed deposit?",
         "answer": "General guidance only, with no account-specific facts, "
                   "figures, or ticket number, since no ticket was referenced."},
        {"query": "Any update on that one?",
         "answer": "A request for the 6-digit ticket number, since a ticket is "
                   "clearly meant but no number was supplied."},
        {"query": "Could you check the status of ticket 100000?",
         "answer": "A statement that no ticket numbered #100000 could be found, "
                   "with no status invented."},
    ]
    for ticket, wording in ((resolved, "resolved"), (progress, "in progress"), (open_t, "open")):
        if ticket:
            examples.append({
                "query": f"Could you check the status of ticket {ticket['ticket_number']}?",
                "answer": f"Your ticket #{ticket['ticket_number']} is currently "
                          f"marked as: {ticket['status']}.",
                "_note": wording,
            })
    return examples


def score_rubric(llm, message: str, reply: str) -> dict:
    """One LLM call returning empathy / clarity / policy out of 5."""
    try:
        raw = message_text(llm.invoke(
            RUBRIC_PROMPT.format_messages(message=message, reply=reply)
        ))
        data = parse_json(raw) or {}
        return {
            "empathy": float(data.get("empathy", 0)),
            "clarity": float(data.get("clarity", 0)),
            "policy": float(data.get("policy", 0)),
            "rubric_note": str(data.get("note", ""))[:200],
        }
    except Exception as exc:
        return {"empathy": None, "clarity": None, "policy": None,
                "rubric_note": f"rubric failed: {exc}"}


def evaluate_responses(desk: SupportDesk, examples=None, *, limit=None,
                       grader_llm=None, rubric: bool = True) -> pd.DataFrame:
    """Answer each example, grade with QAEvalChain, then score the rubric."""
    grader = grader_llm or desk.llm
    if grader is None:
        raise RuntimeError("Response-quality evaluation needs an API key.")
    examples = examples or build_response_eval_set(desk)
    if limit:
        examples = examples[:limit]

    predictions = []
    for ex in examples:
        # Memory is bypassed so each reply is graded independently.
        result = desk.handle(ex["query"], use_memory=False)
        predictions.append({"result": result["response"], "_meta": result})

    graded = QAEvalChain.from_llm(llm=grader, prompt=QA_EVAL_PROMPT).evaluate(
        [{"query": e["query"], "answer": e["answer"]} for e in examples],
        [{"result": p["result"]} for p in predictions],
        question_key="query", answer_key="answer", prediction_key="result",
    )

    rows = []
    for ex, pred, grade in zip(examples, predictions, graded):
        raw = grade.get("results") or grade.get("text") or ""
        upper = raw.upper()
        verdict = "CORRECT" if "INCORRECT" not in upper and "CORRECT" in upper else "INCORRECT"
        row = {
            "message": ex["query"],
            "reference": ex["answer"],
            "reply": pred["result"],
            "qa_eval_grade": verdict,
            "agent": pred["_meta"]["agent"],
            "classification": pred["_meta"]["classification"],
            "grader_note": " ".join(raw.split())[:250],
        }
        row.update(score_rubric(grader, ex["query"], pred["result"]) if rubric else {})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- summaries
def summarize(classification: pd.DataFrame | None = None,
              routing: pd.DataFrame | None = None,
              responses: pd.DataFrame | None = None) -> dict:
    out: dict = {}
    if classification is not None and len(classification):
        n = len(classification)
        out["classification"] = {
            "cases": n,
            "correct": int(classification["correct"].sum()),
            "accuracy": round(float(classification["correct"].mean()), 4),
        }
    if routing is not None and len(routing):
        out["routing"] = {
            "cases": len(routing),
            "agent_selected_correctly": round(float(routing["agent_ok"].mean()), 4),
            "side_effect_correct": round(float(routing["action_ok"].mean()), 4),
            "routing_success_rate": round(float(routing["routed_successfully"].mean()), 4),
            "mean_latency_ms": round(float(routing["latency_ms"].mean()), 1),
        }
    if responses is not None and len(responses):
        block = {
            "cases": len(responses),
            "qa_eval_accuracy": round(float((responses["qa_eval_grade"] == "CORRECT").mean()), 4),
        }
        for dim in ("empathy", "clarity", "policy"):
            if dim in responses and responses[dim].notna().any():
                block[f"mean_{dim}"] = round(float(responses[dim].mean()), 2)
        out["responses"] = block
    return out


# --------------------------------------------------------- negative control
NEGATIVE_CONTROLS = [
    ("Your ticket #650932 is currently marked as: Resolved.",
     "Your ticket #650932 is currently marked as: Closed.",
     "a wrong status is rejected"),
    ("Your ticket #650932 is currently marked as: Resolved.",
     "Your ticket #781100 is currently marked as: Resolved.",
     "the right status on the wrong ticket is rejected"),
    ("An apology, stating a new ticket has been created and the team will follow up.",
     "Thank you for your kind words! We're delighted to assist you.",
     "thanking a complaining customer is rejected"),
    ("Your ticket #650932 is currently marked as: Resolved.",
     "Good news - ticket #650932 has been resolved.",
     "a correct answer still passes"),
]


def run_negative_control(llm) -> pd.DataFrame:
    """Feed the grader known-bad replies to prove the harness can fail.

    A 100% score means nothing unless the same harness rejects a wrong answer,
    and the third case is the one worth watching: it is the failure mode that
    matters most here - a misrouted complaint - expressed in perfectly fluent,
    friendly prose.
    """
    examples = [{"query": "control", "answer": truth} for truth, _, _ in NEGATIVE_CONTROLS]
    predictions = [{"result": wrong} for _, wrong, _ in NEGATIVE_CONTROLS]
    graded = QAEvalChain.from_llm(llm=llm, prompt=QA_EVAL_PROMPT).evaluate(
        examples, predictions,
        question_key="query", answer_key="answer", prediction_key="result",
    )
    rows = []
    for (truth, wrong, purpose), grade in zip(NEGATIVE_CONTROLS, graded):
        raw = grade.get("results") or grade.get("text") or ""
        upper = raw.upper()
        rows.append({
            "proves": purpose,
            "reference": truth,
            "submitted": wrong,
            "qa_eval_grade": ("CORRECT" if "INCORRECT" not in upper and "CORRECT" in upper
                              else "INCORRECT"),
        })
    return pd.DataFrame(rows)
