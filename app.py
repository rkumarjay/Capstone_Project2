"""Part 2, steps 8 and 9 - the Streamlit interface and the debugging view.

Five tabs, mapping to what the brief asks the dashboard to do:

    Chat       accept input and simulate agent routing, showing the path taken
    Scenarios  one-click test cases for each agent role
    Tickets    the support_tickets table, live
    Evaluation classification coverage, routing success rate, QAEvalChain
    Logs       the agent graph, prompt traces, classification output, ticket
               actions, and the per-agent success rate

Everything except the QAEvalChain pass runs without an API key: with no
credential the desk falls back to the rule-based classifier and the brief's
exact reply templates, so the whole UI is demonstrable offline.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

from trustline import database as db
from trustline.config import LLM_MODEL, TICKET_STATUSES, has_api_key
from trustline.orchestrator import SupportDesk

st.set_page_config(page_title="TrustLine", page_icon="🏦", layout="wide")

STATUS_ICON = {"Open": "🔵", "In Progress": "🟡", "Escalated": "🔴",
               "Resolved": "🟢", "Closed": "⚪"}


@st.cache_resource(show_spinner="Preparing the support database...")
def bootstrap() -> dict:
    db.init_db()
    if not db.list_customers():
        db.seed_database()
    return {"seeded": True}


def get_desk(use_llm: bool) -> SupportDesk:
    """One desk per mode, so its conversation memory survives reruns."""
    key = f"desk_{use_llm}"
    if key not in st.session_state:
        st.session_state[key] = SupportDesk.create(use_llm=use_llm)
    return st.session_state[key]


def path_caption(result: dict) -> str:
    agent = result["agent"].replace("_", " ").title()
    return (f"Classifier → **{result['classification']}** "
            f"({result['confidence']:.0%}, {result['classifier_source']}) → **{agent}** "
            f"→ db `{result['db_action']}`"
            + (f" `#{result['ticket_number']}`" if result["ticket_number"] else ""))


def render_result(result: dict) -> None:
    st.markdown(result["response"])
    st.caption(path_caption(result))
    with st.expander("Trace"):
        for event in result["trace"]:
            latency = f" · {event['latency_ms']} ms" if event["latency_ms"] else ""
            st.markdown(f"**{event['step']}** — {event['detail']}{latency}")
            st.json(event["payload"], expanded=False)
        st.caption(
            f"reply source: `{result['template_used']}` · mode: `{result['mode']}` "
            f"· total {result['latency_ms']:.0f} ms · run `{result['run_id']}`"
        )


bootstrap()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🏦 TrustLine")
st.sidebar.caption("Multi-agent banking customer support")

want_llm = st.sidebar.toggle(
    "Use the language model", value=has_api_key(), disabled=not has_api_key(),
    help="Off uses the deterministic classifier and the brief's exact reply templates.",
)
desk = get_desk(bool(want_llm and has_api_key()))

customers = db.list_customers()
options = {f"{c['name']} ({c['segment']})": c for c in customers}
choice = st.sidebar.selectbox("Signed in as", list(options))
customer = options[choice]

st.sidebar.divider()
st.sidebar.write(f"**Mode:** `{desk.mode}`")
st.sidebar.write(f"**Model:** `{LLM_MODEL if desk.llm else 'none'}`")
st.sidebar.write(f"**Memory:** {len(desk.memory)} turn(s)")
counts = db.ticket_status_counts()
st.sidebar.write(f"**Tickets:** {sum(counts.values())}")
if not has_api_key():
    st.sidebar.info("No `ANTHROPIC_API_KEY` — running rule-based. Every tab still works.")

if st.sidebar.button("Clear session memory", width="stretch"):
    desk.reset()
    st.session_state.history = []
    st.rerun()

chat_tab, scen_tab, tickets_tab, eval_tab, logs_tab = st.tabs(
    ["Chat", "Scenarios", "Tickets", "Evaluation", "Logs"]
)

# --------------------------------------------------------------------- chat
with chat_tab:
    st.subheader("Customer support desk")
    st.caption(
        "Type a message as the selected customer. The classifier routes it to the "
        "feedback or query handler; the path and every database action are shown "
        "under each reply."
    )
    st.session_state.setdefault("history", [])

    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.write(turn["user_message"])
        with st.chat_message("assistant"):
            render_result(turn)

    if prompt := st.chat_input("e.g. My debit card replacement still hasn't arrived."):
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Routing..."):
                result = desk.handle(prompt, customer)
            st.session_state.history.append(result)
            st.rerun()

# ---------------------------------------------------------------- scenarios
with scen_tab:
    st.subheader("Test a scenario for each agent role")
    st.caption("One click per role, so every path can be demonstrated without typing.")

    tickets = db.list_tickets()
    known = next((t for t in tickets if t["status"] == "Resolved"), tickets[0] if tickets else None)
    known_number = known["ticket_number"] if known else "650932"

    scenarios = [
        ("Positive feedback → thank-you, no ticket",
         "Thanks for sorting out my net banking login issue."),
        ("Negative feedback → new ticket raised",
         "My debit card replacement still hasn't arrived."),
        (f"Query → status of an existing ticket (#{known_number})",
         f"Could you check the status of ticket {known_number}?"),
        ("Query → ticket number that does not exist",
         "Could you check the status of ticket 100001?"),
        ("Query → a ticket is meant, but no number given",
         "Any update on that one?"),
        ("Query → general question, no ticket involved",
         "What documents do I need to open a fixed deposit?"),
        ("Hard case → praise wrapping an unresolved issue",
         "Thanks for the quick reply, but my card still hasn't arrived."),
        ("Hard case → an angry customer who only wants a status",
         f"This is the third time I'm asking - what is the status of ticket {known_number}?"),
    ]

    for label, message in scenarios:
        with st.container(border=True):
            st.markdown(f"**{label}**")
            st.code(message, language=None)
            if st.button("Run", key=f"scen_{label}"):
                with st.spinner("Routing..."):
                    outcome = desk.handle(message, customer, use_memory=False)
                render_result(outcome)

# ------------------------------------------------------------------ tickets
with tickets_tab:
    st.subheader("support_tickets")
    counts = db.ticket_status_counts()
    cols = st.columns(len(TICKET_STATUSES))
    for col, status in zip(cols, TICKET_STATUSES):
        col.metric(f"{STATUS_ICON[status]} {status}", counts.get(status, 0))

    c1, c2 = st.columns([3, 1])
    with c2:
        mine = st.checkbox("Only this customer", value=False)
    frame = pd.DataFrame(db.list_tickets(customer["customer_id"] if mine else None))
    if frame.empty:
        st.info("No tickets yet.")
    else:
        with c1:
            wanted = st.multiselect("Status", TICKET_STATUSES, default=list(TICKET_STATUSES))
        st.dataframe(frame[frame["status"].isin(wanted)], width="stretch", height=380)

    st.markdown("#### Update a ticket")
    st.caption(
        "The agents only ever insert and read. Moving a ticket forward is a "
        "support-team action, exposed here so a status query can be shown "
        "returning something new."
    )
    u1, u2, u3 = st.columns([2, 2, 1])
    number = u1.text_input("Ticket number", placeholder="6 digits")
    new_status = u2.selectbox("New status", TICKET_STATUSES, index=1)
    if u3.button("Update", width="stretch"):
        if db.get_ticket(number) is None:
            st.error(f"No ticket #{number}.")
        else:
            db.update_ticket_status(number, new_status)
            st.success(f"Ticket #{number} is now {new_status}.")
            st.rerun()

# --------------------------------------------------------------- evaluation
with eval_tab:
    st.subheader("Model evaluation")
    st.caption(
        "Three separate measures, because they fail separately: whether the "
        "classifier picks the right label, whether the right agent then does the "
        "right thing to the database, and whether the reply reads well."
    )

    c1, c2 = st.columns(2)
    if c1.button("Run classification + routing", type="primary", width="stretch"):
        from trustline.evaluation import (
            classification_report, confusion_matrix, evaluate_classification,
            evaluate_routing, summarize,
        )
        with st.spinner("Evaluating..."):
            classification = evaluate_classification(desk)
            routing = evaluate_routing(desk)
        stats = summarize(classification, routing)
        st.session_state["eval_stats"] = stats

        m1, m2, m3 = st.columns(3)
        m1.metric("Classification accuracy", f"{stats['classification']['accuracy']:.0%}")
        m2.metric("Routing success rate", f"{stats['routing']['routing_success_rate']:.0%}")
        m3.metric("Mean latency", f"{stats['routing']['mean_latency_ms']:.1f} ms")

        st.markdown("**Per-label scores**")
        st.dataframe(classification_report(classification), width="stretch")
        st.markdown("**Confusion matrix** (rows expected, columns predicted)")
        st.dataframe(confusion_matrix(classification), width="stretch")

        misses = classification[~classification["correct"]]
        if len(misses):
            st.markdown("**Misclassified**")
            st.dataframe(misses[["message", "expected", "predicted", "tests"]],
                         width="stretch")
        st.markdown("**Routing detail**")
        st.dataframe(
            routing[["message", "expected_agent", "actual_agent", "db_action",
                     "routed_successfully", "requirement"]],
            width="stretch",
        )
        st.download_button("Download routing CSV", routing.to_csv(index=False),
                           "routing_results.csv", "text/csv")

    if c2.button("Run response quality (QAEvalChain)", width="stretch",
                 disabled=desk.llm is None):
        from trustline.evaluation import evaluate_responses, summarize
        with st.spinner("Grading replies..."):
            responses = evaluate_responses(desk)
        stats = summarize(responses=responses)["responses"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("QAEvalChain", f"{stats['qa_eval_accuracy']:.0%}")
        m2.metric("Empathy", f"{stats.get('mean_empathy', 0):.1f} / 5")
        m3.metric("Clarity", f"{stats.get('mean_clarity', 0):.1f} / 5")
        m4.metric("Policy", f"{stats.get('mean_policy', 0):.1f} / 5")
        st.dataframe(responses, width="stretch")
        st.download_button("Download response CSV", responses.to_csv(index=False),
                           "response_results.csv", "text/csv")
    if desk.llm is None:
        st.info("Response-quality grading needs an `ANTHROPIC_API_KEY`.")

# --------------------------------------------------------------------- logs
with logs_tab:
    st.subheader("Logs and debugging")

    st.markdown("#### Agent graph")
    st.caption(
        "The compiled LangGraph, read back from the desk itself rather than "
        "redrawn by hand — so this cannot drift from what actually executes."
    )
    plan = desk.plan()
    g1, g2 = st.columns([1, 2])
    with g1:
        st.write("**Nodes**")
        for node in plan["nodes"]:
            st.write(f"- `{node}`" + (" ← entry" if node == plan["entry_point"] else ""))
    with g2:
        st.write("**Edges**")
        st.code("\n".join(plan["edges"]), language=None)
    with st.expander("Mermaid source"):
        st.code(desk.graph.get_graph().draw_mermaid(), language="text")

    st.divider()
    stats = db.log_stats()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Agent runs", stats["runs"])
    m2.metric("Success rate",
              f"{stats['success_rate']:.0%}" if stats["success_rate"] is not None else "—")
    m3.metric("Failures", stats["failures"])
    m4.metric("Mean latency",
              f"{stats['mean_latency_ms']:.1f} ms" if stats["mean_latency_ms"] else "—")

    if stats["by_route"]:
        st.markdown("**Runs by agent**")
        st.bar_chart(pd.Series(stats["by_route"], name="runs"), horizontal=True)

    logs = pd.DataFrame(db.list_logs(300))
    if logs.empty:
        st.info("No runs logged yet. Send a message in the Chat tab.")
    else:
        shown = ["ts", "customer_id", "user_message", "classification", "confidence",
                 "classifier_source", "route", "ticket_number", "db_action",
                 "success", "latency_ms"]
        st.dataframe(logs[shown], width="stretch", height=380)
        st.download_button("Download log CSV", logs.to_csv(index=False),
                           "agent_logs.csv", "text/csv")
        st.caption(
            "Full prompt traces, including each step's payload, are appended to "
            "`logs/agent_runs.jsonl`."
        )
        if st.button("Clear logs"):
            db.clear_logs()
            st.rerun()
