"""Part 1, step 4 - agent coordination, as a LangGraph state machine.

SupportDesk is the only object the UI and the evaluation harness talk to. One
call to `handle()` walks the graph from the brief:

    classify ──► route ──┬──► feedback_handler ──► END
                         └──► query_handler    ──► END

and returns the reply together with everything the Part-2 logging requirement
asks for: the classification, its confidence and source, the route taken, the
database action, the ticket id, per-step latencies and any error.

**Why a graph for a single-hop router.** Capstone 2's routing really is one hop -
classify once, dispatch to one of two handlers - and a hand-written coordinator
would be shorter. The graph earns its place for three other reasons: the nodes
and edges are a declared, inspectable plan rather than control flow buried in an
`if`, which is exactly what the Part-2 "planning breakdown" view has to display;
adding a third agent means adding a node, not editing a dispatcher; and it is the
same shape the agentic capstone uses, so the two projects read alike. The
alternatives - a hand-rolled coordinator, or a LangChain AgentExecutor letting
the model pick tools - are both viable here; see README for the trade-offs.

Session memory stays outside the graph. `ConversationMemory` spans *turns*, while
graph state lives for one turn, so a checkpointer would be the wrong tool.

Every run is written to `agent_logs` and appended to a JSONL file, so the Logs
tab and `scripts/run_eval.py` read the same history rather than each keeping
their own.
"""
from __future__ import annotations

import json
import operator
import time
import uuid
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, StateGraph

from . import database as db
from .classifier_agent import ClassifierAgent, mentions_status, refers_back
from .config import CLASSIFIER_MODEL, LLM_MODEL, ROUTES, RUN_LOG_PATH, has_api_key
from .feedback_agent import FeedbackHandlerAgent
from .llm import build_llm
from .query_agent import QueryHandlerAgent
from .schemas import AgentResult, Classification, TraceEvent

GUEST = db.GUEST_CUSTOMER


class DeskState(TypedDict, total=False):
    """State for one turn through the graph.

    `trace` is reduced with `operator.add`, so each node appends its own events
    without needing to know what ran before it.
    """

    message: str
    customer: dict
    use_memory: bool
    classification: Classification
    carried_ticket: str | None
    route: str
    result: AgentResult
    trace: Annotated[list[TraceEvent], operator.add]


@dataclass
class ConversationMemory:
    """A windowed buffer of prior turns, so the desk has session context.

    Kept small on purpose: the agents each act on a single message, and a long
    history would let an earlier complaint bleed into a later thank-you.
    """

    max_turns: int = 8
    turns: list[dict] = field(default_factory=list)

    def add(self, message: str, reply: str, label: str, ticket: str | None) -> None:
        self.turns.append({"message": message, "reply": reply,
                           "label": label, "ticket_number": ticket})
        self.turns = self.turns[-self.max_turns:]

    def recent_tickets(self) -> list[str]:
        """Ticket numbers raised earlier in this session, newest first."""
        seen = [t["ticket_number"] for t in reversed(self.turns) if t["ticket_number"]]
        return list(dict.fromkeys(seen))

    def as_text(self) -> str:
        if not self.turns:
            return "(no previous turns)"
        return "\n".join(
            f"Customer: {t['message']}\nTrustLine ({t['label']}): {t['reply']}"
            for t in self.turns
        )

    def clear(self) -> None:
        self.turns.clear()

    def __len__(self) -> int:
        return len(self.turns)


class SupportDesk:
    """The multi-agent coordinator, compiled once per desk."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        *,
        db_path=None,
        memory: ConversationMemory | None = None,
        write_logs: bool = True,
        classifier_llm: BaseChatModel | None = None,
    ):
        self.llm = llm
        self.db_path = db_path
        self.memory = memory or ConversationMemory()
        self.write_logs = write_logs
        self.classifier = ClassifierAgent(classifier_llm if classifier_llm is not None else llm)
        self.feedback_handler = FeedbackHandlerAgent(llm, db_path=db_path)
        self.query_handler = QueryHandlerAgent(llm, db_path=db_path)
        db.init_db(db_path)
        self.graph = self._build_graph()

    @classmethod
    def create(cls, *, use_llm: bool = True, **kwargs) -> "SupportDesk":
        """Build a desk, falling back to rule-based mode without a credential."""
        if not (use_llm and has_api_key()):
            return cls(None, **kwargs)
        llm = build_llm()
        classifier_llm = (llm if CLASSIFIER_MODEL == LLM_MODEL
                          else build_llm(CLASSIFIER_MODEL))
        return cls(llm, classifier_llm=classifier_llm, **kwargs)

    @property
    def mode(self) -> str:
        return "llm" if self.llm is not None else "rule-based"

    # --------------------------------------------------------------- graph
    def _build_graph(self):
        graph = StateGraph(DeskState)
        graph.add_node("classify", self._node_classify)
        graph.add_node("route", self._node_route)
        graph.add_node("feedback_handler", self._node_feedback)
        graph.add_node("query_handler", self._node_query)

        graph.set_entry_point("classify")
        graph.add_edge("classify", "route")
        graph.add_conditional_edges(
            "route", lambda state: state["route"],
            {"feedback_handler": "feedback_handler", "query_handler": "query_handler"},
        )
        graph.add_edge("feedback_handler", END)
        graph.add_edge("query_handler", END)
        return graph.compile()

    def plan(self) -> dict:
        """The declared graph, for the UI's planning-breakdown view."""
        g = self.graph.get_graph()
        return {
            "nodes": [n for n in g.nodes if n not in ("__start__", "__end__")],
            "edges": [f"{e.source} -> {e.target}" for e in g.edges],
            "entry_point": "classify",
        }

    # --------------------------------------------------------------- nodes
    def _node_classify(self, state: DeskState) -> DeskState:
        t0 = time.perf_counter()
        classification = self.classifier.classify(state["message"])
        elapsed = (time.perf_counter() - t0) * 1000
        events = [TraceEvent(
            "classifier", f"{classification.label} ({classification.confidence:.0%})",
            classification.as_dict(), elapsed,
        )]

        # A follow-up like "any update?" carries no number; memory supplies the
        # one raised earlier in this session. This is the only place memory
        # changes a decision, and it is recorded in the trace when it fires.
        carried = None
        if (state.get("use_memory") and classification.label == "Query"
                and not classification.ticket_number
                and (mentions_status(state["message"]) or refers_back(state["message"]))):
            recent = self.memory.recent_tickets()
            if recent:
                carried = recent[0]
                events.append(TraceEvent(
                    "memory", f"No number in message; carried #{carried} from session",
                    {"recent_tickets": recent},
                ))
        return {"classification": classification, "carried_ticket": carried,
                "trace": events}

    def _node_route(self, state: DeskState) -> DeskState:
        label = state["classification"].label
        route = ROUTES.get(label, "feedback_handler")
        return {"route": route,
                "trace": [TraceEvent("router", f"-> {route}",
                                     {"label": label, "agent": route})]}

    def _node_feedback(self, state: DeskState) -> DeskState:
        return self._run_handler(state, self.feedback_handler.handle(
            state["message"], state["customer"], label=state["classification"].label
        ))

    def _node_query(self, state: DeskState) -> DeskState:
        classification = state["classification"]
        return self._run_handler(state, self.query_handler.handle(
            state["message"], state["customer"],
            ticket_number=classification.ticket_number or state.get("carried_ticket"),
        ))

    def _run_handler(self, state: DeskState, result: AgentResult) -> DeskState:
        """Shared tail of both handler nodes: wrap the result in a trace event."""
        return {"result": result, "trace": [TraceEvent(
            state["route"],
            result.details.get("outcome") or result.details.get("branch", "handled"),
            {k: v for k, v in result.as_dict().items() if k != "response"},
        )]}

    # ----------------------------------------------------------------- run
    def handle(self, message: str, customer: dict | None = None, *,
               use_memory: bool = True) -> dict:
        """Classify one message, route it, and return the reply plus its trace."""
        customer = customer or GUEST
        run_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()

        final: DeskState = self.graph.invoke({
            "message": message, "customer": customer,
            "use_memory": use_memory, "trace": [],
        })

        classification: Classification = final["classification"]
        result: AgentResult = final["result"]
        total_ms = (time.perf_counter() - started) * 1000

        # The handler node cannot time itself without double-counting the graph's
        # own overhead, so the handler's latency is attributed here.
        trace = final["trace"]
        measured = sum(e.latency_ms or 0 for e in trace)
        if trace and trace[-1].latency_ms is None:
            trace[-1].latency_ms = max(total_ms - measured, 0.0)

        record = {
            "run_id": run_id,
            "ts": db.now_iso(),
            "customer_id": customer.get("customer_id"),
            "customer_name": customer.get("name"),
            "user_message": message,
            "classification": classification.label,
            "confidence": classification.confidence,
            "classifier_source": classification.source,
            "classifier_reasoning": classification.reasoning,
            "route": final["route"],
            "agent": result.agent,
            "response": result.response,
            "ticket_number": result.ticket_number,
            "db_action": result.db_action,
            "success": result.success,
            "error": result.error,
            "latency_ms": total_ms,
            "template_used": result.template_used,
            "mode": self.mode,
            "plan": self.plan(),
            "trace": [e.as_dict() for e in trace],
        }

        if use_memory:
            # Only tickets we actually touched are worth carrying forward. A
            # number the customer mistyped, or one no row matched, must not
            # become the referent of the next "any update on that?".
            remembered = (result.ticket_number
                          if result.db_action == "insert"
                          or result.details.get("outcome") == "found"
                          else None)
            self.memory.add(message, result.response, classification.label, remembered)
        if self.write_logs:
            self._persist(record)
        return record

    # ------------------------------------------------------------ logging
    def _persist(self, record: dict) -> None:
        """Write to agent_logs and to the JSONL trace file.

        Logging must never break a customer reply, so failures here are recorded
        on the record itself rather than raised.
        """
        try:
            db.log_agent_run(record, self.db_path)
        except Exception as exc:
            record["log_error"] = f"db: {exc}"
        try:
            RUN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with RUN_LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            record["log_error"] = f"{record.get('log_error', '')} jsonl: {exc}".strip()

    def reset(self) -> None:
        self.memory.clear()
