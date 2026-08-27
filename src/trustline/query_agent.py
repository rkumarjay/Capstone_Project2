"""Part 1, step 3 - the Query Handler Agent.

Triggered when the classifier returns "Query". The job is narrow: find the
ticket number in the message, read that row from `support_tickets`, and report
its status.

The status string is never generated. It is read from the database and pasted
into the required sentence; the model may only add one line of context around
it, and the result is rejected if the status sentence went missing. That is what
makes "currently marked as: Resolved" a fact rather than a guess.

Four outcomes have to be distinguished, because collapsing them is how a
support bot loses a customer's trust:
  * number found                    -> report the status verbatim
  * number not in the database      -> say so plainly, do not invent a status
  * no number, but a ticket implied -> ask for the number
  * no number, general question     -> answer generally, claim nothing specific
"""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from . import database as db
from .classifier_agent import extract_ticket_number, mentions_status, refers_back
from .llm import message_text
from .prompts import GENERAL_QUERY_PROMPT, QUERY_PROMPT
from .schemas import AgentResult

STATUS_TEMPLATE = "Your ticket #{ticket_number} is currently marked as: {status}."
NO_NUMBER_TEMPLATE = (
    "Happy to check that for you, {customer_name}. Could you share the 6-digit "
    "ticket number so I can pull up the right record?"
)
NOT_FOUND_TEMPLATE = (
    "I could not find a ticket numbered #{ticket_number} on your account. Please "
    "double-check the number, or let me know the issue and I'll raise a new ticket."
)
GENERAL_TEMPLATE = (
    "I can look up the status of any support ticket for you, {customer_name} - just "
    "send me the 6-digit number. For anything else, our team on the number on the "
    "back of your card or in the app's Help section can go into account specifics."
)


def format_ticket_record(ticket: dict) -> str:
    """Render the stored row for the prompt - only fields the reply may cite."""
    return "\n".join([
        f"ticket_number: {ticket['ticket_number']}",
        f"status: {ticket['status']}",
        f"category: {ticket['category']}",
        f"priority: {ticket['priority']}",
        f"opened: {ticket['created_at'][:10]}",
        f"last_updated: {ticket['updated_at'][:10]}",
        f"description: {ticket['description']}",
        f"resolution_note: {ticket.get('resolution_note') or '(none)'}",
    ])


class QueryHandlerAgent:
    """Step 3 - extract the ticket number, look it up, report the status."""

    name = "query_handler"

    def __init__(self, llm: BaseChatModel | None = None, *, db_path=None):
        self.llm = llm
        self.db_path = db_path

    def handle(self, message: str, customer: dict, *, ticket_number: str | None = None) -> AgentResult:
        name = customer.get("name", "there")
        number = ticket_number or extract_ticket_number(message)

        if not number:
            # The customer clearly means a ticket ("any update on that one?") but
            # gave no number: ask. Otherwise it is a general banking question, and
            # demanding a ticket number would be an unhelpful non-answer.
            if mentions_status(message) or refers_back(message):
                return AgentResult(
                    self.name, NO_NUMBER_TEMPLATE.format(customer_name=name),
                    db_action="none", template_used="template",
                    details={"outcome": "missing_ticket_number"},
                )
            return self._handle_general(message, name)

        ticket = db.get_ticket(number, self.db_path)
        if ticket is None:
            return AgentResult(
                self.name, NOT_FOUND_TEMPLATE.format(ticket_number=number),
                ticket_number=number, db_action="select", template_used="template",
                details={"outcome": "ticket_not_found"},
            )

        status = ticket["status"]
        response = STATUS_TEMPLATE.format(ticket_number=number, status=status)
        used = "template"
        if self.llm is not None:
            try:
                generated = message_text(self.llm.invoke(QUERY_PROMPT.format_messages(
                    message=message, customer_name=name, ticket_number=number,
                    status=status, ticket_record=format_ticket_record(ticket),
                )))
                # Guardrail: keep the generated reply only if the exact status
                # sentence survived. A paraphrased status is a changed status.
                if generated and response in generated:
                    response, used = generated, "llm"
            except Exception:
                pass  # the verbatim status line is already loaded

        return AgentResult(
            self.name, response, ticket_number=number, db_action="select",
            template_used=used,
            details={"outcome": "found", "status": status,
                     "category": ticket["category"],
                     "ticket_owner": ticket.get("customer_id")},
        )

    def _handle_general(self, message: str, name: str) -> AgentResult:
        """A question with no ticket behind it. Answer, but claim nothing."""
        response, used = GENERAL_TEMPLATE.format(customer_name=name), "template"
        if self.llm is not None:
            try:
                generated = message_text(self.llm.invoke(
                    GENERAL_QUERY_PROMPT.format_messages(message=message,
                                                         customer_name=name)
                ))
                if generated:
                    response, used = generated, "llm"
            except Exception:
                pass  # the safe template is already loaded
        return AgentResult(
            self.name, response, db_action="none", template_used=used,
            details={"outcome": "general_query"},
        )
