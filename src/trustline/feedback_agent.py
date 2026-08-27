"""Part 1, step 2 - the Feedback Handler Agent.

Triggered when the classifier returns feedback. Two branches:

* **Positive** - a warm, personalised thank-you. Nothing is written to the
  database; there is nothing to fix.
* **Negative** - allocate a new unique 6-digit ticket number, INSERT an
  unresolved ticket into `support_tickets`, then reply empathetically quoting
  that number.

The order matters. The ticket is written first and the number is read back from
the stored row, so the number in the reply is the number in the database by
construction. A reply that quoted a number the INSERT had rejected would be
worse than no reply at all.
"""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from . import database as db
from .llm import message_text
from .prompts import NEGATIVE_PROMPT, POSITIVE_PROMPT
from .schemas import AgentResult

# The exact formats the brief specifies. They are the offline output and the
# guardrail fallback, so the required wording is always reachable.
POSITIVE_TEMPLATE = (
    "Thank you for your kind words, {customer_name}! We're delighted to assist you."
)
NEGATIVE_TEMPLATE = (
    "We apologize for the inconvenience. A new ticket #{ticket_number} has been "
    "generated, and our team will follow up shortly."
)

CATEGORY_HINTS = {
    "Cards": ("card", "debit card", "credit card", "atm", "pin", "cvv"),
    "Net Banking": ("net banking", "netbanking", "internet banking", "login",
                    "log in", "password", "beneficiary", "otp"),
    "Loans": ("loan", "emi", "mortgage", "interest rate", "foreclosure"),
    "Accounts": ("account", "statement", "balance", "kyc", "passbook", "cheque"),
    "Payments": ("payment", "upi", "transfer", "neft", "imps", "transaction",
                 "standing instruction", "direct debit", "refund"),
    "Mobile App": ("app", "mobile app", "application crash", "biometric", "face id"),
}


def infer_category(message: str) -> str:
    """Pick the ticket category by keyword weight; 'Other' when nothing matches.

    Category is a routing convenience for the support team, not something the
    customer sees, so a cheap deterministic guess beats a second model call.
    """
    text = (message or "").lower()
    scores = {
        category: sum(1 for hint in hints if hint in text)
        for category, hints in CATEGORY_HINTS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] else "Other"


class FeedbackHandlerAgent:
    """Step 2 - thank the happy, ticket the unhappy."""

    name = "feedback_handler"

    def __init__(self, llm: BaseChatModel | None = None, *, db_path=None):
        self.llm = llm
        self.db_path = db_path

    # ------------------------------------------------------------- positive
    def handle_positive(self, message: str, customer: dict) -> AgentResult:
        name = customer.get("name", "there")
        response, used = POSITIVE_TEMPLATE.format(customer_name=name), "template"
        if self.llm is not None:
            try:
                generated = message_text(self.llm.invoke(
                    POSITIVE_PROMPT.format_messages(message=message, customer_name=name)
                ))
                if generated:
                    response, used = generated, "llm"
            except Exception as exc:
                return AgentResult(
                    self.name, response, db_action="none", success=True,
                    error=f"LLM unavailable, sent template: {exc}",
                    template_used="template",
                    details={"branch": "positive", "customer_id": customer.get("customer_id")},
                )
        return AgentResult(
            self.name, response, db_action="none", template_used=used,
            details={"branch": "positive", "customer_id": customer.get("customer_id")},
        )

    # ------------------------------------------------------------- negative
    def handle_negative(self, message: str, customer: dict) -> AgentResult:
        category = infer_category(message)
        try:
            ticket = db.create_ticket(
                customer_id=customer["customer_id"],
                description=message.strip(),
                category=category,
                status="Open",          # the brief's "unresolved" state
                db_path=self.db_path,
            )
        except Exception as exc:
            return AgentResult(
                self.name,
                "We're sorry - we could not raise a ticket just now. Please try again "
                "shortly or call us on the number on the back of your card.",
                db_action="none", success=False, error=str(exc),
                template_used="template", details={"branch": "negative"},
            )

        number = ticket["ticket_number"]
        response = NEGATIVE_TEMPLATE.format(ticket_number=number)
        used = "template"
        if self.llm is not None:
            try:
                generated = message_text(self.llm.invoke(NEGATIVE_PROMPT.format_messages(
                    message=message, customer_name=customer.get("name", "there"),
                    ticket_number=number, category=category, status=ticket["status"],
                )))
                # Guardrail: the reply is only usable if it quotes the number that
                # was actually stored. Anything else falls back to the template.
                if generated and f"#{number}" in generated:
                    response, used = generated, "llm"
                elif generated:
                    used = "template"
            except Exception:
                pass  # the template is already loaded, and the ticket exists
        return AgentResult(
            self.name, response, ticket_number=number, db_action="insert",
            template_used=used,
            details={"branch": "negative", "category": category,
                     "status": ticket["status"],
                     "customer_id": customer.get("customer_id")},
        )

    def handle(self, message: str, customer: dict, *, label: str) -> AgentResult:
        if label == "Positive Feedback":
            return self.handle_positive(message, customer)
        return self.handle_negative(message, customer)

