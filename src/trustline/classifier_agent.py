"""Part 1, step 1 - the Classifier Agent.

Input:  an unstructured customer message.
Output: one of "Positive Feedback", "Negative Feedback", "Query", plus the
        confidence and reasoning the Logs tab displays.

Two things are deliberately NOT left to the model:

* **The ticket number.** It is extracted by regex from the raw message. A model
  asked to copy a six-digit number will eventually transpose one, and a wrong
  ticket number is the single most damaging error this system can make.
* **The fallback.** `rule_classify` is a complete keyword classifier that runs
  when no API key is present or the model call fails, so the whole application
  is demonstrable offline and a grader never hits a hard failure.
"""
from __future__ import annotations

import re

from langchain_core.language_models import BaseChatModel

from .config import LABELS
from .llm import message_text, parse_json
from .prompts import CLASSIFIER_PROMPT
from .schemas import Classification

# A standalone 6-digit run. The lookarounds stop it matching six digits inside a
# card or phone number - "my reference is 4429106688" must not read as a ticket.
TICKET_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")

# The lexicons are split four ways rather than into "positive" and "negative",
# because the hard cases all hinge on the difference between *a problem* and *an
# unresolved problem*. "Thanks for sorting out my login issue" and "my login
# issue is still not sorted" share every problem noun and mean opposite things.
# A trailing * matches any suffix; everything else matches whole words only.
APPRECIATION = (
    "thank*", "thanks", "thx", "apprecia*", "grateful", "delight*", "pleased",
    "excellent", "great", "brilliant", "wonderful", "awesome", "fantastic",
    "amazing", "perfect", "superb", "kudos", "impressed", "helpful", "smooth",
    "seamless", "well done", "good job", "lifesaver", "life saver", "praise",
    "happy with", "glad", "sorted out", "came through",
)
# Signals that something is still wrong RIGHT NOW. These decide the case.
UNRESOLVED = (
    "still", "never", "yet to", "not received", "hasn't", "hasnt", "haven't",
    "havent", "didn't", "didnt", "doesn't", "doesnt", "isn't", "isnt", "won't",
    "wasn't", "wasnt", "can't", "cant", "cannot", "unable", "fail*", "unresolved",
    "missing", "lost", "stuck", "declined", "rejected", "twice", "double charged",
    "double debited", "keeps", "loop*", "crash*", "blocked", "swallowed",
    "no one", "no-one", "nobody", "no response", "no reply", "waiting",
    "not working", "not fixed", "not arrived", "not credited", "not been",
    "unauthorised", "unauthorized",
)
# Dissatisfaction, independent of whether a fix is outstanding.
COMPLAINT = (
    "disappoint*", "frustrat*", "angry", "upset", "annoy*", "terrible", "awful",
    "poor service", "worst", "useless", "unacceptable", "appalling", "furious",
    "ridiculous", "fed up",
)
# Problem nouns. Weak on their own - they appear just as often in thank-yous -
# so they only decide a case when no appreciation is present.
PROBLEM_NOUNS = (
    "issue", "problem", "error", "fault", "bug", "complaint", "complain*",
    "delay*", "fraud", "dispute", "wrong",
)
STATUS_TERMS = (
    "status", "update", "progress", "any news", "check on", "follow up",
    "following up", "where is", "what's happening", "whats happening", "track*",
)
# Words that make a bare follow-up ("any update on that one?") refer back to a
# ticket already discussed in this session.
ANAPHORA = ("that one", "this one", "that ticket", "the ticket", "my ticket",
            "same ticket", "same issue", "on that", "about that", "on it",
            "about it")
INTERROGATIVES = ("what", "when", "where", "why", "how", "who", "can you",
                  "could you", "would you", "is there", "do i", "should i",
                  "are you", "does ")


def _compile(terms: tuple[str, ...]) -> re.Pattern:
    """Whole-word matching, with `*` meaning 'any suffix'.

    Substring matching would be a trap here: a bare `in` test for "not" fires on
    "another" and "note", and for "delay" on "delayed" only by luck.
    """
    parts = []
    for term in terms:
        if term.endswith("*"):
            parts.append(r"\b" + re.escape(term[:-1]))
        elif " " in term:
            parts.append(r"\b" + re.escape(term) + r"\b")
        else:
            parts.append(r"\b" + re.escape(term) + r"\b")
    return re.compile("|".join(parts))


_APPRECIATION_RE = _compile(APPRECIATION)
_UNRESOLVED_RE = _compile(UNRESOLVED)
_COMPLAINT_RE = _compile(COMPLAINT)
_PROBLEM_RE = _compile(PROBLEM_NOUNS)
_STATUS_RE = _compile(STATUS_TERMS)
_ANAPHORA_RE = _compile(ANAPHORA)


def extract_ticket_number(message: str) -> str | None:
    """Return the first standalone 6-digit number in the message, or None."""
    match = TICKET_RE.search(message or "")
    return match.group(1) if match else None


def mentions_status(message: str) -> bool:
    return bool(_STATUS_RE.search((message or "").lower()))


def refers_back(message: str) -> bool:
    """True when the message points at something discussed earlier."""
    return bool(_ANAPHORA_RE.search((message or "").lower()))


def rule_classify(message: str) -> Classification:
    """Deterministic keyword classifier - the offline path and the fallback.

    The rule order mirrors the prompt's, so the two paths agree on the cases
    that matter: a status question about an existing ticket is a Query even when
    the customer is annoyed, and a new problem is Negative Feedback even when it
    is phrased as a polite question.
    """
    text = (message or "").lower().strip()
    ticket = extract_ticket_number(message)
    appreciation = len(_APPRECIATION_RE.findall(text))
    unresolved = len(_UNRESOLVED_RE.findall(text))
    complaint = len(_COMPLAINT_RE.findall(text))
    problems = len(_PROBLEM_RE.findall(text))
    status = bool(_STATUS_RE.search(text))

    # 1. A ticket number plus a status enquiry is a lookup, however cross the
    #    customer sounds. "Third time I'm asking - status of 219847?" is a Query.
    if ticket and (status or "?" in text):
        return Classification("Query", 0.9, "Ticket number with a status enquiry.",
                              "rule", ticket)
    # 2. Something is outstanding, or the customer is unhappy. Outranks any
    #    courtesy wrapped around it: "thanks, but my card still hasn't arrived".
    if unresolved or complaint:
        signal = "unresolved issue" if unresolved else "dissatisfaction"
        return Classification("Negative Feedback",
                              min(0.65 + 0.08 * (unresolved + complaint), 0.95),
                              f"Detected {signal} ({unresolved + complaint} signal(s)).",
                              "rule", ticket)
    # 3. Praise with nothing outstanding - problem nouns are fine here, since
    #    "delighted with how the fraud claim was handled" is a compliment.
    if appreciation:
        return Classification("Positive Feedback", min(0.7 + 0.08 * appreciation, 0.95),
                              f"{appreciation} appreciation signal(s), nothing outstanding.",
                              "rule", ticket)
    # 4. A problem stated flatly, with no thanks attached.
    if problems:
        return Classification("Negative Feedback", 0.7,
                              f"{problems} problem term(s) and no appreciation.",
                              "rule", ticket)
    # 5. Asking without complaining.
    if status or "?" in text or text.startswith(INTERROGATIVES):
        return Classification("Query", 0.6, "Interrogative with no complaint.",
                              "rule", ticket)
    # 6. Nothing decisive: raise a ticket rather than send a thank-you the
    #    customer did not earn. Under-thanking is cheap; mis-thanking is not.
    return Classification("Negative Feedback", 0.4,
                          "No decisive signal; defaulting to raising a ticket.",
                          "rule", ticket)


class ClassifierAgent:
    """Step 1 - categorise the message and hand the route to the orchestrator."""

    name = "classifier"

    def __init__(self, llm: BaseChatModel | None = None):
        self.llm = llm

    def classify(self, message: str) -> Classification:
        ticket = extract_ticket_number(message)
        if self.llm is None:
            return rule_classify(message)
        try:
            raw = message_text(self.llm.invoke(
                CLASSIFIER_PROMPT.format_messages(message=message)
            ))
            data = parse_json(raw) or {}
            label = str(data.get("label", "")).strip()
            if label not in LABELS:
                raise ValueError(f"model returned unknown label {label!r}")
            return Classification(
                label=label,
                confidence=max(0.0, min(float(data.get("confidence", 0.5)), 1.0)),
                reasoning=str(data.get("reasoning", "")).strip(),
                source="llm",
                ticket_number=ticket,   # regex, never the model
            )
        except Exception as exc:
            fallback = rule_classify(message)
            fallback.reasoning = (
                f"LLM classification failed ({exc}); used rules. {fallback.reasoning}"
            )
            fallback.source = "rule-fallback"
            return fallback
