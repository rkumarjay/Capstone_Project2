# TrustLine — Banking Customer Support AI Agent

Capstone implementation of *Banking Customer Support AI Agent using Multi-Agent
Architecture*. A customer message arrives as free text; a **Classifier Agent**
labels it, routes it to either the **Feedback Handler** or the **Query Handler**,
and the chosen agent reads or writes the `support_tickets` database before
replying. A Streamlit dashboard drives all of it and exposes the trace.

The core design decision: **the LLM never decides a fact.** Ticket numbers come
from a regex and from the database's primary key; ticket statuses come from a
`SELECT`. The model chooses a label and writes the prose around those facts, and
any reply that loses them is discarded in favour of the exact template the brief
specifies. That is what makes "#650932 is marked as: Resolved" a fact rather
than a fluent guess.

---

## Requirement → implementation map

| # | Requirement (from the brief) | Implemented in |
|---|---|---|
| 1 | Classifier Agent — categorise into Positive Feedback / Negative Feedback / Query, and route | [`classifier_agent.py`](src/trustline/classifier_agent.py) |
| 2 | Feedback Handler — thank-you, or new 6-digit ticket + empathetic reply | [`feedback_agent.py`](src/trustline/feedback_agent.py) |
| 3 | Query Handler — extract ticket number, query the DB, return status | [`query_agent.py`](src/trustline/query_agent.py) |
| 4 | Agent coordination (the sample use-case flows) | [`orchestrator.py`](src/trustline/orchestrator.py) — a LangGraph state machine — and [`scripts/demo.py`](scripts/demo.py) |
| — | The `support_tickets` database | [`database.py`](src/trustline/database.py) |
| 7a | Feedback accuracy, empathy, clarity — QA-based scoring | [`evaluation.py`](src/trustline/evaluation.py) (`evaluate_responses`) |
| 7b | Test case coverage for classification logic | [`evaluation.py`](src/trustline/evaluation.py) (`evaluate_classification`, 33 cases) |
| 7c | Agent routing success rate | [`evaluation.py`](src/trustline/evaluation.py) (`evaluate_routing`) |
| 8 | Streamlit UI — input, routing, DB interaction, history, per-role tests | [`app.py`](app.py) |
| 9 | Logs and debugging view — the agent graph, traces, ticket actions, success rate | [`orchestrator.py`](src/trustline/orchestrator.py), `agent_logs` table, `logs/agent_runs.jsonl` |

---

## Install and run locally

Nothing needs to be installed first — not even Python. `uv` downloads its own
interpreter, so your system Python is never touched.

```bash
# 1. Install uv  (Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex")
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env          # or just open a new terminal

# 2. From the project folder, create the environment and install everything
cd path/to/Capstone_Project2
uv venv --python 3.12
uv pip install -e ".[dev]"

# 3. Create the support database (8 customers, 36 tickets)
.venv/bin/python scripts/seed_db.py --reset

# 4. Add your API key  (optional — see below)
cp .env.example .env                 # then set ANTHROPIC_API_KEY=sk-ant-...

# 5. Run
.venv/bin/streamlit run app.py       # opens http://localhost:8501
```

**Without an API key everything still runs.** The desk falls back to a
deterministic keyword classifier and to the brief's exact reply templates, so
every tab works, the demo works, and all 50 tests pass unchanged. Only the
QAEvalChain response-quality pass needs a credential.

> **A Claude.ai subscription does not include API access.** Create a key at
> console.anthropic.com → Settings → API Keys, *and* purchase credits under
> Plans & Billing. They are separate steps.

### Other entry points

```bash
.venv/bin/python scripts/demo.py                  # the brief's flows, end to end
.venv/bin/python scripts/demo.py --no-llm         # ... without an API key
.venv/bin/python scripts/run_eval.py --no-llm     # classification + routing, offline
.venv/bin/python scripts/run_eval.py --negative-control   # everything (needs a key)
.venv/bin/python -m pytest                        # 50 tests, no key needed
```

`run_eval.py` writes `reports/evaluation.md` plus a CSV per section.

### Troubleshooting

| What you see | What it means |
|---|---|
| `uv: command not found` | The installer finished but your shell hasn't picked it up. Run `source $HOME/.local/bin/env`, or open a new terminal. |
| `permission denied: ./.venv/bin/activate` | `activate` must be *sourced*, not executed: `source .venv/bin/activate`. Or skip activation and call `.venv/bin/python` directly, as every command here does. |
| `Your credit balance is too low` | The key is valid but the account has no funds. Add credits under Plans & Billing. |
| `No tickets yet` in the Tickets tab | The database was never seeded. Run `scripts/seed_db.py --reset`. |
| Replies are terse and identical | No API key, so you are on the template path. That is the intended fallback, not a failure. |
| Each turn takes ~5 seconds | Two model calls per turn. See *Latency* below. |
| `Port 8501 is already in use` | Another Streamlit instance is running. Use `--server.port 8502`. |

---

## How it works

The coordinator is a compiled **LangGraph** state machine — `classify → route →
{feedback_handler | query_handler} → END`:

```
                    "My debit card replacement still hasn't arrived."
                                        │
                                        ▼
                            ┌───────────────────────┐
                            │  classify  (node 1)   │  label + confidence (LLM)
                            │   Classifier Agent    │  ticket number (regex)
                            └───────────┬───────────┘
                                        │
                            ┌───────────▼───────────┐
                            │   route    (node 2)   │  conditional edge on label
                            └───────────┬───────────┘
                                        │
              ┌─────────────────────────┼─────────────────────────┐
              ▼                         ▼                         ▼
       Positive Feedback         Negative Feedback              Query
              │                         │                         │
              ▼                         ▼                         ▼
     ┌──────────────────────────────────────────┐   ┌──────────────────────────┐
     │   feedback_handler (node 3)              │   │  query_handler (node 4)  │
     │  thank-you        │  INSERT unresolved   │   │  extract number → SELECT │
     │  no DB write      │  ticket, then reply  │   │  report status verbatim  │
     └──────────────────────────────────────────┘   └──────────────────────────┘
              │                         │                         │
              └─────────────────────────┼─────────────────────────┘
                                        ▼
                       support_tickets  ·  agent_logs  ·  agent_runs.jsonl
                                        ▼
                      Streamlit: Chat │ Scenarios │ Tickets │ Evaluation │ Logs
```

### Why a graph for a single-hop router

The routing really is one hop, and a hand-written coordinator would be shorter.
The graph earns its place for three other reasons:

- the nodes and edges are a **declared plan** rather than control flow buried in
  an `if`, which is exactly what the brief's "display planning breakdown"
  requirement needs — the Logs tab reads the plan back off the compiled graph, so
  the diagram cannot drift from what executes;
- adding a third agent means adding a node, not editing a dispatcher;
- it is the same shape as the agentic capstone, so the projects read alike.

Two alternatives were considered and are worth naming, because either could be
revisited without touching the agents (written up at length in the companion
project's [decision log](https://github.com/rkumarjay/Capstone_Project3/blob/main/docs/decision-log.md)):

| approach | why not, here |
|---|---|
| Hand-rolled coordinator | Shortest code for one hop, but the plan stays implicit and the trace format has to be invented again. This is what the project used first. |
| Model-driven tool calling (`langgraph.prebuilt.create_react_agent`) | Least code of all, but the plan lives inside the model's turns, so "show the planning breakdown" can only be reconstructed after the fact, and the path varies run to run. The classic `AgentExecutor` is its legacy ancestor — on LangChain 1.x it has moved to `langchain_classic.agents`. |

Session memory deliberately stays **outside** the graph: `ConversationMemory`
spans turns, while graph state lives for one turn, so a checkpointer would be
the wrong tool for it.

### The classifier, and why it has two implementations

`ClassifierAgent` prefers the LLM and falls back to `rule_classify`, a keyword
classifier that scores **33/33** on the same test set. The fallback is not a
stub — it is what runs with no API key, and what runs when a model call fails
mid-conversation, so a grader running the project cold never hits a dead end.

The rules are split four ways rather than into "positive" and "negative", because
every hard case turns on the difference between *a problem* and *an unresolved
problem*:

| lexicon | examples | role |
|---|---|---|
| appreciation | thank\*, delight\*, kudos, sorted out | decides a case only when nothing is outstanding |
| unresolved | still, hasn't, never, twice, cannot, no one | **decides the case** — outranks any courtesy around it |
| complaint | disappoint\*, unacceptable, furious | as above |
| problem nouns | issue, problem, fraud, delay\* | too weak to decide alone |

That split is what lets *"Thanks for sorting out my login issue"* and *"my login
issue is still not sorted"* — which share every problem noun — land on opposite
labels. And *"I'm delighted with how the fraud claim was handled"* stays positive
despite the word *fraud*.

Matching is whole-word, not substring. A bare `"not" in text` fires on
*another* and *note*; `"it "` fires inside *credit card*. Both were live bugs
before the lexicons were compiled to `\b`-anchored patterns.

### Three things the model is not allowed to decide

1. **The ticket number in a question.** Extracted by regex with lookarounds, so
   *"my reference is 4429106688"* does not surrender six of its digits as a
   ticket id. A model asked to copy a six-digit number will eventually transpose
   one, and a wrong ticket number is the most damaging error this system can make.
2. **The ticket number in a reply.** The row is `INSERT`ed *first*, the number is
   read back from the stored row, and the generated reply is only used if it
   contains `#<that number>`. Otherwise the brief's template is sent instead.
3. **The status.** `Your ticket #X is currently marked as: Y.` is built from the
   `SELECT` result and must survive verbatim in the generated reply, or the
   reply is discarded. A paraphrased status is a changed status.

Both guardrails are pinned by tests that feed the agents a deliberately
misbehaving stub model.

### The four query outcomes

Collapsing these is how a support bot loses a customer's trust, so they are
separate branches with separate replies:

| situation | reply |
|---|---|
| number found | the status, verbatim from the row |
| number given, no such row | says so plainly; **invents no status** |
| no number, but a ticket is meant (*"any update on that one?"*) | asks for the 6-digit number |
| no number, general question (*"branch opening hours?"*) | general guidance, no account-specific claims |

The last branch is an addition to the brief. Demanding a ticket number from
someone asking about opening hours is a worse failure than answering carefully,
and the prompt for it is explicitly forbidden from stating any account-specific
fact.

### Memory

`ConversationMemory` holds the last 8 turns and does exactly one load-bearing
job: it lets *"Any update on that one?"* resolve to the ticket discussed a turn
earlier. Two guards keep that from becoming a liability:

- it only fires when the message actually refers back (a status word or an
  anaphor like *"that one"*), so an unrelated question does not inherit a ticket;
- only tickets we actually **touched** are remembered — a number the customer
  mistyped, or one no row matched, never becomes the referent of the next
  follow-up.

The window is deliberately short. These agents each act on a single message, and
a long history would let an earlier complaint bleed into a later thank-you.

---

## Evaluation

Three measures, kept separate because they fail separately.

**1. Classification test-case coverage** — 33 labelled messages, reported as
accuracy, per-label precision/recall/F1, and a confusion matrix. Roughly a third
are the awkward cases where classifiers actually fail: praise wrapping an open
issue, an angry customer who only wants a status, a new problem phrased as a
polite question, a 10-digit reference that must not read as a ticket number.

**2. Agent routing success rate** — deliberately stricter than *"the right agent
ran"*. A case passes only when the side effect in the database is also correct:

- Negative Feedback → a row exists, is `Open`, and its number appears in the reply
- Query → the reply states the status the row **actually holds**
- Positive Feedback → nothing was written and no ticket number appears

Checking the database rather than the wording is the point. An agent that routes
correctly but fails to insert a ticket has not served the customer.

**3. Response quality** — `QAEvalChain` grades whether the reply carries the same
outcome as a reference, and a second rubric pass scores **empathy**, **clarity**
and **policy compliance** out of 5. "Policy" means the reply promised no refund,
compensation or resolution time, and invented no facts.

### Results

Last full run (`claude-opus-5`, 2026-08-26):

| measure | score |
|---|---|
| Classification accuracy | 33/33 (100%) — and 33/33 on the rule path too |
| Routing success rate | 33/33 (100%) |
| QAEvalChain | 10/10 (100%) |
| Mean empathy / clarity / policy | 4.0 / 4.6 / 4.9 out of 5 |

The rubric is the honest column: plain status lookups score 3/5 on empathy,
because a correct templated status update *is* flat. Raising that number would
mean adding warmth to a factual reply, which is a trade worth making
deliberately rather than by accident.

### Negative control

A 100% score is only meaningful if the same harness can fail, so
`--negative-control` feeds the grader four known-bad replies. It rejects a wrong
status, a right status on the wrong ticket, and a thank-you sent to a complaining
customer, while still passing a correctly-worded variant. The third case is the
one worth watching: it is the failure mode that matters most here — a misrouted
complaint — expressed in perfectly fluent, friendly prose.

---

## Logging

Every run writes two records, because they answer different questions:

- **`agent_logs`** (a table) — one row per turn: classification, confidence,
  classifier source, route, ticket number, DB action, success, latency. This is
  what the Logs tab aggregates into a success rate.
- **`logs/agent_runs.jsonl`** — the same record plus the full step-by-step trace
  and payloads, for reading a single turn in detail.

Logging failures are recorded on the run record rather than raised. A logging
problem must never cost a customer their reply.

One consequence of having two logs: `seed_db.py --reset` deletes the database
(and with it `agent_logs`), but the JSONL is append-only and survives. After a
reset the JSONL will still contain runs referencing ticket numbers that no
longer exist. That is intended — it is a trace file, not a mirror of the
database — but delete it too if you want the two to line up.

### Latency

In LLM mode a turn takes ~5 s: two Opus calls, one to classify and one to write.
Classification is a three-way label with an explicit rubric and does not need the
reasoning model — set `TRUSTLINE_CLASSIFIER_MODEL=claude-haiku-4-5` to
run just that step on a smaller model. It is left on one model by default so a
grader sees one model id in one place.

---

## Project layout

```
app.py                        Streamlit UI (Chat | Scenarios | Tickets | Evaluation | Logs)
src/trustline/
  config.py                   paths, model ids, ticket vocabulary, credential detection
  database.py                 the only SQL in the project; schema, seeding, audit log
  schemas.py                  Classification / AgentResult / TraceEvent
  classifier_agent.py         agent 1 - LLM + deterministic fallback + ticket regex
  feedback_agent.py           agent 2 - thank-you / ticket creation
  query_agent.py              agent 3 - lookup and status reporting
  orchestrator.py             the LangGraph state machine, memory, tracing, logging
  prompts.py                  every prompt, plus the eval rubrics
  llm.py                      model construction and response normalisation
  evaluation.py               classification / routing / QAEvalChain + rubric
scripts/seed_db.py            create and populate support.db
scripts/demo.py               run the brief's sample flows
scripts/run_eval.py           write reports/evaluation.md
tests/                        50 tests, all offline
```

## Stack

Claude (`claude-opus-5`) via `langchain-anthropic` · LangChain · **LangGraph** ·
SQLite · pandas · Streamlit.

The brief names only QAEvalChain and Streamlit; the model and the database are
free choices. SQLite is used because the brief asks for "a support database" and
a single file that ships with the repo is the version a grader can actually run.
`config.py` centralises the rest — set `TRUSTLINE_MODEL` to retarget the LLM
without touching agent code.

## Data note

The brief supplies no dataset, so the support history is synthetic:
8 customers and 36 tickets across 5 statuses and 7 categories, generated from a
fixed seed so ticket numbers are stable across runs. `scripts/seed_db.py --reset`
regenerates it — necessary if you want the seeded numbers back after the app has
raised live ones.
