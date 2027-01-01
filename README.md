# AP Invoice Tracking Agent

An AI agent that reads supplier invoices from email, checks them against a purchasing system, **parks invoices for partly delivered orders**, and asks a human to approve them the moment receiving is complete.

Built in Python with LangGraph, Pydantic structured outputs, Postgres (Supabase + pgvector), AWS S3 and Streamlit.

> **All data in this repository is synthetic.** The purchasing system ("MockERP") is a mock modelled on the kind of procure-to-pay software used in industry. No real vendors, amounts or company code are included.

---

## The problem

In many purchasing systems an invoice **cannot be attached to a purchase order until every line on that PO has been received.**

When a vendor invoices on Nov 5 but two items arrive on Nov 16, the invoice sits in an accounts-payable inbox for eleven days. The clerk then has to find the old email, download it, and attach it by hand, while the payment-terms clock has been running since Nov 5. At around 2,000 invoices a month, with roughly 20% involving partial deliveries, that is hundreds of invoices a month tracked by memory and inbox search, with real risk of late payments and duplicates.

## What the agent does

| Day | Without the agent | With the agent |
| --- | --- | --- |
| Nov 5 | Invoice PDF arrives by email; the system blocks attachment | Agent reads the PDF, matches vendor and PO, sees 2 items missing, **parks** the invoice with its due date |
| Nov 5 to 16 | Invoice sits in an inbox; may be lost or re-sent | Invoice waits in durable state; a resend is recognised as a duplicate |
| Nov 16 | Clerk hunts for the old email | Agent detects the PO is fully received, runs anomaly checks, and puts it in the clerk's approval queue |

## How it works

```mermaid
flowchart LR
    A[Email inbox] --> B[1 Email watcher<br/>code: PDF to S3]
    B --> C[2 Invoice reader<br/>LLM: structured output]
    C --> D[3 MockERP validator<br/>SQL tools]
    D -->|exact duplicate| R[Rejected]
    D -->|unknown vendor / no PO / re-issue| E[Exception<br/>human review]
    D -->|PO partly received| P[Parked: WAITING<br/>durable checkpoint]
    D -->|PO fully received| F[4 Anomaly check<br/>rules + RAG + LLM explanation]
    P -.->|poller: PO fully received| F
    F --> H[Human approval<br/>approve / reject / hold]
    H -->|approved| T[Attached in MockERP<br/>pain.001 payment file]
```

1. **Email watcher** (plain code). Reads the inbox (Gmail over IMAP, or a folder of `.eml` files), keeps PDF attachments, stores them encrypted in S3 under their SHA-256 hash, and records every email so nothing is processed twice.
2. **Invoice reader** (LLM). Extracts vendor, invoice number, date, PO, line items and totals into a Pydantic model. Validators check the arithmetic; if the numbers do not add up, the error is sent back and the model corrects itself. Scanned PDFs fall back to vision. Dates are returned as printed and parsed in code, with ambiguous `03/11/2026`-style dates flagged.
3. **MockERP validator** (SQL tools, no LLM). Matches the vendor (exact, email domain, fuzzy), the PO (number, email-subject hint, or content scoring when no PO is printed), checks for duplicates and re-issues, and reads line-level receiving status.
4. **Anomaly check.** Rules flag price over tolerance, quantities billed above received, lines not on the PO, currency mismatches and future dates. A statistical check and a pgvector similarity search over the vendor's invoice history flag unusual amounts. The LLM only writes a short explanation of the evidence for the clerk. If that call fails, the flags stay and the invoice still goes to review, marked "AI explanation unavailable".

5. **Poller** (plain SQL, no LLM). Finds parked invoices whose PO has become fully received and resumes exactly those threads. It also raises near-due and early-payment-discount alerts, written to a notifications table (and Slack, if configured).
6. **Human approval.** The clerk approves, rejects or holds each invoice, or resolves an exception by picking a suggested vendor or PO. Blocking anomalies need a written override reason, enforced in the agent, not only the UI. Approved invoices are attached in MockERP and every decision lands in an audit log.
7. **Payment hand-off.** Approved invoices can be exported as an ISO 20022 `pain.001.001.03` file, validated against the official XSD. Building the file moves no money; a person uploads it to the bank.

Each invoice runs in its **own LangGraph thread** (`invoice-<sha256>`), checkpointed to Postgres after every step. A crash mid-run resumes from the last checkpoint without paying for extraction again.

![LangGraph agent graph](docs/graph.png)

## Design decisions

- **Workflow, not a free-roaming agent.** Accounts payable is a known process and auditors need predictable paths, so the steps run in a fixed order with conditional edges. The LLM is used only where judgement on unstructured input is needed: reading the PDF and explaining anomalies.
- **Rules decide, the LLM explains.** Matching, tolerances and outlier detection are deterministic and tested. Nothing about money is decided by a model.
- **Idempotency at every layer.** Email Message-ID, PDF content hash, extraction cache by hash, and unique constraints on `(vendor, invoice number)` in the database itself.
- **Intake decoupled from processing.** The watcher only queues work; a slow model call never blocks the inbox.
- **Human in the loop.** The agent pauses with `interrupt()` for parked, exception and ready invoices. No payment is ever initiated without a human decision.
- **Separate schemas.** `mockerp` holds the mock system of record, `agent` holds the agent's own state, and `langgraph` holds checkpoints. Nothing lives in `public`.
- **Privacy and residency.** Synthetic data only; S3 and the database in Canadian regions; embeddings run locally with fastembed, so invoice text is not sent anywhere for vector search.

## Tech stack

| Area | Tools |
| --- | --- |
| Language and tooling | Python 3.12, uv, ruff, pytest |
| LLM | OpenRouter (OpenAI-compatible API), `instructor`, Pydantic v2 |
| Agent orchestration | LangGraph with `PostgresSaver` checkpoints |
| Data | Supabase Postgres, pgvector (HNSW), fastembed (`bge-small-en-v1.5`) |
| Documents | pdfplumber, PyMuPDF, reportlab (synthetic invoices) |
| Cloud | AWS S3 (`ca-central-1`) |
| API and UI | FastAPI (`/api/v1`, API-key auth), Streamlit operator workbench |
| Payments | ISO 20022 `pain.001.001.03`, validated against the official XSD |
| Alerts | Notifications table, optional Slack webhook |
| Observability | Langfuse traces for every LLM call (optional) |
| AI-assisted development | Claude Code with a project `CLAUDE.md`, plan mode, and reviewed diffs |

## Synthetic dataset

`data_gen` builds a reproducible world from a fixed seed: 25 vendors, 80 purchase orders with line-level receiving, 12 months of vendor invoice history, and **60 invoice PDFs** in three layouts plus scanned copies, each sent as an email. `evals/ground_truth.json` holds the true field values and expected outcome for every invoice across ten scenarios:

clean match · partial delivery that completes later · partial delivery that never completes · exact duplicate · re-issued invoice number · price above PO · amount far above the vendor's normal range · unknown vendor · no PO number · scanned PDF

A receiving simulator (`data_gen.simulate --day`) moves the calendar forward to replay the Nov 5 to Nov 16 story.

## Evaluation

`evals/outcome_check.py` compares every invoice in the 50-invoice synthetic eval set with its ground-truth outcome as of a given demo date. It counts human decisions (approved, rejected) as correct outcomes, scores exact duplicates by the duplicate email itself, requires the correct PO for invoices matched without a printed PO number, scores anomaly scenarios on the expected flag code, and lists false-positive flags separately.

Results on the 50-invoice eval set (run on 29 December 2026, scored as of 18 November in the demo calendar):

| Metric | Result |
| --- | --- |
| Invoices in the correct final state | 50 of 50 |
| Exact duplicates caught | 4 of 4 |
| Price and amount anomalies flagged | 6 of 6 |
| False amount alarms on normal invoices | 10 of 21 checked |

All data is synthetic. Nine invoices had stopped in the anomaly check and had to be resumed from their checkpoints before this score. The false alarms come mostly from generated vendor history that is smaller than the generated orders. Field-level extraction accuracy is not measured yet; it is on the roadmap.

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/), a Supabase (or any Postgres with pgvector) database, an S3 bucket, and an OpenRouter API key.

```bash
git clone https://github.com/simer169/ap-invoice-agent.git
cd ap-invoice-agent
uv sync
cp .env.example .env          # fill in your own keys; never commit .env
uv run python scripts/check_setup.py
uv run python scripts/migrate.py
uv run python scripts/make_login.py yourname   # prints a DASHBOARD_USERS line for .env
```

Run the pipeline end to end:

```bash
uv run python -m data_gen.build --seed 42                                    # fake MockERP data, PDFs, emails
uv run python -m ap_agent.embeddings --backfill                              # embed vendor history (local model)
uv run python -m ap_agent.mail.watch --source local --path sample_inbox/eml  # intake to S3
uv run python -m ap_agent.extract --pending                                  # LLM extraction (cached)
uv run python -m ap_agent.graph.run --pending                                # validate, park, flag
uv run uvicorn ap_agent.api.main:app --reload                               # API (set API_KEY in .env)
uv run streamlit run dashboard/app.py                                        # operator workbench (calls the API)
```

The dashboard opens with a login screen. Logins are `name:hash` entries in `DASHBOARD_USERS` (salted scrypt, never the password); five wrong tries lock a name for a minute, and with no login set up nobody gets in. Every decision is recorded under the signed-in name. Reloading the page signs you out.

The API's docs are at `http://127.0.0.1:8000/docs`; every `/api/v1` route needs the `X-API-Key` header. Approved invoices can be exported as a schema-valid ISO 20022 `pain.001.001.03` file (fake bank details) from the dashboard's Payments page or with:

```bash
uv run python -m ap_agent.eft.build_pain001 --out payments.xml
```

Replay the partial-delivery story and inspect a thread:

```bash
uv run python -m data_gen.simulate --day 2026-11-16                          # deliveries arrive
uv run python -m ap_agent.poller --once                                      # wake parked invoices
uv run python -m ap_agent.graph.run --thread invoice-<sha256>
uv run python -m ap_agent.graph.run --resume invoice-<sha256>
```

Check outcomes against the answer key:

```bash
uv run python -m evals.outcome_check --split eval --as-of 2026-11-16
```

## Demo

Five invoices tell the whole story:

| Story | Invoice | Where it is |
| --- | --- | --- |
| Clean invoice | Wolfe Precision Bearings INV-36086 | Ready for approval |
| Parked, then resumed | Wolfe Precision Bearings INV-36115 | Ready for approval |
| Price above the PO | Robinson Bearing Co 10114 | Ready for approval |
| Re-issued invoice | Henderson Valve Works HE-26-0286 | Exceptions |
| Unknown vendor | Fischer Coupling Industries INV-12787 | Exceptions |

Check that they are ready and print a link to each one:

```bash
uv run python scripts/prepare_demo.py            # check only, changes nothing
uv run python scripts/prepare_demo.py --apply    # lists what it would reset, asks, then reprocesses
```

`--apply` works only on the invoices that are not ready. It reuses the saved AI results with the OpenRouter key switched off, so it costs nothing. An invoice that a person has approved, rejected or held is never reset, so make live decisions on other invoices. With `DEMO_MODE=true` in `.env`, the approval queue has a **Demo invoices** switch that shows only these five.

[![Agent activity page of INV-36115: the path through the graph and the first steps](docs/agent-activity-top.png)](docs/agent-activity.png)

*INV-36115 was parked, then resumed when the last goods arrived. Click the picture to see all 13 steps.*

### Two-minute script

Start the API and the dashboard, sign in, switch on **Demo invoices**, and open each invoice with its **Agent activity** button.

| Time | Show | Say |
| --- | --- | --- |
| 0:00 | Approval queue | "Suppliers email PDF invoices. This agent reads them, checks them against purchasing, and a person decides. All data here is fake." |
| 0:15 | INV-36086, press **Replay** | "A clean invoice. AI reads the PDF. After that, plain SQL and code find the vendor, the order and the goods received." |
| 0:40 | INV-36115 | "The goods had not all arrived, so the invoice parked itself. When the last delivery came in, it woke up and carried on from where it stopped." |
| 1:05 | 10114 | "One line costs 4.94% more than the order. A fixed rule raised the flag. AI only wrote the explanation." |
| 1:25 | HE-26-0286 | "The same invoice number arrived again as a different PDF. It is stopped before it can be paid twice." |
| 1:40 | INV-12787 | "This vendor is not in the system. The agent does not guess. It asks a person." |
| 1:50 | Back to the queue, point at **Approve** | "Nothing is paid without a person, and every step is recorded." |

## LLM tracing (optional)

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` to trace extraction and anomaly-explanation calls to Langfuse: prompt, output, tokens, cost, latency, failures and retries. The session is the LangGraph thread id (`invoice-<sha256>`), with tags for node, model and eval split. Traces include the invoice text and scanned page images (synthetic data here). With blank keys nothing is sent.

## Tests

```bash
uv run pytest                    # unit tests (fast, no network)
uv run pytest -m integration     # database tests (needs TEST_DATABASE_URL, never the dev DB)
uv run pytest -m llm             # live LLM tests (small OpenRouter cost)
uv run ruff check .
```

## Project layout

```text
src/ap_agent/
  mail/        email sources (IMAP, local), S3 storage, watcher
  extract/     PDF reader, normalisation, extraction cache
  tools/       vendor, PO, duplicate, receipt, pricing, terms, anomaly tools
  graph/       LangGraph state, nodes, routing, checkpointer, runner
  api/         FastAPI app: queue reads, decisions (Command(resume=...)), pain.001 export
  eft/         ISO 20022 pain.001.001.03 builder, validated against the official XSD
  poller.py    resumes parked invoices, near-due and discount alerts
  notify.py    notifications table and optional Slack
  decisions.py the only path for human decisions (resumes threads)
  embeddings.py, llm.py, models.py, config.py, ui_queries.py
dashboard/     Streamlit workbench (queue and decisions via the API, browse pages via ui_queries.py)
data_gen/      synthetic data, invoice PDFs, emails, receiving simulator
db/migrations/ numbered SQL migrations (mockerp, agent, langgraph schemas)
evals/         ground truth and outcome checks
tests/         unit and integration tests
```

## Roadmap

- [x] Mock purchasing database with line-level receiving
- [x] Reproducible synthetic dataset with ground truth
- [x] Email watcher with S3 storage and idempotency
- [x] LLM extraction with structured outputs, self-correction and vision fallback
- [x] LangGraph agent with Postgres checkpoints, parking, exceptions and crash recovery
- [x] Rule-based anomaly detection with pgvector similarity and LLM explanations
- [x] Poller that resumes parked invoices when POs are fully received, with near-due alerts
- [x] Approval queue in the UI (approve, reject, hold, resolve exceptions)
- [x] FastAPI layer and ISO 20022 (pain.001) payment-file hand-off
- [ ] Full eval report: extraction accuracy, outcome accuracy, cost, model comparison
- [ ] Deployment on AWS ECS Fargate with Terraform and GitHub Actions (OIDC)

## About

Built by Simer Singh, a backend developer with eight years of PHP, MySQL and AWS experience in procurement and payment systems, as a portfolio project for AI integration work. The problem comes from first-hand experience with procure-to-pay workflows; the data and system here are entirely synthetic.
