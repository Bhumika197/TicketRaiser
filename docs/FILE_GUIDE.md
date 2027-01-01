# TicketRaiser — 5-Line File Guide

Every file in this repository explained in **exactly 5 lines**: **Why**, **What**, **Use**, **Test**, and **Standout**.

---

## `.env.example`
- **Why:** Documents required environment variables safely without exposing real secrets.
- **What:** Empty/placeholder keys for Neon DB, Gemini, Groq, FastEmbed, RAG, and Radar defaults.
- **Use:** Copy to `.env` or `.env.local` and fill in your own free-tier keys.
- **Test:** Verified no real credentials match patterns in `git grep` secret scan.
- **Standout:** Keeps provider/model names configurable so swapping LLMs needs zero code edits.

## `.gitignore`
- **Why:** Prevents secrets, caches, virtualenvs, and Node leftovers from polluting GitHub.
- **What:** Ignore rules for `.env*`, `.neon`, `.venv/`, `node_modules/`, CSVs, and Python caches.
- **Use:** Enforced automatically by Git on every `git status` and `git commit`.
- **Test:** Confirmed via `git status --ignored -s` that `.env.local` is strictly excluded.
- **Standout:** Explicitly keeps `neon.ts`/`package.json` out so the Python repo stays clean.

## `.streamlit/config.toml`
- **Why:** Forces a consistent light theme on local runs and Streamlit Community Cloud.
- **What:** Theme palette (`#ECEBE7` warm stone, `#FFFFFF` cards, `#1C1C1B` ink, `#C6F135` lime).
- **Use:** Loaded automatically by Streamlit before `app/main.py` renders.
- **Test:** Verified visually in local and deployed app with zero dark-mode overrides.
- **Standout:** Keeps branding identical across desktop, laptop, and hosted Cloud builds.

## `.streamlit/secrets.toml.example`
- **Why:** Shows exact TOML format required for Streamlit Community Cloud Secrets.
- **What:** Template keys for `DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, and optional Groq keys.
- **Use:** Copy values into Streamlit Cloud **Settings -> Secrets** before deploying.
- **Test:** Matched key-for-key against `app/config.py` `load_settings()` lookups.
- **Standout:** Clearly separates required primary keys from optional fallback keys.

## `Dockerfile`
- **Why:** Enables true multi-instance load balancing for 100+ concurrent users outside free single-container limits.
- **What:** Lightweight `python:3.12-slim` image running Streamlit on port `8501`.
- **Use:** Deploy via `gcloud run deploy --source .` or AWS App Runner with cloud secrets.
- **Test:** Standard build/run recipe documented in `docs/scaling_and_security.md` (requires Docker/Cloud Run to build).
- **Standout:** Pre-warms the FastEmbed ONNX model at build time to cut container cold-start lag.

## `README.md`
- **Why:** Gives reviewers, judges, and new developers one complete project overview.
- **What:** Problem, objectives, features, stack, Mermaid architecture + ER diagrams, setup, security, and limits.
- **Use:** Displayed automatically as the landing page of `github.com/Bhumika197/TicketRaiser`.
- **Test:** Verified Mermaid diagrams, paths, counts (`100,000` rows, `61` tests), and commands match code.
- **Standout:** Candidly documents real dataset duplication (99.99% templates) and free-tier trade-offs.

## `requirements.txt`
- **Why:** Locks lightweight Python dependencies needed both locally and on Streamlit Cloud.
- **What:** `streamlit`, `psycopg[binary]`, `psycopg-pool`, `pgvector`, `fastembed`, `scikit-learn`, `joblib`, `google-genai`, `groq`, `pytest`.
- **Use:** Installed via `pip install -r requirements.txt` and automatically by Streamlit Cloud.
- **Test:** Confirmed `torch installed: False` and clean install on Python 3.13 Windows.
- **Standout:** Zero PyTorch — ONNX embeddings + tiny scikit-learn bundle keep RAM tiny and installs fast.

## `app/__init__.py`
- **Why:** Marks `app/` as an importable Python package for tests, scripts, and Streamlit.
- **What:** Minimal package docstring with no side effects.
- **Use:** Enables clean `from app.<module> import ...` imports everywhere.
- **Test:** Verified across all `pytest` test modules and CLI scripts.
- **Standout:** Zero import-time network or model loading slows down tests or startups.

## `app/config.py`
- **Why:** Centralizes all settings so secrets are never hardcoded anywhere in code.
- **What:** Frozen `Settings` dataclass and `load_settings()` reading env, `.env.local`, and `st.secrets`.
- **Use:** Imported by `db.py`, `embeddings.py`, `rag.py`, `tickets.py`, and `main.py`.
- **Test:** Verified boolean presence flags locally and live on Streamlit Cloud without printing values.
- **Standout:** Seamless 3-tier priority works identically on Antigravity, Docker, and Streamlit Cloud.

## `app/db.py`
- **Why:** Eliminates slow repeated TLS handshakes and prevents SQL injection across all queries.
- **What:** Shared `psycopg_pool.ConnectionPool`, `get_conn()`, `fetch_one()`, `fetch_all()`, `execute()`, and size report.
- **Use:** Used by every backend module for parameterized SQL queries (`%s` placeholders).
- **Test:** Live benchmark dropped uncached Neon page load from `18.71s` to `1.46s` (`12.8x` faster).
- **Standout:** Registers `pgvector` once per pooled connection with automatic stale-connection recovery.

## `app/embeddings.py`
- **Why:** Converts tickets and help docs into comparable 384-dim vectors without PyTorch.
- **What:** Lazy singleton `TextEmbedding`, `chunk_text()`, `chunk_ticket_text()`, and `build_ticket_embedding_text()`.
- **Use:** Shared by live ticket CRUD, semantic search, RAG, KB manager, and `scripts/load_and_embed.py`.
- **Test:** Verified in `tests/test_chunking.py` (384-dim float32, norm `1.0`, overlap check).
- **Standout:** Keeps normal tickets as 1 vector and only splits tickets exceeding the 256-token safe budget.

## `app/kb.py`
- **Why:** Lets admins add or update help knowledge without running CLI scripts.
- **What:** `list_kb_documents()` and `upsert_kb_document()` with filename normalization and chunking.
- **Use:** Called directly by the **Knowledge Base** view inside Streamlit.
- **Test:** Verified in `tests/test_kb_and_pagination.py` and live Neon read (`3` docs, `12` chunks).
- **Standout:** Deletes stale chunks automatically when a document shrinks, preventing duplicate vectors.

## `app/main.py`
- **Why:** Delivers the complete interactive IT support platform in one fast web interface.
- **What:** Tabela-inspired floor-plan `All Tickets` canvas, `Open` hub, pixelated `In Progress` timelines, detail view, AI/KB/Radar views.
- **Use:** Run via `streamlit run app/main.py` locally or on Streamlit Community Cloud.
- **Test:** `py_compile`, zero-emoji scan, `st.dataframe left: 0`, and live `200 OK` probe verified.
- **Standout:** Clean URLs, zero-reload pill switching, light HTML tables, AI/human chairs, and animated IT-tip loader.

## `app/ml_model.py`
- **Why:** Lets users switch live from neural vectors to a model trained directly on all 100k Kaggle tickets.
- **What:** Lazy-loads `models/ticket_ml_bundle.joblib` for `issue_type` classification and TF-IDF resolved-pattern retrieval.
- **Use:** Called by **Semantic Search** engine switcher and the **Model Comparison** lab view.
- **Test:** Verified in `tests/test_ml_model.py` (`5` passing tests covering predictions, TF-IDF search, and metrics).
- **Standout:** `<5ms` zero-API inference with graceful fallback if the `.joblib` bundle is missing.

## `app/radar.py`
- **Why:** Detects widespread outages early instead of treating duplicate tickets as isolated issues.
- **What:** Real BFS cosine-similarity clustering, Neon incident persistence, idempotent 5-ticket demo seeder, and safe cleanup.
- **Use:** Triggered from the **Incident Radar** sidebar view with configurable window, count, and threshold.
- **Test:** Unit-tested in `tests/test_radar.py` and live-tested on Neon (`5` tickets clustered at `0.8971` sim).
- **Standout:** Clusters by actual vector meaning (not keywords) and caught/fixed `pgvector.Vector` conversion live.

## `app/rag.py`
- **Why:** Drafts accurate, cited support replies while refusing to hallucinate unsupported answers.
- **What:** Threshold gate (`not found`), strict citation prompt, `Gemini -> Groq` fallback, timeouts, and error handling.
- **Use:** Called by **RAG Reply**, **Smart Check-First Gate**, and inline **Ticket Detail** AI button.
- **Test:** Mock-tested in `tests/test_rag.py` and live-tested with Gemini across all 3 KB domains + off-topic.
- **Standout:** Short-circuits below similarity threshold so zero LLM quota is wasted on unrelated questions.

## `app/search.py`
- **Why:** Enables fast meaning-based retrieval for tickets, RAG grounding, and duplicate prevention.
- **What:** Cosine search (`1 - <=>`), multi-chunk deduplication, `retrieve_rag_context()`, and `find_solve_before_submit_suggestions()`.
- **Use:** Powers **Semantic Search**, **RAG Reply**, **Ticket Detail**, and **Check Dataset & Submit**.
- **Test:** Live-tested on Neon (`Billing`, `API/429`, `Login/MFA`, empty filters, and uncommon queries).
- **Standout:** Filters out non-actionable synthetic `"no response"` closes so RAG cites only real solutions.

## `app/tickets.py`
- **Why:** Enforces reliable ticket lifecycle integrity, audit history, and real-time vector sync.
- **What:** Sequence-backed CRUD, strict status guard, Self-Learning validation, AI reply logger, SQL pagination, and stats.
- **Use:** Core backend layer consumed by all workspace, directory, dashboard, and Radar views.
- **Test:** Tested in `tests/test_tickets.py`, `tests/test_kb_and_pagination.py`, and full live Neon lifecycle (`T-10001`).
- **Standout:** Uses `SELECT ... FOR UPDATE` row locking and blocks placeholder fixes like `"fixed"` or `"ok"`.

## `db/schema.sql`
- **Why:** Defines one unified database for transactional tickets, audit logs, vectors, KB chunks, and incidents.
- **What:** Idempotent DDL for `ticket_id_seq`, 7 tables, `CHECK` constraints, FK cascades, and 2 HNSW indexes.
- **Use:** Applied via `scripts/init_db.py` on a fresh Neon PostgreSQL database.
- **Test:** Verified live on Neon (`pgvector 0.8.7`, all 7 tables, both HNSW indexes active).
- **Standout:** Eliminates the need for a separate vector DB like Pinecone or ChromaDB.

## `docs/FILE_GUIDE.md`
- **Why:** Lets you explain every single file in the repo clearly in seconds during a demo or viva.
- **What:** Structured 5-line cards (`Why`, `What`, `Use`, `Test`, `Standout`) for every tracked file.
- **Use:** Read directly on GitHub or keep open as a quick-reference cheat sheet.
- **Test:** Cross-checked line-for-line against `git ls-files` after removing unused Node clutter.
- **Standout:** Maps every file straight back to real tests and its exact differentiating design decision.

## `docs/demo_scripts.md`
- **Why:** Makes live presentations repeatable, calm, and proof-driven without improvising inputs.
- **What:** 5 complete step-by-step scenarios covering Workspace/CRUD, Search, RAG, Radar, and Self-Learning.
- **Use:** Follow sequentially during demos or stakeholder walkthroughs.
- **Test:** Inputs verified live against Neon and Gemini (`not_found`, citations, clustering, learning).
- **Standout:** Clearly separates real/Kaggle records from synthetic `source='demo'` batches with safe cleanup.

## `docs/scaling_and_security.md`
- **Why:** Explains honestly how to restrict public access and scale beyond free-tier single-container limits.
- **What:** Streamlit Cloud invite-only Sharing guide, Neon `-pooler` setup, and Cloud Run load-balancer command.
- **Use:** Reference when moving from a class/demo app to 100+ concurrent team users.
- **Test:** Tuned pool settings (`max_size=10`, `max_waiting=40`) verified against `app/db.py`.
- **Standout:** Gives honest infrastructure limits instead of pretending a free container load-balances.

## `docs/kb/api_and_data_export.md`
- **Why:** Supplies rich, real-world API and export troubleshooting guidance missing from synthetic tickets.
- **What:** ~474-word guide covering HTTP `401`/`403`/`429`, SLA limits, webhooks, and async CSV exports.
- **Use:** Chunked and ingested into `kb_chunks` via `scripts/ingest_kb.py` or **Knowledge Base** UI.
- **Test:** Live RAG query for `HTTP 429` retrieved and cited this exact file (`sim=0.531–0.575`).
- **Standout:** Grounds SLA rate limits accurately (`60/300/1000 req/min`) without hallucination.

## `docs/kb/billing_and_invoices.md`
- **Why:** Grounds payment, refund, and invoice answers in consistent support policy.
- **What:** ~505-word guide covering failed payments, duplicate charges vs pending holds, upgrades, and refunds.
- **Use:** Embedded into 4 overlapping chunks inside `kb_chunks` for RAG and Solve Before Submit.
- **Test:** Live RAG query for duplicate charges retrieved and cited this file (`max_sim=0.715`).
- **Standout:** Explicitly instructs agents never to request full card numbers or CVV codes.

## `docs/kb/login_mfa_troubleshooting.md`
- **Why:** Anchors auth, lockout, SSO/SAML, and MFA replies — the highest-volume IT desk topic.
- **What:** ~537-word guide covering lockouts, TOTP clock drift, SAML errors, redirect loops, and escalation.
- **Use:** Embedded into 4 overlapping chunks inside `kb_chunks` for live RAG replies.
- **Test:** Live RAG query for password + MFA retrieved and cited chunks `0` and `1` (`sim=0.674`).
- **Standout:** Includes P1 outage escalation rules that align directly with Incident Radar alerts.

## `scripts/load_and_embed.py`
- **Why:** Runs bulk CSV inspection, embedding, and loading locally in pure Python with zero Colab dependency.
- **What:** Streaming `csv.DictReader` loader with `--inspect-only`, `--column-map`, `--limit`, `--full`, and DB size checks.
- **Use:** Run `python scripts/load_and_embed.py --csv path/to/tickets.csv --limit 10000` for any new CSV dataset.
- **Test:** Verified in `tests/test_loader.py` (`4` passing unit tests covering inspection, mapping, batching, and dedupe).
- **Standout:** Reuses `app/embeddings.py` and `is_meaningful_resolution()` directly so bulk and live indexing stay identical.

## `models/model_metrics.json`
- **Why:** Stores transparent training provenance and evaluation scores for the trained ML model.
- **What:** JSON recording `100,000` rows, `96` unique templates, `100.00%` stratified vs `50.70%` group-split accuracy.
- **Use:** Displayed directly inside the **Model Comparison** tab in Streamlit.
- **Test:** Validated against `tests/test_ml_model.py` bounds and key checks.
- **Standout:** Reports unseen-message leakage-free accuracy openly instead of bragging about template memorization.

## `models/ticket_ml_bundle.joblib`
- **Why:** Ships the trained classical ML model cleanly so Streamlit Cloud loads it with zero retraining.
- **What:** Compressed `29.4 KB` bundle holding the Logistic Regression classifier, TF-IDF vectorizer, and 96 resolved patterns.
- **Use:** Generated by `scripts/train_model.py` and read lazily by `app/ml_model.py`.
- **Test:** Exercised end-to-end in `tests/test_ml_model.py` (`account_access` prediction + login retrieval).
- **Standout:** Full 100k-trained model compressed smaller than a single JPEG thumbnail.

## `scripts/init_db.py`
- **Why:** Provides one repeatable command to bootstrap Neon PostgreSQL from scratch.
- **What:** Executes `db/schema.sql`, verifies `pgvector`, checks all 7 tables + `ticket_id_seq`, and prints DB size.
- **Use:** Run once locally with `.\.venv\Scripts\python.exe scripts\init_db.py`.
- **Test:** Executed live on Neon (`pgvector 0.8.7`, 7 tables, sequence verified, `8.69 MB` baseline).
- **Standout:** Fails gracefully with a clear config message if `DATABASE_URL` is missing.

## `scripts/ingest_kb.py`
- **Why:** Automates chunking, embedding, and upserting the 3 Markdown help documents into Neon.
- **What:** Reads `docs/kb/*.md`, splits into overlapping chunks, embeds with FastEmbed, and upserts to `kb_chunks`.
- **Use:** Run once after `init_db.py` (or whenever Markdown files in `docs/kb/` change).
- **Test:** Executed live on Neon (`3` documents -> `12` embedded chunks, `0` duplicates).
- **Standout:** Idempotent re-runs clean up stale extra chunks automatically.

## `scripts/train_model.py`
- **Why:** Trains a genuine scikit-learn model on all 100k Kaggle tickets locally in seconds without Colab.
- **What:** Builds TF-IDF + Logistic Regression pipeline, runs stratified + unseen-group splits, and saves `.joblib` + metrics JSON.
- **Use:** Run `python scripts/train_model.py --csv data/synthetic_it_support_tickets.csv`.
- **Test:** Executed live on all `100,000` rows (`6.56s`, `29.4 KB`, `100.00%` stratified / `50.70%` unseen).
- **Standout:** Uses sample-weighted unique messages so fitting all 100k rows finishes in seconds with minimal RAM.

## `tests/test_chunking.py`
- **Why:** Guarantees ticket and document chunking never silently truncates text past model token limits.
- **What:** 5 unit tests covering single-vector short tickets, overlap math, edge cases, formatting, and live FastEmbed.
- **Use:** Run via `pytest tests/test_chunking.py -v`.
- **Test:** All 5 tests passing in the `61 passed` suite.
- **Standout:** Actually executes real FastEmbed ONNX inference to prove `shape=(384,)` and unit L2 norm.

## `tests/test_kb_and_pagination.py`
- **Why:** Protects new KB ingestion, SQL `OFFSET` pagination, and persisted AI reply logging from regressions.
- **What:** 4 mocked unit tests for filename normalization, chunking, `LIMIT/OFFSET`, and `ai_reply` history rows.
- **Use:** Run via `pytest tests/test_kb_and_pagination.py -v`.
- **Test:** All 4 tests passing in the `61 passed` suite.
- **Standout:** Asserts exact SQL clauses (`LIMIT %s OFFSET %s`, `'ai_reply'`) without touching production rows.

## `tests/test_loader.py`
- **Why:** Verifies local bulk CSV inspection, column validation, and safe Neon batch loading without Colab.
- **What:** 4 unit tests covering status/priority parsing, missing-column checks, verified-solution flags, and mocked batch upserts.
- **Use:** Run via `pytest tests/test_loader.py -v`.
- **Test:** All 4 tests passing in the `61 passed` suite.
- **Standout:** Confirms `"closed without further action"` rows are never flagged as `has_verified_solution=True`.

## `tests/test_ml_model.py`
- **Why:** Guarantees the trained classical ML switcher never regresses or hides broken metrics.
- **What:** 5 unit tests covering bundle presence, probability output, empty-input rejection, TF-IDF search, and missing-file handling.
- **Use:** Run via `pytest tests/test_ml_model.py -v`.
- **Test:** All 5 tests passing in the `61 passed` suite.
- **Standout:** Verifies both accuracy metrics and real resolved-ticket retrieval counts against the 100k bundle.

## `tests/test_radar.py`
- **Why:** Proves Incident Radar groups by true vector meaning and keeps demo seeding/cleanup safe.
- **What:** 6 unit tests covering cosine clustering, `min_tickets`, idempotent seeding, demo-only cleanup, and SBS.
- **Use:** Run via `pytest tests/test_radar.py -v`.
- **Test:** All 6 tests passing in the `61 passed` suite.
- **Standout:** Explicitly tests orthogonal vectors sharing a `product_area` do **not** falsely cluster together.

## `tests/test_rag.py`
- **Why:** Guarantees grounded citations, `not found` blocking, and crash-free LLM fallback behavior.
- **What:** 7 unit tests for threshold gate, empty queries, citations prompt, 429 errors, missing keys, and Groq fallback.
- **Use:** Run via `pytest tests/test_rag.py -v`.
- **Test:** All 7 tests passing in the `61 passed` suite.
- **Standout:** Verifies the LLM function is literally **never called** when similarity falls below threshold.

## `tests/test_tickets.py`
- **Why:** Prevents broken ticket workflows, bad IDs, or junk Self-Learning resolution notes from entering RAG.
- **What:** 30 parametrized unit tests for valid/blocked status jumps, ID parsing, resolution validation, and CRUD.
- **Use:** Run via `pytest tests/test_tickets.py -v`.
- **Test:** All 30 tests passing in the `61 passed` suite.
- **Standout:** Exhaustively verifies every illegal status jump and placeholder fix (`"ok"`, `"fixed"`, `"no response"`).
