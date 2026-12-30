# TicketRaiser

AI-powered IT support ticket management system built with **Streamlit**, **Neon PostgreSQL + pgvector**, **FastEmbed** (`all-MiniLM-L6-v2`, 384-dim ONNX — no PyTorch), and **Gemini API** (with optional **Groq** fallback).

---

## 1. Problem Statement
Support teams waste time manually searching historical tickets for repeat issues, rewriting standard troubleshooting replies, and noticing widespread login or outage spikes too late. At the same time, naive LLM assistants hallucinate fixes when no real evidence exists.

## 2. Project Objectives
- Provide complete ticket lifecycle management with strict status transitions and full audit history.
- Enable semantic search and grounded RAG replies citing real ticket IDs and help documents.
- Detect emerging incident spikes automatically via vector similarity clustering (**Incident Radar**).
- Reduce repeat tickets via **Solve Before Submit** and continuously improve answers via **Self-Learning**.
- Stay fully cloud-friendly on free tiers with zero local databases, Docker, or PyTorch required.

## 3. Core Features
- **Overview Dashboard:** Live Neon KPIs, status cards, priority distribution chart, product area chart, multi-filter recent ticket table, and DB storage report.
- **Create Ticket + Solve Before Submit:** Sequence-backed unique ticket IDs (`ticket_id_seq`), triggered semantic solution suggestions before submission, mandatory field validation, and duplicate-submit protection.
- **View Ticket:** Search by numeric ID (`10001`) or external dataset ID (`TCKT_000001`) with full details, metadata, timestamps, self-learning verification badge, and audit history.
- **Update Ticket + Self-Learning:** Enforces `Open -> In Progress -> Resolved -> Closed`, blocks invalid jumps, requires meaningful resolution notes when resolving (rejects placeholders like `"ok"` or `"fixed"`), refreshes vectors in place (no duplicate vectors), and immediately exposes verified fixes to Search, Solve Before Submit, and RAG.
- **Semantic Search:** Natural-language search using `pgvector` cosine similarity with status, product area, and verified-resolution filters.
- **RAG Reply Assistant:** Retrieves resolved tickets (excluding non-fix `"no response"` closes) and overlapping KB chunks; enforces similarity threshold (`not found` below threshold); cites exact Ticket IDs and document names; copyable draft reply; shows provider and model used; gracefully falls back from Gemini to Groq.
- **Incident Radar:** Configurable time window, minimum ticket count, and similarity threshold; real cosine-similarity BFS clustering (not keyword/category matching); idempotent 5-ticket synthetic login demo generator and safe demo-only cleanup button.

## 4. Technology Stack
| Layer | Technology |
|---|---|
| Frontend / UI | Python + Streamlit |
| Database & Vectors | Neon Free PostgreSQL + `pgvector` (0.8.7) |
| Embeddings | `fastembed` (`sentence-transformers/all-MiniLM-L6-v2`, 384 dims, ONNX CPU) |
| Primary LLM | Google Gemini API (`google-genai`, free tier, configurable via env/secrets) |
| Fallback LLM | Groq API (`groq`, optional free tier) |
| Bulk Data Loader | Google Colab notebook (one-time loader only) |
| Hosting | Streamlit Community Cloud |

## 5. System Architecture

```mermaid
flowchart LR
    Agent[Support Agent] --> UI[Streamlit UI - app/main.py]
    UI --> Tickets[app/tickets.py]
    UI --> Search[app/search.py]
    UI --> RAG[app/rag.py]
    UI --> Radar[app/radar.py]
    Tickets --> Emb[app/embeddings.py - FastEmbed 384d ONNX]
    Search --> Emb
    RAG --> Emb
    Tickets --> DB[(Neon PostgreSQL + pgvector)]
    Search --> DB
    RAG --> DB
    Radar --> DB
    RAG --> Gemini[Gemini API Primary]
    RAG -.optional fallback.-> Groq[Groq API Fallback]
    Colab[Google Colab One-Time Loader] --> DB
```

## 6. RAG Workflow
1. Agent enters customer issue text in **RAG Reply**.
2. `fastembed` encodes the query once into an L2-normalized 384-dim vector.
3. `app/search.py` queries `ticket_embeddings` (resolved tickets with meaningful non-placeholder resolutions only) and `kb_chunks` (overlapping help doc chunks).
4. `app/rag.py` compares the highest similarity against `RAG_SIMILARITY_THRESHOLD` (default `0.45`).
5. If below threshold, returns `not found` immediately without calling any LLM.
6. If above threshold, constructs a citation-enforced prompt, calls Gemini primary (falling back to Groq on errors/429/timeouts), displays provider/model used, and surfaces copyable text plus all retrieved sources.

## 7. Database Architecture & Schema Overview
Neon PostgreSQL hosts both transactional and vector tables inside a single database (`db/schema.sql`):
- **`ticket_id_seq`:** PostgreSQL sequence synced past `MAX(ticket_id)`.
- **`tickets`:** Core ticket fields (`ticket_id`, `external_id`, `subject`, `description`, `product_area`, `issue_type`, `priority`, `status`, `assignee`, `resolution_note`, `source`, `metadata` JSONB, timestamps).
- **`ticket_history`:** Immutable timestamped audit trail for every create/update action.
- **`ticket_embeddings`:** `vector(384)` with HNSW cosine index (`m=16, ef_construction=64`), `UNIQUE (ticket_id, chunk_index)`, and metadata including `has_verified_solution`.
- **`kb_documents` & `kb_chunks`:** Separate tables storing full Markdown help guides and overlapping 180-word chunks (`35`-word overlap) with `vector(384)` HNSW index.
- **`incidents` & `incident_tickets`:** Detected Incident Radar clusters and member ticket mappings.

## 8. Dataset Details
- Source: Kaggle `ahsanneural/synthetic-it-support-tickets` (100,000 rows x 20 columns).
- Current live Neon database holds **10,000 tickets + 10,000 vectors** (~42 MB / 1 GB Neon free limit; 100k projected ~350–430 MB).
- **Data quality audit findings (from real CSV inspection):**
  - No `subject` or `assignee` column (`subject` derived from `initial_message`; `assignee` defaults to `Unassigned`).
  - `resolution_summary`: **39.89% missing**, only **9 unique templates (99.99% duplication)** — 9,982 rows are `"Ticket closed without further action after no response from the customer."`.
  - `agent_first_reply`: only **32 unique templates (99.97% duplication)**.
  - `initial_message`: only **96 unique messages**.
  - RAG explicitly filters out non-actionable `"no response"` closes and prioritizes the 3 rich KB documents plus agent-verified Self-Learning resolutions.

## 9. Local Setup & Cloud Configuration
1. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env.local` (or `.env`) and set your Neon URL and Gemini key (never commit this file).
3. Initialize schema and ingest the 3 help documents (only needed once on a fresh DB):
   ```powershell
   .\.venv\Scripts\python.exe scripts\init_db.py
   .\.venv\Scripts\python.exe scripts\ingest_kb.py
   ```
4. Launch the app:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app\main.py
   ```

## 10. Environment Variables & Secrets
| Variable | Required | Default | Purpose |
|---|---|---|---|
| `DATABASE_URL` | Yes | — | Neon PostgreSQL connection string (`?sslmode=require`) |
| `GEMINI_API_KEY` | Yes (for live LLM) | — | Google AI Studio free-tier API key |
| `GEMINI_MODEL` | No | `gemini-3.1-flash-lite` | Primary Gemini model name |
| `LLM_PROVIDER` | No | `gemini` | Primary provider (`gemini` or `groq`) |
| `LLM_FALLBACK_PROVIDER` | No | `groq` | Optional fallback provider |
| `GROQ_API_KEY` | No | — | Optional Groq free-tier fallback key |
| `GROQ_MODEL` | No | `llama-3.1-8b-instant` | Optional Groq model name |
| `LLM_TIMEOUT_SECONDS` | No | `30` | Timeout per LLM request |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | FastEmbed ONNX model |
| `EMBEDDING_DIM` | No | `384` | Vector dimensions |
| `RAG_SIMILARITY_THRESHOLD` | No | `0.45` | Minimum cosine similarity for RAG |
| `RADAR_WINDOW_MINUTES` | No | `60` | Default Incident Radar window |
| `RADAR_MIN_TICKETS` | No | `3` | Minimum tickets to trigger incident alert |
| `RADAR_SIMILARITY_THRESHOLD` | No | `0.72` | Minimum cosine similarity for clustering |

## 11. Streamlit Community Cloud Deployment
1. Push your latest code to `https://github.com/Bhumika197/TicketRaiser`.
2. Go to https://share.streamlit.io -> **New app**.
3. Select repository `Bhumika197/TicketRaiser`, branch `main`, main file path **`app/main.py`**.
4. Open **Advanced settings -> Secrets** and paste your values following `.streamlit/secrets.toml.example` (`DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, and optional `GROQ_API_KEY` / `GROQ_MODEL`).
5. Click **Deploy**. The app reads `st.secrets` automatically via `app/config.py` and connects directly to Neon. On first cold start, FastEmbed downloads the lightweight (~90 MB) ONNX model into the container cache (no PyTorch).

## 12. Testing Instructions
Run the automated test suite (mocked unit tests + FastEmbed vector check):
```powershell
.\.venv\Scripts\python.exe -m pytest tests\ -v
```
See `docs/demo_scripts.md` for live end-to-end Neon + Gemini demo walkthroughs.

## 13. Security Notes
- Secrets live only in `.env.local` (local, Git-ignored), Colab Secrets (bulk loader), or Streamlit Cloud Secrets (hosting).
- All SQL queries use parameterized `psycopg` placeholders (`%s`).
- Authentication is **not** currently implemented in this demo build; before multi-user production rollout, add an OAuth/OIDC provider (e.g., Neon Auth or Auth0 free tier) rather than a mock login screen.

## 14. Known Limitations
- Kaggle dataset text is heavily synthetic/templated (96 unique messages, 9 unique resolution notes).
- Groq live fallback is only active once `GROQ_API_KEY` is configured.
- Streamlit Cloud free tier may sleep idle apps and re-download the ~90 MB FastEmbed ONNX model on container rebuilds.
- No role-based authentication yet.

## 15. Future Enhancements
- Add role-based authentication (Neon Auth / OIDC) for agent vs admin actions.
- Optional hybrid search combining BM25 keyword matching with pgvector cosine similarity.
- Automated email/Slack webhook alerts when Incident Radar detects P1 spikes.
- Load remaining 90,000 Kaggle rows via Colab Cell 9 (`RUN_FULL_LOAD = True`) if desired.

## 16. Demo Scripts
Five repeatable walkthrough scenarios are documented in [docs/demo_scripts.md](docs/demo_scripts.md).
