# TicketRaiser

AI-powered IT support ticket management system built with **Streamlit**, **Neon PostgreSQL + pgvector**, **FastEmbed** (`all-MiniLM-L6-v2`, 384-dim ONNX — no PyTorch), and **Gemini API** (with **Groq** fallback).

## Key Features

- **Sequence-backed Ticket Creation:** Unique ticket IDs via PostgreSQL sequence (`ticket_id_seq`) continuing seamlessly after bulk-loaded records.
- **View Ticket:** Lookup by numeric ID (`10001`) or external dataset ID (`TCKT_000001`) with status, assignee, latest update, full audit history, and vector sync metadata.
- **Strict Lifecycle Updates:** Enforces `Open -> In Progress -> Resolved -> Closed`, blocks invalid jumps, logs every field change with timestamps, and refreshes embeddings and metadata on every update.
- **Semantic Ticket Search:** Natural-language search powered by `fastembed` (`sentence-transformers/all-MiniLM-L6-v2`, 384 dims) and Neon `pgvector` HNSW cosine indexes.
- **Grounded RAG Reply Assistant:** Retrieves similar resolved tickets (filtering out non-actionable "no response" closes) and overlapping help document chunks. Returns `not found` below the similarity threshold and never invents a fix. Automatically falls back from Gemini to Groq on rate limits or errors.
- **Bulk Ingestion Notebook:** Google Colab notebook (`notebooks/load_and_embed.ipynb`) for inspecting real Kaggle dataset columns, reporting missing/repetitive resolution text, loading 10,000 rows first with DB size projections, and optionally scaling to 100,000 rows.

## Architecture

```mermaid
flowchart LR
    U[User / Support Agent] --> S[Streamlit UI]
    S --> T[Ticket Service]
    S --> SR[Semantic Search]
    S --> R[RAG Reply Service]
    T --> E[FastEmbed ONNX 384d]
    SR --> E
    R --> E
    T --> DB[(Neon PostgreSQL + pgvector)]
    SR --> DB
    R --> DB
    R --> G[Gemini API Primary]
    R -.fallback.-> Q[Groq API Fallback]
    C[Google Colab One-Time Loader] --> DB
```

## Project Structure

```text
TicketRaiser/
├── .env.example
├── .streamlit/config.toml
├── app/
│   ├── config.py
│   ├── db.py
│   ├── embeddings.py
│   ├── main.py
│   ├── rag.py
│   ├── search.py
│   └── tickets.py
├── db/schema.sql
├── docs/kb/
│   ├── api_and_data_export.md
│   ├── billing_and_invoices.md
│   └── login_mfa_troubleshooting.md
├── notebooks/load_and_embed.ipynb
├── scripts/
│   ├── init_db.py
│   └── ingest_kb.py
└── tests/
    ├── test_rag.py
    └── test_tickets.py
```

## Quick Start

1. **Create environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Configure environment variables**
   Copy `.env.example` to `.env` (or `.env.local`) and fill in:
   - `DATABASE_URL` (Neon PostgreSQL with `?sslmode=require`)
   - `GEMINI_API_KEY` and `GEMINI_MODEL`
   - `GROQ_API_KEY` and `GROQ_MODEL` *(optional fallback)*
3. **Initialize schema and ingest help docs**
   ```bash
   .\.venv\Scripts\python.exe scripts\init_db.py
   .\.venv\Scripts\python.exe scripts\ingest_kb.py
   ```
4. **Run the app**
   ```bash
   .\.venv\Scripts\python.exe -m streamlit run app\main.py
   ```
5. **Run unit tests**
   ```bash
   .\.venv\Scripts\python.exe -m pytest tests\ -v
   ```

## Dataset Note

Bulk data source: `ahsanneural/synthetic-it-support-tickets` (100,000 rows × 20 columns). Direct inspection revealed that `resolution_summary` is 39.89% empty with only 9 unique synthetic templates (99.99% duplication), including non-fix closes (`no response from the customer`). RAG filters out those non-actionable closes and grounds answers in the rich chunked help documents and real resolved tickets.

## Security

- Secrets live only in `.env`, `.env.local`, and Colab Secrets — all excluded via `.gitignore`.
- All database queries use parameterized SQL (`psycopg` `%s` placeholders).
