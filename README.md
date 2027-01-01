# TicketRaiser

An IT support ticket system that checks whether a problem has already been solved before you raise it again.

**Live :** https://ticketraiser.streamlit.app

**Live app:** https://ticketraiser.streamlit.app

---

## Why

Support teams answer the same questions repeatedly, and the old fix sits buried in a closed ticket. Keyword search misses it when the next person words the problem differently. TicketRaiser searches by meaning and drafts a cited reply from past fixes and help documents.

## What it does

- **Check before submit:** shows similar resolved tickets and help articles before a new ticket is created (and drafts an answer if a match exists).
- **Ticket lifecycle:** `Open -> In Progress -> Resolved -> Closed`, one step at a time, with a full timestamped history of changes.
- **Semantic search:** finds related tickets even when the wording differs.
- **Suggested replies:** drafts an answer with ticket and document citations. If nothing is similar enough, it says `"not found"` and skips the LLM.
- **Incident Radar:** groups similar tickets arriving close together using cosine similarity, to surface a possible outage.
- **Self-learning & Knowledge Base:** tickets resolved with meaningful notes are re-indexed immediately for future answers, and help docs can be added or updated directly inside the app.
- **Live Model Switcher & Comparison Lab:** toggle side-by-side between **Pre-trained Neural Vectors** (`all-MiniLM-L6-v2` + `pgvector` HNSW) and a **Trained ML Model** (`TF-IDF + Logistic Regression` trained on all **100,000** Kaggle tickets).

## How it works

```text
Query -> FastEmbed (384d) -> pgvector search (resolved tickets + help docs)
      -> similarity threshold -> Gemini (fallback: Groq) -> cited draft
```

| Part | Used |
|---|---|
| UI | Streamlit |
| Database | Neon PostgreSQL with `pgvector` (HNSW cosine index) |
| Embeddings | `all-MiniLM-L6-v2` through FastEmbed (ONNX) |
| Trained ML (alt) | `TF-IDF + Logistic Regression` (`29.4 KB`, trained on 100k Kaggle rows) |
| LLM | Gemini API (`gemini-3.1-flash-lite`), with Groq fallback |

### Clever bits & design choices

- **One database for tickets and vectors:** no separate vector store to host or keep in sync.
- **FastEmbed (ONNX) instead of PyTorch:** stays light (~90 MB model) on free hosting and low-powered laptops.
- **Meaningful-resolution filter:** notes like `"fixed"`, `"ok"`, or `"closed without further action"` are rejected and never offered as fixes.
- **Short-circuit threshold gate:** unrelated questions return `"not found"` before calling the LLM, preventing hallucinations and saving quota.
- **Connection pooling + shared cache:** `psycopg_pool` and `@st.cache_data` dropped live Neon loads from `18.71s` to `1.46s` (`~0.05s` cached).

<details>
<summary><strong>Architecture & Database Diagrams</strong></summary>

```mermaid
flowchart LR
    Agent[Support Agent] --> UI[Streamlit UI - app/main.py]
    UI --> Tickets[app/tickets.py]
    UI --> Search[app/search.py]
    UI --> RAG[app/rag.py]
    UI --> Radar[app/radar.py]
    Tickets --> Emb[FastEmbed ONNX 384d]
    Search --> Emb
    RAG --> Emb
    Tickets --> DB[(Neon PostgreSQL + pgvector)]
    Search --> DB
    RAG --> DB
    Radar --> DB
    RAG --> Gemini[Gemini Primary]
    RAG -.optional fallback.-> Groq[Groq Fallback]
    Loader[scripts/load_and_embed.py] --> DB
```

```mermaid
erDiagram
    tickets ||--o{ ticket_history : "logs changes & AI replies"
    tickets ||--o{ ticket_embeddings : "indexed into"
    kb_documents ||--o{ kb_chunks : "split into"
    incidents ||--o{ incident_tickets : "groups"
    tickets ||--o{ incident_tickets : "belongs to"

    tickets {
        bigint ticket_id PK "DEFAULT nextval('ticket_id_seq')"
        text external_id UK
        text subject
        text description
        text product_area
        text priority
        text status "Open | In Progress | Resolved | Closed"
        text assignee
        text resolution_note
        text source "app | kaggle | demo"
        jsonb metadata
        timestamptz created_at
        timestamptz updated_at
    }
    ticket_history {
        bigserial history_id PK
        bigint ticket_id FK
        text field_changed
        text old_value
        text new_value
        text note
        text changed_by
        timestamptz changed_at
    }
    ticket_embeddings {
        bigserial embedding_id PK
        bigint ticket_id FK
        int chunk_index
        text embedded_text
        vector_384 embedding "HNSW cosine"
        jsonb metadata "has_verified_solution"
    }
    kb_documents {
        bigserial doc_id PK
        text doc_name UK
        text title
        text product_area
        text content
    }
    kb_chunks {
        bigserial chunk_id PK
        bigint doc_id FK
        text doc_name
        int chunk_index
        text chunk_text
        vector_384 embedding "HNSW cosine"
    }
    incidents {
        bigserial incident_id PK
        text title
        text product_area
        text status "Active | Acknowledged | Resolved"
        int ticket_count
        int window_minutes
        real similarity_threshold
    }
    incident_tickets {
        bigint incident_id PK,FK
        bigint ticket_id PK,FK
        real similarity_score
    }
```

</details>

## Run it locally

You need Python (the `Dockerfile` uses 3.12), a Neon PostgreSQL database, and a Gemini or Groq API key.

```bash
git clone https://github.com/Bhumika197/TicketRaiser.git
cd TicketRaiser
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # add DATABASE_URL and GEMINI_API_KEY
python scripts/init_db.py  # create tables and pgvector indexes
python scripts/ingest_kb.py  # load 3 sample help docs
streamlit run app/main.py
```

To load sample or new tickets from any CSV directly on your machine (no Colab required):

```bash
python scripts/load_and_embed.py --csv path/to/tickets.csv --inspect-only
python scripts/load_and_embed.py --csv path/to/tickets.csv --limit 10000
```

It defaults to the verified column mapping for the [synthetic IT support dataset from Kaggle](https://www.kaggle.com/datasets/ahsanneural/synthetic-it-support-tickets) (pass `--column-map map.json` for custom schemas, and `--full` to load all rows after checking DB size). New tickets created or resolved inside the app are embedded automatically — you never need to re-run this script for normal use.

## Tests

```bash
python -m pytest
```

61 automated tests cover lifecycle rules, chunking, pagination, KB management, CSV bulk loading, trained ML classification/search, Incident Radar clustering, threshold blocking, and LLM fallback. One embedding test needs internet access the first time to download the FastEmbed model.

## Limitations

- **No built-in login or user roles.** Anyone who can open the app can edit tickets (restrict access via Streamlit Cloud **Settings -> Sharing** if needed).
- **Synthetic sample data:** all **100,000** Kaggle rows are loaded (`386 MB / 1 GB` on Neon), and the CSV has only 96 unique messages and 9 resolution templates (39.89% empty). That is why the trained TF-IDF model scores `100.00%` on a random 80/20 split but `50.70%` on unseen message phrasing — shown transparently inside **Model Comparison**.
- **AI replies are drafts:** a human support agent should always review them before sending — especially for refunds, lockouts, or security issues.
- **Free-tier limits:** Groq fallback is mock-tested only until `GROQ_API_KEY` is added; Streamlit Cloud Free runs one shared container (see `docs/scaling_and_security.md` for Cloud Run scaling).

## More docs

- [docs/FILE_GUIDE.md](docs/FILE_GUIDE.md) — every file explained in 5 lines (why, what, use, test, standout)
- [docs/demo_scripts.md](docs/demo_scripts.md) — 5 repeatable live demo scenarios
- [docs/scaling_and_security.md](docs/scaling_and_security.md) — access control and Cloud Run load-balancing guide
