-- =============================================================================
-- AI-Powered IT Support Ticket Management System
-- PostgreSQL + pgvector Schema (Neon Free Tier Compatible)
-- =============================================================================
-- Safe to run multiple times (idempotent via IF NOT EXISTS).
-- Embedding model: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)
-- =============================================================================

-- 1. Enable pgvector extension for similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Ticket ID sequence
-- After bulk loading N tickets (e.g. 1..10000), Phase 2 syncs this sequence:
--   SELECT setval('ticket_id_seq', COALESCE((SELECT MAX(ticket_id) FROM tickets), 1), true);
-- So if 5000 exists, the very next created ticket gets 5001.
CREATE SEQUENCE IF NOT EXISTS ticket_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

-- 3. Core tickets table
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id       BIGINT PRIMARY KEY DEFAULT nextval('ticket_id_seq'),
    external_id     TEXT UNIQUE,                -- Original dataset ID (e.g. TCKT_000001), NULL for app-created tickets
    subject         TEXT NOT NULL,
    description     TEXT NOT NULL,
    product_area    TEXT NOT NULL,
    issue_type      TEXT,
    priority        TEXT NOT NULL DEFAULT 'Medium',
    status          TEXT NOT NULL DEFAULT 'Open'
                    CHECK (status IN ('Open', 'In Progress', 'Resolved', 'Closed')),
    assignee        TEXT NOT NULL DEFAULT 'Unassigned',
    resolution_note TEXT,
    source          TEXT NOT NULL DEFAULT 'app'
                    CHECK (source IN ('app', 'kaggle', 'demo')),
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb, -- Extra mapped dataset fields
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at     TIMESTAMPTZ,
    closed_at       TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_tickets_status       ON tickets (status);
CREATE INDEX IF NOT EXISTS idx_tickets_product_area ON tickets (product_area);
CREATE INDEX IF NOT EXISTS idx_tickets_priority     ON tickets (priority);
CREATE INDEX IF NOT EXISTS idx_tickets_created_at   ON tickets (created_at DESC);

-- 4. Ticket audit history table (every create/status/assignee/note change logged)
CREATE TABLE IF NOT EXISTS ticket_history (
    history_id      BIGSERIAL PRIMARY KEY,
    ticket_id       BIGINT NOT NULL REFERENCES tickets(ticket_id) ON DELETE CASCADE,
    field_changed   TEXT NOT NULL,              -- e.g. 'created', 'status', 'assignee', 'note', 'resolution_note'
    old_value       TEXT,
    new_value       TEXT,
    note            TEXT,
    changed_by      TEXT NOT NULL DEFAULT 'system',
    changed_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ticket_history_ticket_id
    ON ticket_history (ticket_id, changed_at DESC);

-- 5. Ticket embeddings table
-- Usually 1 row per ticket (chunk_index = 0).
-- If a ticket exceeds the model token limit (256 tokens), it is split into
-- multiple overlapping chunks (chunk_index = 0, 1, 2, ...).
-- Note: On Neon 1 GB free tier, measure size after loading 10,000 rows before
-- scaling to 100,000 rows. Switch to halfvec(384) if HNSW index size is tight.
CREATE TABLE IF NOT EXISTS ticket_embeddings (
    embedding_id    BIGSERIAL PRIMARY KEY,
    ticket_id       BIGINT NOT NULL REFERENCES tickets(ticket_id) ON DELETE CASCADE,
    chunk_index     INT NOT NULL DEFAULT 0,
    embedded_text   TEXT NOT NULL,
    embedding       vector(384) NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (ticket_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_ticket_embeddings_ticket_id
    ON ticket_embeddings (ticket_id);

CREATE INDEX IF NOT EXISTS idx_ticket_embeddings_hnsw
    ON ticket_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 6. Help documents (Knowledge Base) metadata & full text
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id          BIGSERIAL PRIMARY KEY,
    doc_name        TEXT NOT NULL UNIQUE,       -- e.g. 'login_troubleshooting.md' (used in RAG citations)
    title           TEXT NOT NULL,
    product_area    TEXT,
    content         TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. Help document overlapping chunks (separate table from tickets)
CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id        BIGSERIAL PRIMARY KEY,
    doc_id          BIGINT NOT NULL REFERENCES kb_documents(doc_id) ON DELETE CASCADE,
    doc_name        TEXT NOT NULL,
    chunk_index     INT NOT NULL,
    chunk_text      TEXT NOT NULL,
    embedding       vector(384) NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_doc_id
    ON kb_chunks (doc_id);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw
    ON kb_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 8. Incident Radar tables (groups similar tickets arriving inside a time window)
CREATE TABLE IF NOT EXISTS incidents (
    incident_id           BIGSERIAL PRIMARY KEY,
    title                 TEXT NOT NULL,
    summary               TEXT,
    product_area          TEXT,
    status                TEXT NOT NULL DEFAULT 'Active'
                          CHECK (status IN ('Active', 'Acknowledged', 'Resolved')),
    ticket_count          INT NOT NULL DEFAULT 0,
    window_minutes        INT NOT NULL,
    similarity_threshold  REAL NOT NULL,
    centroid_embedding    vector(384),
    first_ticket_at       TIMESTAMPTZ,
    last_ticket_at        TIMESTAMPTZ,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_incidents_status
    ON incidents (status, last_ticket_at DESC);

CREATE TABLE IF NOT EXISTS incident_tickets (
    incident_id      BIGINT NOT NULL REFERENCES incidents(incident_id) ON DELETE CASCADE,
    ticket_id        BIGINT NOT NULL REFERENCES tickets(ticket_id) ON DELETE CASCADE,
    similarity_score REAL,
    added_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (incident_id, ticket_id)
);

CREATE INDEX IF NOT EXISTS idx_incident_tickets_ticket_id
    ON incident_tickets (ticket_id);
