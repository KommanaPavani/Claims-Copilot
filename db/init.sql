-- Health insurance claims copilot: database schema
-- Runs automatically the first time the Docker database starts.
-- To re-run from scratch: docker compose down -v && docker compose up -d db

CREATE EXTENSION IF NOT EXISTS vector;

-- Adjusters and managers
CREATE TABLE users (
    id          SERIAL PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT UNIQUE NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('adjuster', 'manager')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Policy master data
CREATE TABLE policies (
    id            TEXT PRIMARY KEY,               -- e.g. 'P-1023'
    holder_name   TEXT NOT NULL,
    plan_name     TEXT NOT NULL,
    start_date    DATE NOT NULL,
    sum_insured   NUMERIC(12, 2) NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Policy wording split by clause, for RAG
-- One row per clause of a policy document (plan_name links wording to policies)
CREATE TABLE policy_chunks (
    id          SERIAL PRIMARY KEY,
    plan_name   TEXT NOT NULL,
    section     TEXT,
    clause_no   TEXT,
    page        INT,
    text        TEXT NOT NULL,
    embedding   vector(384),                       -- bge-small-en-v1.5 size
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX policy_chunks_embedding_idx ON policy_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX policy_chunks_tsv_idx ON policy_chunks USING gin (tsv);

-- One row per claim
CREATE TABLE claims (
    id            SERIAL PRIMARY KEY,
    policy_id     TEXT NOT NULL REFERENCES policies(id),
    claim_type    TEXT NOT NULL DEFAULT 'health_reimbursement',
    amount        NUMERIC(12, 2),
    status        TEXT NOT NULL DEFAULT 'Received'
                  CHECK (status IN ('Received', 'Processing', 'Pending review',
                                    'Approved', 'Rejected', 'Awaiting documents', 'Settled')),
    sla_due_at    TIMESTAMPTZ,
    sla_status    TEXT NOT NULL DEFAULT 'On track'
                  CHECK (sla_status IN ('On track', 'At risk', 'Breached', 'Paused', 'Met')),
    sla_paused_at TIMESTAMPTZ,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    settled_at    TIMESTAMPTZ
);
CREATE INDEX claims_status_idx ON claims (status);

-- Uploaded files (bills, discharge summaries)
CREATE TABLE claim_documents (
    id          SERIAL PRIMARY KEY,
    claim_id    INT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    doc_type    TEXT NOT NULL,                     -- 'hospital_bill', 'discharge_summary', ...
    file_path   TEXT NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Output of document extraction
CREATE TABLE extracted_fields (
    claim_id    INT PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    fields      JSONB NOT NULL,
    confidence  REAL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Output of the RAG policy check
CREATE TABLE coverage_checks (
    claim_id       INT PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    verdict        TEXT NOT NULL,                  -- 'covered', 'not_covered', 'partially_covered', 'unclear'
    explanation    TEXT,
    cited_clauses  JSONB,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Output of the fraud model
CREATE TABLE fraud_scores (
    claim_id       INT PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    score          REAL NOT NULL,                  -- 0 to 1
    risk_level     TEXT NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High')),
    shap_reasons   JSONB,
    model_version  TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- AI-written case note for the adjuster
CREATE TABLE case_notes (
    claim_id    INT PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    note        TEXT NOT NULL,
    model       TEXT,                              -- 'fine-tuned' or 'gemini'
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Audit trail: every status change and who made it
CREATE TABLE claim_events (
    id           SERIAL PRIMARY KEY,
    claim_id     INT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    from_status  TEXT,
    to_status    TEXT NOT NULL,
    actor        TEXT NOT NULL,                    -- user email or 'system'
    note         TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX claim_events_claim_idx ON claim_events (claim_id);

-- Demo users
INSERT INTO users (name, email, role) VALUES
    ('Demo Adjuster', 'adjuster@example.com', 'adjuster'),
    ('Demo Manager',  'manager@example.com',  'manager');
