-- Enterprise Insurance Claims Intelligence and Fraud Detection Copilot
-- Motor insurance database schema (PostgreSQL 16 + pgvector)
--
-- Runs automatically the first time the Docker database starts (empty volume).
-- To rebuild from scratch:  docker compose down -v   then   docker compose up -d

CREATE EXTENSION IF NOT EXISTS vector;     -- embeddings for policy RAG
CREATE EXTENSION IF NOT EXISTS pgcrypto;   -- password hashing for demo users

-- ---------------------------------------------------------------------------
-- Users and roles
-- ---------------------------------------------------------------------------
CREATE TABLE users (
    id              SERIAL PRIMARY KEY,
    full_name       TEXT NOT NULL,
    email           TEXT UNIQUE NOT NULL,
    phone           TEXT,
    password_hash   TEXT NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('customer', 'approver', 'manager', 'admin')),
    approval_limit  NUMERIC(12, 2),            -- max claim amount this user may approve (approver/manager only)
    date_of_birth       DATE,                  -- fraud feature: age of policyholder
    address_changed_at  DATE,                  -- fraud feature: recent address change (NULL = never changed)
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- Motor policies (one vehicle per policy)
-- ---------------------------------------------------------------------------
CREATE TABLE policies (
    id                SERIAL PRIMARY KEY,
    policy_number     TEXT UNIQUE NOT NULL,     -- e.g. 'MOT-2026-000123'
    customer_id       INT NOT NULL REFERENCES users(id),
    policy_type       TEXT NOT NULL CHECK (policy_type IN ('comprehensive', 'third_party', 'own_damage')),
    vehicle_reg_no    TEXT NOT NULL,            -- e.g. 'AP05AB1234'
    vehicle_make      TEXT,
    vehicle_model     TEXT,
    vehicle_year      INT,
    vehicle_category  TEXT CHECK (vehicle_category IN ('Sedan', 'Sport', 'Utility')),
    start_date        DATE NOT NULL,
    end_date          DATE NOT NULL,
    sum_insured       NUMERIC(12, 2) NOT NULL,  -- insured declared value (IDV)
    deductible        NUMERIC(12, 2) NOT NULL DEFAULT 0,
    remaining_limit   NUMERIC(12, 2) NOT NULL,  -- reduced after each payment
    status            TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'expired', 'cancelled')),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX policies_customer_idx ON policies (customer_id);
CREATE INDEX policies_vehicle_idx  ON policies (vehicle_reg_no);

-- Policy wording split into clauses, for RAG (all-MiniLM-L6-v2 = 384 dimensions)
CREATE TABLE policy_chunks (
    id             SERIAL PRIMARY KEY,
    policy_type    TEXT NOT NULL,               -- which product wording this clause belongs to
    document_name  TEXT NOT NULL,
    section        TEXT,
    clause_no      TEXT,
    page           INT,
    text           TEXT NOT NULL,
    embedding      vector(384),
    tsv            tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX policy_chunks_embedding_idx ON policy_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX policy_chunks_tsv_idx       ON policy_chunks USING gin (tsv);

-- ---------------------------------------------------------------------------
-- Claims
-- ---------------------------------------------------------------------------
CREATE TABLE claims (
    id                 SERIAL PRIMARY KEY,
    claim_number       TEXT UNIQUE NOT NULL,    -- e.g. 'CLM-2026-000045'
    customer_id        INT NOT NULL REFERENCES users(id),
    policy_id          INT NOT NULL REFERENCES policies(id),
    accident_date      DATE NOT NULL,
    accident_location  TEXT,
    description        TEXT NOT NULL,
    claimed_amount     NUMERIC(12, 2) NOT NULL,
    -- Fraud model inputs collected on the claim form
    accident_area        TEXT CHECK (accident_area IN ('Urban', 'Rural')),
    fault                TEXT CHECK (fault IN ('Policy Holder', 'Third Party')),
    police_report_filed  BOOLEAN,
    witness_present      BOOLEAN,
    status             TEXT NOT NULL DEFAULT 'Submitted' CHECK (status IN (
                           'Submitted', 'Processing', 'Awaiting documents', 'Pending review',
                           'Escalated', 'Approved', 'Rejected', 'Payment initiated', 'Paid', 'Closed')),
    assigned_to        INT REFERENCES users(id), -- approver or manager reviewing it
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX claims_customer_idx ON claims (customer_id);
CREATE INDEX claims_policy_idx   ON claims (policy_id);
CREATE INDEX claims_status_idx   ON claims (status);

-- Uploaded files: the file lives in MinIO, this row stores its reference
CREATE TABLE claim_documents (
    id            SERIAL PRIMARY KEY,
    claim_id      INT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    doc_type      TEXT NOT NULL CHECK (doc_type IN (
                      'policy', 'vehicle_photo', 'repair_estimate', 'repair_invoice', 'accident_report', 'other')),
    file_name     TEXT NOT NULL,
    object_key    TEXT NOT NULL,                 -- MinIO object key
    content_type  TEXT,
    sha256        TEXT NOT NULL,                 -- same file uploaded twice = possible duplicate
    uploaded_by   INT REFERENCES users(id),
    uploaded_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX claim_documents_claim_idx  ON claim_documents (claim_id);
CREATE INDEX claim_documents_sha256_idx ON claim_documents (sha256);

-- ---------------------------------------------------------------------------
-- Agent results (one row per claim per step)
-- ---------------------------------------------------------------------------

-- Document Intelligence Agent: OCR + extracted fields per document
CREATE TABLE extracted_fields (
    id              SERIAL PRIMARY KEY,
    document_id     INT UNIQUE NOT NULL REFERENCES claim_documents(id) ON DELETE CASCADE,
    claim_id        INT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    fields          JSONB NOT NULL,               -- all extracted values
    invoice_number  TEXT,                         -- copied out for fast duplicate search
    vehicle_reg_no  TEXT,
    amount          NUMERIC(12, 2),
    confidence      REAL,
    missing_fields  JSONB,
    ocr_text        TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX extracted_fields_invoice_idx ON extracted_fields (invoice_number);
CREATE INDEX extracted_fields_vehicle_idx ON extracted_fields (vehicle_reg_no);

-- Policy Verification Agent
CREATE TABLE policy_checks (
    claim_id        INT PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    policy_active   BOOLEAN,
    covered         BOOLEAN,                      -- NULL = could not decide
    verdict         TEXT NOT NULL CHECK (verdict IN ('covered', 'not_covered', 'unclear')),
    exclusions      JSONB,
    deductible      NUMERIC(12, 2),
    coverage_limit  NUMERIC(12, 2),
    evidence        JSONB,                        -- clauses with source references
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Previous-claim and duplicate verification
CREATE TABLE duplicate_checks (
    claim_id               INT PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    is_clear               BOOLEAN NOT NULL,
    previous_claims_count  INT NOT NULL DEFAULT 0,
    matches                JSONB,                 -- matching invoices / documents / claims
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Fraud Detection Agent (XGBoost)
CREATE TABLE fraud_scores (
    claim_id       INT PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    score          REAL NOT NULL CHECK (score BETWEEN 0 AND 1),
    risk_level     TEXT NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High')),
    indicators     JSONB,                         -- reasons, e.g. from SHAP
    model_version  TEXT NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Claims Intelligence Agent (fine-tuned Qwen2.5-1.5B)
CREATE TABLE claim_summaries (
    claim_id          INT PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    summary           JSONB NOT NULL,             -- structured output: summary, missing info, discrepancies, reviewer notes
    model             TEXT NOT NULL,              -- e.g. 'qwen2.5-1.5b-qlora-q4_k_m'
    structure_valid   BOOLEAN NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- Decisions, reviews and payments
-- ---------------------------------------------------------------------------

-- Every decision: from the deterministic engine or from a human reviewer
CREATE TABLE decisions (
    id              SERIAL PRIMARY KEY,
    claim_id        INT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    decided_by      TEXT NOT NULL CHECK (decided_by IN ('decision_engine', 'approver', 'manager')),
    user_id         INT REFERENCES users(id),     -- NULL when decided_by = decision_engine
    outcome         TEXT NOT NULL CHECK (outcome IN (
                        'auto_approved', 'human_review', 'approved', 'rejected',
                        'more_info_requested', 'escalated')),
    rule_checks     JSONB,                        -- each engine rule and whether it passed
    approved_loss   NUMERIC(12, 2),
    reason          TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX decisions_claim_idx ON decisions (claim_id);

-- Simulated payments (no real money)
CREATE TABLE payments (
    id                  SERIAL PRIMARY KEY,
    claim_id            INT NOT NULL REFERENCES claims(id),
    idempotency_key     TEXT UNIQUE NOT NULL,     -- same key twice = same payment, never a second one
    approved_loss       NUMERIC(12, 2) NOT NULL,
    deductible_applied  NUMERIC(12, 2) NOT NULL,
    amount              NUMERIC(12, 2) NOT NULL CHECK (amount >= 0),
    status              TEXT NOT NULL DEFAULT 'initiated' CHECK (status IN ('initiated', 'completed', 'failed')),
    transaction_ref     TEXT UNIQUE,              -- simulated reference, e.g. 'SIMTXN-...'
    approved_by         INT REFERENCES users(id),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- At most one active or completed payment per claim
CREATE UNIQUE INDEX payments_one_per_claim_idx ON payments (claim_id) WHERE status IN ('initiated', 'completed');

-- Customer notifications
CREATE TABLE notifications (
    id          SERIAL PRIMARY KEY,
    user_id     INT NOT NULL REFERENCES users(id),
    claim_id    INT REFERENCES claims(id) ON DELETE CASCADE,
    message     TEXT NOT NULL,
    is_read     BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Audit trail: every important action
CREATE TABLE audit_logs (
    id           SERIAL PRIMARY KEY,
    actor        TEXT NOT NULL,                   -- user email, 'system', or agent name
    user_id      INT REFERENCES users(id),
    action       TEXT NOT NULL,                   -- e.g. 'claim_submitted', 'fraud_scored', 'payment_completed'
    entity_type  TEXT NOT NULL,                   -- e.g. 'claim', 'document', 'payment'
    entity_id    INT,
    details      JSONB,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX audit_logs_entity_idx ON audit_logs (entity_type, entity_id);

-- ---------------------------------------------------------------------------
-- Demo users (password for all: Demo@1234) - for local development only
-- ---------------------------------------------------------------------------
INSERT INTO users (full_name, email, password_hash, role, approval_limit) VALUES
    ('Demo Customer', 'customer@example.com', crypt('Demo@1234', gen_salt('bf')), 'customer', NULL),
    ('Demo Approver', 'approver@example.com', crypt('Demo@1234', gen_salt('bf')), 'approver', 100000),
    ('Demo Manager',  'manager@example.com',  crypt('Demo@1234', gen_salt('bf')), 'manager',  1000000),
    ('Demo Admin',    'admin@example.com',    crypt('Demo@1234', gen_salt('bf')), 'admin',    NULL);
