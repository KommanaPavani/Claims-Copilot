"""
Starter FastAPI app.

Run from the backend/ folder:
    uvicorn app.main:app --reload
Then open http://localhost:8000/health and http://localhost:8000/docs
"""

import os

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()  # reads .env from the current folder or a parent folder

DATABASE_URL = os.getenv("DATABASE_URL")

app = FastAPI(title="Health Insurance Claims Copilot")


@app.get("/health")
def health():
    """Checks that the API is up and can reach the database."""
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
            tables = conn.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public'"
            ).fetchone()[0]
            has_vector = conn.execute(
                "SELECT count(*) FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()[0]
        return {"api": "ok", "database": "ok", "tables": tables, "pgvector": bool(has_vector)}
    except Exception as e:
        return {"api": "ok", "database": "error", "detail": str(e)}
