"""
Starter FastAPI app for the Insurance Claims Intelligence and Fraud Detection Copilot.

Run from the backend/ folder:
    uvicorn app.main:app --reload
Then open http://localhost:8000/health and http://localhost:8000/docs
"""

import os

import psycopg
import redis
from dotenv import load_dotenv
from fastapi import FastAPI
from minio import Minio

load_dotenv()  # reads .env from the current folder or a parent folder

DATABASE_URL = os.getenv("DATABASE_URL")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "claim-documents")

app = FastAPI(title="Insurance Claims Intelligence and Fraud Detection Copilot")


def minio_client() -> Minio:
    return Minio(
        MINIO_ENDPOINT,
        access_key=os.getenv("MINIO_ROOT_USER"),
        secret_key=os.getenv("MINIO_ROOT_PASSWORD"),
        secure=os.getenv("MINIO_SECURE", "false").lower() == "true",
    )


@app.on_event("startup")
def ensure_bucket():
    """Create the documents bucket on first start, if MinIO is reachable."""
    try:
        client = minio_client()
        if not client.bucket_exists(MINIO_BUCKET):
            client.make_bucket(MINIO_BUCKET)
    except Exception as e:  # the /health page will show the error
        print(f"MinIO not ready: {e}")


@app.get("/")
def root():
    return {"app": "Claims Copilot API", "health": "/health", "docs": "/docs"}


@app.get("/health")
def health():
    """Checks the API and every service it depends on."""
    result = {"api": "ok"}

    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
            tables = conn.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public'"
            ).fetchone()[0]
            has_vector = conn.execute(
                "SELECT count(*) FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()[0]
            users = conn.execute("SELECT count(*) FROM users").fetchone()[0]
        result["database"] = {"status": "ok", "tables": tables, "pgvector": bool(has_vector), "users": users}
    except Exception as e:
        result["database"] = {"status": "error", "detail": str(e)}

    try:
        redis.Redis.from_url(REDIS_URL, socket_connect_timeout=3).ping()
        result["redis"] = {"status": "ok"}
    except Exception as e:
        result["redis"] = {"status": "error", "detail": str(e)}

    try:
        exists = minio_client().bucket_exists(MINIO_BUCKET)
        result["minio"] = {"status": "ok", "bucket": MINIO_BUCKET, "bucket_exists": exists}
    except Exception as e:
        result["minio"] = {"status": "error", "detail": str(e)}

    return result
