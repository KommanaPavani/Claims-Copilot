# Health Insurance Claims Copilot

An AI copilot that helps Indian health insurance claim adjusters process reimbursement claims: it reads hospital bills, checks coverage against policy clauses with citations, flags fraud, and keeps every claim within its settlement deadline (SLA).

**Stack:** React · FastAPI · LangGraph · MCP · PostgreSQL + pgvector · XGBoost · Gemini / Groq · QLoRA fine-tuned small LLM · Docker · Azure VM

## Folder structure

```
backend/      FastAPI app, LangGraph workflow, MCP server, fraud model
frontend/     React app (create on day 1 with: npm create vite@latest . -- --template react-ts)
db/           Database schema (runs automatically on first start)
data/         Policy PDFs and sample bill formats (no real patient data)
scripts/      Helper scripts (API key test, data generator, seed script)
notebooks/    Fraud model training and QLoRA fine-tuning notebooks
```

## First-time setup

1. Copy `.env.example` to `.env` and fill in your keys.
2. Check the keys: `pip install google-genai groq python-dotenv` then `python scripts/test_keys.py`
3. Start the database: `docker compose up -d db`
4. Start the backend:
   ```
   cd backend
   python -m venv .venv
   .venv\Scripts\activate        (Windows)   |   source .venv/bin/activate   (Mac/Linux)
   pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```
5. Open http://localhost:8000/health — you should see `"database": "ok"` and `"pgvector": true`.

## Team rules

- Never commit `.env` or real keys.
- Add every package to `requirements.txt` / `package.json` as soon as you install it.
- No hard-coded paths or `localhost` in code: read them from `.env`.
- Python 3.11 everywhere.
- Work on a branch, open a pull request, get one review before merging.
