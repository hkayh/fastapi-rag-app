# Project Rules — fastapi-rag-app

## Stack & Layout
- Python 3.14, FastAPI, `uv`, `src`-layout (`src/rag_app/`), `tests/`.
- Package management: Use `uv add` / `uv run`. Never use `pip` or create `requirements.txt`.
- Layer boundaries: Keep routes (HTTP/validation/DI), services (business logic), persistence (DB/sessions), and external adapters (LLM/RAG clients) separated inside `src/rag_app/`.

## Verification Gates
Run these before concluding any code change:
- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run mypy src/rag_app tests`
- `uv run pytest -q --cov=src/rag_app --cov-branch`

## Project Conventions
- Async safety: Do not run blocking I/O or sync SDK calls directly inside `async def` routes or dependencies.
- Tests: Use `TestClient` and scoped `app.dependency_overrides` with guaranteed cleanup (`clear()` / restore in fixture teardown) so state never leaks between tests.
- Docs & README: Update `README.md` only when public behavior changes (endpoints, env vars, setup/run/test commands, or layout); otherwise note `README: no update required`.

## Off-Limits / Ignore
- Treat everything in `.gitignore` (e.g., `.env`, `.coverage`) as off-limits to read, modify, or stage.
- Do not modify `.github/workflows/` or `pyproject.toml` dependencies/version unless explicitly requested.