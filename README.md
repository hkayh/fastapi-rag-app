# fastapi-rag-app

FastAPI-based RAG (Retrieval-Augmented Generation) API for document ingestion and grounded question answering. Built with Python 3.14+, FastAPI, SQLAlchemy, and uv.

## Architecture / Layout

```text
fastapi-rag-app/
├── pyproject.toml          # uv project config (package: rag-app)
├── src/
│   └── rag_app/
│       ├── __init__.py
│       ├── logger.py       # Centralized logging configuration and logger helper
│       ├── main.py         # FastAPI app factory, lifespan, logging middleware, CORS, uvicorn entry point
│       ├── api/
│       │   ├── auth.py     # API-key authentication dependency
│       │   ├── deps.py     # DB session, LLM client, service dependencies
│       │   └── v1/
│       │       ├── routes/
│       │       │   ├── chat.py       # POST /chat
│       │       │   ├── document.py   # POST /documents, GET /documents/{id}, POST /documents/{id}/chat
│       │       │   └── file.py       # POST /files/upload
│       ├── core/
│       │   ├── config.py   # pydantic-settings (API_KEY, CORS_ORIGINS, OPENAI_*)
│       │   ├── database.py # SQLAlchemy engine, Base, get_db
│       │   ├── errors.py   # LLM domain exceptions
│       │   └── llm.py      # OpenAI SDK wrapper (LLMClient)
│       ├── models/
│       │   └── document.py # SQLAlchemy Document model
│       ├── schemas/
│       │   ├── chat.py     # ChatRequest, ChatResponse, DocumentChatRequest, DocumentChatResponse
│       │   └── document.py # DocumentCreate, DocumentResponse
│       └── services/
│           ├── chat.py           # ChatService
│           ├── document.py       # create_document
│           ├── document_chat.py  # DocumentChatService (RAG-lite)
│           └── text_extractor.py # TextExtractorService (txt/md/pdf)
├── .env.example            # Environment variable template (no secrets)
├── .env                    # Local secrets (gitignored, not committed)
├── .gitignore
├── uv.lock
└── README.md
```

## Setup with uv

```bash
# Clone the repository
git clone <repository-url>
cd fastapi-rag-app

# Create virtual environment and install dependencies
uv sync

# Activate the virtual environment
source .venv/bin/activate

# Copy environment template and fill in values
cp .env.example .env
# Edit .env with your API keys and settings

# Run the application
uv run rag-app
```

## Environment Variables

Copy `.env.example` to `.env` and set the following:

| Variable | Required | Description |
|----------|----------|-------------|
| `ENVIRONMENT` | No | `development`, `test`, or `production` (default: `development`). Production requires `API_KEY`. |
| `API_KEY` | Optional (required in production) | Secret key protecting all API endpoints. Send via `Authorization: Bearer <key>` or `X-API-Key` header. |
| `CORS_ORIGINS` | Optional | JSON array of allowed CORS origins, e.g. `["https://my-app.example.com"]`. `[]` blocks all cross-origin requests. |
| `OPENAI_API_KEY` | Optional | LLM provider API key. Defaults to `None`; required only for LLM-backed paths (`/chat`, document chat, file upload). |
| `BASE_URL` | Yes | LLM provider base URL (e.g., OpenRouter, OpenAI). Legacy lowercase `base_url` is also accepted. |
| `OPENAI_MODEL` | No | Model identifier (default: `openrouter/free`). |
| `OPENAI_TIMEOUT_SECONDS` | No | Request timeout in seconds (default: `30`). |
| `MODEL_CONTEXT_WINDOW_TOKENS` | No | Model context window in tokens used to bound stored documents and document-chat prompts (default: `128000`). Content that cannot fit is rejected with `422`. The window must leave room for document content after fixed prompt overhead; values too small to store any document are rejected at startup. |
| `LOG_LEVEL` | No | Application log level (default: `INFO`). |
| `DATABASE_URL` | No | SQLAlchemy database URL; defaults to the absolute SQLite path `<repo-root>/documents.db`. See upgrade note below. |
| `HOST` / `PORT` | No | Uvicorn bind address (defaults: `0.0.0.0` / `8000`). |

**Upgrading from earlier versions:** The default SQLite database moved from `sqlite:///./documents.db` (relative to the working directory) to `sqlite:///<repo-root>/documents.db`. Existing data is not deleted. If the app starts from another directory containing a legacy `documents.db`, startup logs a warning with both paths. To keep using the old database, set `DATABASE_URL` to its absolute path (for example `sqlite:////srv/app/documents.db`), or move the file to the new location.

**No secrets or `.env` files are committed to this repository.** `.env` is listed in `.gitignore`.

## Usage / API Endpoints

All endpoints require authentication when `API_KEY` is set.

### Authentication

```
Authorization: Bearer <API_KEY>
# or
X-API-Key: <API_KEY>
```

All routes are prefixed with `/api/v1`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/files/upload` | Upload a `.txt`, `.md`, or `.pdf` file (max 5 MB). Extracts text and stores as a document. |
| `POST` | `/documents` | Register a new document with title and content. |
| `GET` | `/documents/{document_id}` | Retrieve a document by ID. `document_id` must be a positive integer within the signed 64-bit range; otherwise `422`. |
| `POST` | `/documents/{document_id}/chat` | Ask a question strictly grounded in the document's content (RAG-lite). `document_id` must be a positive integer within the signed 64-bit range; otherwise `422`. |
| `POST` | `/chat` | Send a free-form message to the LLM. |

## Key Flows

- **Ingestion:** File upload → text extraction (txt/md/pdf) → persisted to SQLite via SQLAlchemy.
- **Retrieval/Gate:** Document chat fetches the stored document, wraps content in `<context>` tags to constrain the LLM, and returns a grounded answer with token usage.
- **Query endpoint:** `/documents/{document_id}/chat` accepts a question and returns a strict, document-grounded response.

## Limitations & Next Steps

- Prompt injection mitigation uses XML `<context>` tagging as defense-in-depth; not a sole security boundary.
- No user management or role-based access control; a single API key secures all endpoints.
- CORS is disabled by default; configure `CORS_ORIGINS` in `.env` for browser-based frontends.
- **Known response-shape defects:** `POST /documents` returns `DocumentResponse` without `content` (service omits it, though the schema requires it — HTTP 500), and `DocumentChatResponse.question` is always `None` (the asked question is not echoed back).

## License
All rights reserved. This repository is published for portfolio and viewing purposes only; commercial use or redistribution without permission is not allowed.
