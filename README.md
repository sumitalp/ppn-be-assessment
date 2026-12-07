# arXiv Data Ingestion, Analytics & RAG Pipeline

An end-to-end asynchronous Python pipeline built with **FastAPI**, **SQLAlchemy 2.0**, **Alembic**, **asyncpg**, **defusedxml**, **Ollama**, and **Click** to fetch, parse, embed, persist, analyze, and query arXiv research papers using a **PostgreSQL (pgvector)** database.

---

## Architecture Overview

```text
                                  +-----------------------+
                                  |   arXiv Atom API      |
                                  +-----------+-----------+
                                              |
                                              v (HTTP / defusedxml)
+-----------------------+         +-----------+-----------+
|   Ollama Service      | <-----> |   Ingestion CLI       |
|                       | (Embed) +-----------+-----------+
| - nomic-embed-text    |                     |
| - qwen3.5:4b          |                     v (SQLAlchemy / asyncpg)
+-----------+-----------+         +-----------+-----------+
            |                     | PostgreSQL (pgvector) |
            | (Generate RAG)      +-----------+-----------+
            |                                 ^
            v                                 | (SQL Aggregations / Similarity)
+-----------+---------------------------------+-----------+
|              FastAPI Web Application                    |
| - GET  /api/v1/analytics                  |
| - POST /api/v1/ask                                             |
+---------------------------------------------------------+
```

---

## Features

- **Robust Ingestion Pipeline**: Fetching via curl_cffi (impersonating browser signatures to bypass 406 Not Acceptable blocks) with rate-limiting, exponential backoff, and secure parsing using defusedxml.
- **Combined Ingestion & Embedding**: Single-stage workflow that fetches arXiv papers, generates 768-dimensional vector embeddings via Ollama (nomic-embed-text), and performs bulk upserts into PostgreSQL.
- **Grounded RAG Pipeline (/api/v1/ask)**: cosine similarity vector search over pgvector embeddings (with optional category/year pre-filtering, LLM query expansion, and listwise reranking — all config-gated) packed under a character budget, passed into a local LLM (qwen3.5:4b) to generate grounded, citation-backed responses. Generated citations are post-verified against the retrieved set; hallucinated IDs are stripped and reported (`citations_valid` / `invalid_citations`).
- **Aggregated Analytics API**: PostgreSQL-native SQL analytical aggregations exposed via FastAPI endpoints for real-time visualization.
- **Dockerized Infrastructure**: Complete multi-service setup (db, ollama, api, ingestion) with automated startup checks, health dependency handling, and model provisioning.

---

## Project Structure

```text
ppln-be-assessment/
├── alembic/                 # Database schema migrations
├── app/
│   ├── core/
│   │   ├── config.py        # Pydantic Settings & environment config
│   │   └── db.py            # Async SQLAlchemy engine & session factory
│   ├── domain/
│   │   ├── interfaces.py    # Abstractions & protocols
│   │   └── models.py        # SQLAlchemy ORM models (Paper, Vector Vector(768))
│   ├── ingestion/
│   │   ├── arxiv_fetcher.py # Rate-limited fetcher (curl_cffi + exponential backoff)
│   │   └── arxiv_parser.py  # Secure Atom XML parser (defusedxml)
│   ├── repositories/        # Database repository layer (vector search & aggregations)
│   ├── schemas/             # Pydantic DTOs for request/response payloads
│   ├── services/
│   │   ├── citations.py     # Post-generation citation extraction & verification
│   │   ├── embedding.py     # Local Ollama vector generation service
│   │   ├── rag_service.py   # Grounded RAG QA logic (retrieval, budgeting, rerank)
│   │   └── retrieval_eval.py # Golden-set retrieval metrics (recall@k, MRR)
│   ├── cli.py               # Click CLI entrypoint for combined ingestion
│   └── main.py              # FastAPI application server entrypoint
├── scripts/
│   └── init-ollama.sh       # Ollama initialization and model pulling script
├── .dockerignore
├── .env
├── .env.example             # Example environment variables template
├── Dockerfile               # Multi-stage Docker build
└── docker-compose.yml       # Container orchestration

```

## Prerequisites
Ensure you have the following installed on your host machine:
- Docker and Docker Compose
- Python 3.11+ (for host-based development)

## Getting Started
1. Environment Configuration
Clone the repository and prepare your environment file:
```bash
cp .env.example .env
```

Ensure your .env contains the required configuration defaults:
```bash
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_HOST=db
POSTGRES_PORT=5432
POSTGRES_DB=arxiv_db

OLLAMA_BASE_URL=http://ollama:11434/v1
EMBEDDING_MODEL=nomic-embed-text
LLM_MODEL=qwen3.5:4b

# Logging verbosity for the API and the ingestion CLI
LOG_LEVEL=INFO

# --- RAG tuning (optional; these defaults match the legacy behaviour) ---
# Cosine-distance ceiling for retrieval candidates
RAG_DISTANCE_THRESHOLD=0.6
# LLM sampling temperature for grounded answers
RAG_TEMPERATURE=0.1
# Max characters of retrieved context packed into the prompt (qwen3.5:4b has a small window)
RAG_MAX_CONTEXT_CHARS=12000
# Number of query variants per question (1 = single-shot, no LLM expansion)
RAG_QUERY_VARIANTS=1
# LLM listwise reranking of over-fetched candidates
RAG_RERANK_ENABLED=false
# Over-fetch multiplier before reranking (candidates capped at 50)
RAG_OVERFETCH_FACTOR=3
```

2. Launch Services with Docker Compose
Start all containerized services (db, ollama, api, ingestion):

```bash 
docker compose up --build -d
```

OR
```bash
make up
```

During initialization:
  - db provisions PostgreSQL with the pgvector extension.
  - ollama starts and runs scripts/init-ollama.sh to pull nomic-embed-text and qwen3.5:4b.
  - ingestion waits for db and ollama readiness, runs Alembic migrations (alembic upgrade head), and executes the pipeline.
  - api starts the FastAPI server on port 8000.

Monitor service logs to confirm initialization:
```bash
docker compose logs -f
```

OR
```bash
make logs
```

## Manual Ingestion CLI Execution
To run custom ingestion batches manually via Docker or host CLI:

```bash
docker compose run --rm ingestion python -m app.cli fetch --query "cat:cs.AI OR cat:cs.LG" --start 0 --max-results 50 --total 200
```

OR
```bash
make ingest QUERY=cat:cs.AI START=0 MAX_RESULTS=100 TOTAL=2000
```

## CLI Options:

| Option | Default Value | Description |
| :---     | :---    | :---    |
| --query     | cat:cs.AI OR cat:cs.LG OR cat:cs.CL   | arXiv API search query expression    |
| --start     | 0     | Offset pagination index     |
| --max-results | 100 | Number of papers to fetch per request batch |
| --total | 1000 | Target total number of papers to ingest |


## API Reference
Once running, interactive API documentation is accessible at http://localhost:8000/docs.
1. Analytics & Visualizations
  - Endpoint: GET /api/v1/analytics
  - Query Params: top_n (integer, default=10, min=1, max=100)
  - Description: Returns database-level aggregations (top categories, publications over time, author statistics) directly computed in PostgreSQL. 
  ```bash
  curl -X GET "http://localhost:8000/api/v1/visualization/analytics?top_n=5"
  ```
  Example Response:
```json
{
  "papers_by_category_over_time": [
    { "category": "cs.AI", "year": 2024, "paper_count": 420 },
    { "category": "cs.LG", "year": 2024, "paper_count": 310 }
  ],
  "top_categories": [
    { "category": "cs.AI", "paper_count": 1250 },
    { "category": "cs.LG", "paper_count": 980 }
  ],
  "top_authors": [
    { "author_id": 14, "author_name": "Yoshua Bengio", "paper_count": 45 }
  ],
  "avg_authors_per_paper": 3.42
}
```

2. RAG Natural Language Query
  - Endpoint: POST /api/v1/ask
  - Payload: `{"question": "string", "top_k": 5, "category": "cs.AI" (optional, ≤ 50 chars), "year": 2024 (optional, 1991–2100)}`
  - Description: Executes vector similarity retrieval against pgvector embeddings (optionally pre-filtered by primary category and publication year) and constructs a grounded response using local LLM inference. Inline `[arXiv ID]` citations in the answer are verified against the retrieved papers; any citation that was not grounded in context is removed from the answer and reported in `invalid_citations` with `citations_valid: false`.
  ```bash
  curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What advances have been made in attention mechanisms?",
    "top_k": 3,
    "category": "cs.CL",
    "year": 2024
  }'
  ```

## Testing
The test suite is fully mocked (no PostgreSQL / Ollama / arXiv connectivity required) and always runs inside Docker via the Makefile:

```bash
make test        # build the test image and run the whole suite in a container
make coverage    # same, with a line-by-line coverage report
make audit       # security-scan requirements.txt with pip-audit (in Docker)
make help        # list all available commands
```

What is covered:
- **Parser**: field mapping, skipping rules, deduplication, text sanitization, XXE protection (defusedxml).
- **Fetcher**: request parameters, chrome impersonation, throttling, 429 exponential backoff.
- **Embedding / RAG services**: prompt construction, retrieval parameters, relevance scoring, fallbacks, error propagation.
- **Schemas**: request validation bounds (question length, `top_k`, `top_n`, `category`/`year` filters).
- **CLI**: batch pagination math, early stop, embedding wiring, engine disposal, wipe confirmation, `evaluate-retrieval` reporting and exit codes.
- **API**: endpoint contracts (`/api/v1/analytics`, `/api/v1/ask`), validation errors (422), service errors (503/500).
- **Citations & retrieval eval**: arXiv-ID extraction, normalization, verification/stripping; recall@k / precision@k / MRR math and quality floors.

### Retrieval-quality evaluation (golden set)

RAG quality is measured, not assumed. `tests/eval/golden_set.json` holds labeled questions (`question` + `relevant_arxiv_ids`); curate it for your ingested corpus. Two ways to run it:

```bash
make eval                                      # against your running, ingested stack
RUN_LIVE_EVAL=1 python -m pytest tests/eval -v # same floors, as pytest tests
```

`make eval` (and the CLI it wraps) exits non-zero when mean recall@k < 0.5 or MRR < 0.3, so it can gate CI. The live pytest tests are marked `live_eval` (registered in `pytest.ini`) and skipped by default, keeping `make test` hermetic.

## Maintenance & Troubleshooting
- **Database Connection Retries**: The ingestion service incorporates retry mechanisms with exponential backoff to handle PostgreSQL and Ollama startup delays smoothly.
- **Rate Limit (HTTP 429)**: RateLimitedArxivFetcher automatically backs off when arXiv throttles connections. If heavily throttled, increase the delay_seconds parameter or wait a few minutes before re-running ingestion.
- **Model Storage**: Ollama models are cached in the persistent Docker volume ollama_data to prevent re-downloading on container restarts.
- **Changing the embedding model / prefixes**: nomic-embed-text is an asymmetric model — queries are prefixed `search_query:` and documents `search_document:` (see `EmbeddingService.generate_embedding(kind=...)`). If you change the model or the prefix scheme, re-embed the corpus (`make wipe && make ingest`); mixing vector spaces silently degrades retrieval quality.
