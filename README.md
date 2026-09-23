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
| - POST /ask                                             |
+---------------------------------------------------------+
```

---

## Features

- **Async Fetching & Parsing**: Parallelized HTTP fetching (httpx) coupled with secure XML parsing via defusedxml to protect against XXE and DoS vectors.
- **Combined Ingestion & Embedding**: Seamless CLI workflow that fetches, parses, vectorizes abstracts using local Ollama (nomic-embed-text), and performs bulk upserts (ON CONFLICT DO UPDATE) into PostgreSQL.
- **Grounded RAG Pipeline (/ask)**: Cosine similarity vector search over pgvector embeddings passed into a local LLM (qwen3.5:4b) to produce citation-backed, grounded responses. Honest fallback handling when no relevant context matches the query threshold.
- **Aggregated Visualization API**: Real-time analytical aggregations computed directly in PostgreSQL (no raw source recomputation) exposed via RESTful FastAPI endpoints.
- **Dockerized Infrastructure**: Fully containerized setup featuring PostgreSQL with pgvector and a auto-provisioning Ollama service.

---

## Project Structure

```text
.
├── app/
│   ├── cli.py          # Click command-line entrypoint
│   ├── core/           # config.py, db.py - Environment and database configuration
│   ├── domain/         # models.py, interface.py - Pydantic and Protocols 
│   ├── ingestion/      # arxiv_fetcher.py, arxiv_parser.py - Ingestion services
│   ├── repositories/   # arxiv_repository.py  - Repositories
│   └── schemas/        # All DTO's relies here
├── docker-compose.yml  # Docker setup for PostgreSQL with pgvector extension
├── requirements.txt    # Python dependencies
└── README.md
```

## Prerequisites
Ensure you have the following installed on your host machine:
Python 3.11+
Docker & Docker Compose
pip and virtualenv

## Getting Started
1. Clone the Repository
git clone <your-repository-url>
cd <repository-directory>

2. Set Up Python Virtual Environment

- Create virtual environment
```bash 
python -m venv venv
```

- Activate virtual environment
- On Linux/macOS:
```bash
source venv/bin/activate
```
- On Windows:
```bash
venv\Scripts\activate
```

- Install dependencies
```bash
pip install -r requirements.txt
```

3. Start PostgreSQL Database
Launch the pgvector container in detached mode:
```bash
docker compose up -d db
```

To verify the database container is running and healthy:
```bash 
docker ps
```

## Database Migrations (Alembic)
Database schemas are managed using Alembic. Run migrations to set up the database tables and pgvector extension before executing ingestion jobs.

### Apply Migrations (First-Time Setup)
To upgrade your database to the latest schema version:
```bash
alembic upgrade head
```

### Creating New Migrations
If you make modifications to SQLAlchemy models inside app/domain/models.py, generate a new migration revision:
```bash
alembic revision --autogenerate -m "describe_your_changes"
```

### Rollback Migrations
To revert the last applied migration step:
```bash
alembic downgrade -1
```

## Usage
Run the ingestion CLI directly from your host environment:
Fetch and Ingest Papers
```bash
python -m app.cli fetch --start 0 --max-results 100 --total 1000
```

## CLI Options:

| Option | Default Value | Description |
| :---     | :---    | :---    |
| --query     | cat:cs.AI OR cat:cs.LG OR cat:cs.CL   | arXiv API search query expression    |
| --start     | 0     | Offset pagination index     |
| --max-results | 100 | Number of papers to fetch per request batch |
| --total | 1000 | Target total number of papers to ingest |


### Examples
Fetch 50 Computer Vision papers:
```bash
python -m app.cli fetch --query "cat:cs.CV" --start 0 --max-results 25 --total 50
```

## Environment Variables
Override database defaults by setting environment variables in your shell or .env file:

| Variable |	Default (Host Run) |	Description |
| :-- | :-- | :-- |
| POSTGRES_USER	| postgres	| Database user |
|POSTGRES_PASSWORD|	postgres|	Database password|
|POSTGRES_HOST|	127.0.0.1|	Database host|
|POSTGRES_PORT|	5432|	Database port|
|POSTGRES_DB|	arxiv_db|	Target database name|


### Example:
```bash 
POSTGRES_HOST=127.0.0.1 POSTGRES_PORT=5432 python -m app.cli fetch --total 100
```

## Launch Visualization API
Start the FastAPI server locally using uvicorn:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Interactive API Documentation (Swagger UI): Access http://127.0.0.1:8000/docs
- Analytics Endpoint: GET /api/v1/analytics

### Example Analytics Request:
```bash
curl -X GET "[http://127.0.0.1:8000/api/v1/analytics?top_n=5](http://127.0.0.1:8000/api/v1/analytics?top_n=5)"
```

### Example Response:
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