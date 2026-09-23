# =========================================================
# Stage 1: Dependency Builder Stage
# =========================================================
FROM python:3.11-slim AS builder

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=off \
    PIP_DISABLE_PIP_VERSION_CHECK=on

WORKDIR /app

# Install build dependencies (needed for compiling libraries if wheel is missing)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install dependencies into a separate virtual environment folder
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir -r requirements.txt


# =========================================================
# Stage 2: Runtime Base Stage (Shared lightweight runtime)
# =========================================================
FROM python:3.11-slim AS runtime-base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Copy virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv

# Install minimal runtime libraries required by asyncpg/libpq
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Non-root security user
RUN groupadd -g 999 appuser && \
    useradd -r -u 999 -g appuser appuser

COPY . .

RUN chown -R appuser:appuser /app
USER appuser


# =========================================================
# Stage 3: Ingestion CLI Target Stage
# =========================================================
FROM runtime-base AS ingestion

# Standard JSON array form for ENTRYPOINT to correctly forward CLI arguments
# ENTRYPOINT ["python", "-u", "-m", "app.cli"]
CMD ["sh", "-c", "until nc -z db 5432; do echo 'Waiting for Postgres...'; sleep 2; done; alembic upgrade head && python -m app.cli fetch --start 0 --max-results 50 --total 1000"]


# =========================================================
# Stage 4: FastAPI Service Target Stage
# =========================================================
FROM runtime-base AS api

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
