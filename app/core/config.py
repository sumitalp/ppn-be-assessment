from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DB_USER: str = Field(validation_alias="POSTGRES_USER", default="postgres")
    DB_PASSWORD: str = Field(validation_alias="POSTGRES_PASSWORD", default="postgres")
    # DB_HOST: str = Field(validation_alias="POSTGRES_HOST", default="db")
    DB_HOST: str = Field(validation_alias="POSTGRES_HOST", default="localhost")
    DB_PORT: int = Field(validation_alias="POSTGRES_PORT", default="5432")
    DB_NAME: str = Field(validation_alias="POSTGRES_DB", default="arxiv_db")

    # Ollama Settings
    OLLAMA_BASE_URL: str
    EMBEDDING_MODEL: str
    LLM_MODEL: str

    # Logging
    LOG_LEVEL: str = Field(default="INFO")

    # RAG tuning (Q16 remediation — see INTERVIEW_QUESTIONS.md). Every value is
    # safe by default: the legacy behavior unless explicitly overridden.
    RAG_DISTANCE_THRESHOLD: float = Field(
        default=0.6,
        ge=0.0,
        le=2.0,
        description="Cosine-distance cutoff (1 - similarity).",
    )
    RAG_TEMPERATURE: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="LLM sampling temperature for grounded answers.",
    )
    RAG_MAX_CONTEXT_CHARS: int = Field(
        default=12000,
        ge=1000,
        description="Hard character budget (~4 chars/token) on the context "
        "sent to the LLM.",
    )
    RAG_QUERY_VARIANTS: int = Field(
        default=1,
        ge=1,
        le=5,
        description="Search variants per question (1 = single-shot retrieval).",
    )
    RAG_RERANK_ENABLED: bool = Field(
        default=False,
        description="Enable listwise LLM reranking of over-fetched candidates.",
    )
    RAG_OVERFETCH_FACTOR: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Candidate multiplier for reranking (top_k x factor, "
        "capped at 50).",
    )

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    @property
    def DATABASE_URL(self) -> str:
        return f"postgresql+asyncpg://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"


settings = Settings()
