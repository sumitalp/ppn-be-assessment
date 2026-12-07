"""Unit tests for app.core.config.Settings."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


class TestDatabaseUrl:
    def test_composed_from_all_components(self):
        s = Settings(
            _env_file=None,
            POSTGRES_USER="user",
            POSTGRES_PASSWORD="pass",
            POSTGRES_HOST="dbhost",
            POSTGRES_PORT=6543,
            POSTGRES_DB="dbname",
        )
        assert s.DATABASE_URL == "postgresql+asyncpg://user:pass@dbhost:6543/dbname"

    def test_env_vars_take_precedence(self, monkeypatch):
        monkeypatch.setenv("POSTGRES_HOST", "override-host")
        s = Settings(_env_file=None)
        assert s.DB_HOST == "override-host"


class TestRequiredOllamaSettings:
    def test_missing_required_fields_raise_validation_error(self, monkeypatch):
        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
        monkeypatch.delenv("LLM_MODEL", raising=False)

        with pytest.raises(ValidationError):
            Settings(_env_file=None)

    def test_ollama_fields_are_loaded_from_environment(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434/v1")
        monkeypatch.setenv("EMBEDDING_MODEL", "nomic-embed-text")
        monkeypatch.setenv("LLM_MODEL", "qwen3.5:4b")

        s = Settings(_env_file=None)
        assert s.OLLAMA_BASE_URL == "http://ollama:11434/v1"
        assert s.LLM_MODEL == "qwen3.5:4b"


class TestLogLevel:
    def test_defaults_to_info(self):
        s = Settings(
            _env_file=None,
            OLLAMA_BASE_URL="http://ollama:11434/v1",
            EMBEDDING_MODEL="nomic-embed-text",
            LLM_MODEL="qwen3.5:4b",
        )
        assert s.LOG_LEVEL == "INFO"

    def test_is_configurable_from_environment(self, monkeypatch):
        monkeypatch.setenv("LOG_LEVEL", "debug")

        s = Settings(_env_file=None)

        assert s.LOG_LEVEL == "debug"


class TestRagTuningSettings:
    """Q16 remediation: every knob is safe-by-default and bounded."""

    def _settings(self, **overrides):
        return Settings(
            _env_file=None,
            OLLAMA_BASE_URL="http://ollama:11434/v1",
            EMBEDDING_MODEL="nomic-embed-text",
            LLM_MODEL="qwen3.5:4b",
            **overrides,
        )

    def test_defaults_reproduce_legacy_behaviour(self):
        s = self._settings()

        assert s.RAG_DISTANCE_THRESHOLD == 0.6
        assert s.RAG_TEMPERATURE == 0.1
        assert s.RAG_MAX_CONTEXT_CHARS == 12000
        assert s.RAG_QUERY_VARIANTS == 1
        assert s.RAG_RERANK_ENABLED is False
        assert s.RAG_OVERFETCH_FACTOR == 3

    def test_rag_settings_load_from_environment(self, monkeypatch):
        monkeypatch.setenv("RAG_DISTANCE_THRESHOLD", "0.45")
        monkeypatch.setenv("RAG_QUERY_VARIANTS", "3")
        monkeypatch.setenv("RAG_RERANK_ENABLED", "true")

        s = Settings(_env_file=None)

        assert s.RAG_DISTANCE_THRESHOLD == 0.45
        assert s.RAG_QUERY_VARIANTS == 3
        assert s.RAG_RERANK_ENABLED is True

    @pytest.mark.parametrize(
        "field, value",
        [
            ("RAG_DISTANCE_THRESHOLD", -0.1),
            ("RAG_DISTANCE_THRESHOLD", 2.5),
            ("RAG_TEMPERATURE", -0.1),
            ("RAG_TEMPERATURE", 2.5),
            ("RAG_MAX_CONTEXT_CHARS", 500),
            ("RAG_QUERY_VARIANTS", 0),
            ("RAG_QUERY_VARIANTS", 6),
            ("RAG_OVERFETCH_FACTOR", 0),
            ("RAG_OVERFETCH_FACTOR", 11),
        ],
    )
    def test_out_of_bounds_values_are_rejected(self, field, value):
        with pytest.raises(ValidationError):
            self._settings(**{field: value})
