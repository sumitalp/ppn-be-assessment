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
