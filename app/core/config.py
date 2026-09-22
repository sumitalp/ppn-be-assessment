from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DB_USER: str = Field(validation_alias="POSTGRES_USER", default="postgres")
    DB_PASSWORD: str = Field(validation_alias="POSTGRES_PASSWORD", default="postgres")
    # DB_HOST: str = Field(validation_alias="POSTGRES_HOST", default="db")
    DB_HOST: str = Field(validation_alias="POSTGRES_HOST", default="localhost")
    DB_PORT: int = (Field(validation_alias="POSTGRES_PORT", default="5432"))
    DB_NAME: str = Field(validation_alias="POSTGRES_DB", default="arxiv_db")

    # Ollama Settings
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434/v1"
    EMBEDDING_MODEL: str =  "nomic-embed-text"
    LLM_MODEL: str = "qwen3.5:4b" # "llama3.2"

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @property
    def DATABASE_URL(self) -> str:
        return f"postgresql+asyncpg://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"

settings = Settings()
