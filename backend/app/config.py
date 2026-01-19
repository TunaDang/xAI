"""Application configuration."""
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Database
    database_url: str = "sqlite+aiosqlite:///./insights.db"

    # Grok API (set via environment variable or .env file)
    grok_api_key: str = ""
    grok_api_base: str = "https://api.x.ai/v1"
    grok_model: str = "grok-4-1-fast-non-reasoning"

    # Gemini API (set via environment variable or .env file)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3-flash-preview"

    # Processing
    batch_size: int = 10
    max_retries: int = 3
    retry_delay: float = 1.0

    # Data
    data_path: str = "./data"
    max_conversations: int = 1000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
