from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

FAKE_DIM = 512
OPENAI_DIM = 1536  # text-embedding-3-small


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    provider: str = "fake"  # "openai" | "fake" (offline, deterministic)
    store: str = "memory"  # "pgvector" | "memory"
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    top_k: int = 4
    chunk_size: int = 800
    chunk_overlap: int = 100
    min_score: Optional[float] = None  # similarity below this => abstain
    # Resolved from this file's location, so it works from any working directory.
    docs_dir: str = str(Path(__file__).resolve().parent.parent / "data" / "policies")
    auto_ingest: bool = True

    @property
    def embedding_dim(self) -> int:
        return OPENAI_DIM if self.provider == "openai" else FAKE_DIM

    @property
    def abstain_threshold(self) -> float:
        if self.min_score is not None:
            return self.min_score
        return 0.30 if self.provider == "openai" else 0.15


@lru_cache
def get_settings() -> Settings:
    return Settings()
