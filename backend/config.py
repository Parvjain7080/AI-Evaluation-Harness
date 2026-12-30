from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="EVAL_", extra="ignore")

    database_url: str = f"sqlite:///{(BASE_DIR / 'evalharness.db').as_posix()}"
    max_upload_mb: int = 5
    log_level: str = "INFO"
    golden_dataset_path: Path = BASE_DIR / "data" / "golden_dataset.json"
    knowledge_base_path: Path = BASE_DIR / "data" / "knowledge_base.json"
    # lets a run import "module:attr" from the server's own Python path - keep off unless you need it
    allow_python_connectors: bool = False

    # local LLM judge used by the DeepEval and RAGAS metrics
    ollama_base_url: str = "http://localhost:11434"
    judge_model: str = "llama3.1:8b"
    judge_timeout_s: float = 180.0
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
