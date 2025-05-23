from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache

ROOT_DIR = Path(__file__).resolve().parent
ENV_PATH = ROOT_DIR / ".env"

class Settings(BaseSettings):
    openai_api_key: str
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    app_env: str = "masterarbeit"
    port: int = 8000

    model_config = SettingsConfigDict(
        env_file=ENV_PATH,
        case_sensitive=False
    )

@lru_cache
def get_settings() -> Settings:
    return Settings()