"""Settings, read once from backend/.env (copy backend/.env.example). The LLM keys stay in the repo-root .env,
which the agent (llm/pilot.py) reads by itself."""

from pathlib import Path
from urllib.parse import quote_plus

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND = Path(__file__).resolve().parent.parent
REPO = BACKEND.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND / ".env", extra="ignore")

    postgres_user: str
    postgres_password: str
    postgres_db: str
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432

    jwt_secret: str
    jwt_expire_days: int = 7

    cors_origins: str = "http://localhost:5173"

    # Web search button (Tavily). Missing key -> the endpoint answers "unavailable"; nothing else breaks.
    tavily_api_key: str | None = None
    # Thought of the day (API Ninjas /v2/quoteoftheday). Missing key -> no quote card; nothing else breaks.
    api_ninjas_api_key: str | None = None
    quote_every_hours: int = 12

    # Modal stops the gpt-oss GPU after 300 s idle (llm/modal_llm.py SCALEDOWN). /warmup does nothing if the
    # server answered more recently than this, so logging in twice does not boot (and pay for) it twice.
    warm_window_s: int = 240

    def _dsn(self, scheme: str) -> str:
        return (f"{scheme}://{quote_plus(self.postgres_user)}:{quote_plus(self.postgres_password)}"
                f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}")

    @property
    def sqlalchemy_url(self) -> str:   # our own tables
        return self._dsn("postgresql+psycopg")

    @property
    def pg_conninfo(self) -> str:      # LangGraph's checkpoint tables (plain psycopg)
        return self._dsn("postgresql")

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
