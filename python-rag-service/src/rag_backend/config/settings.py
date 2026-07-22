"""Application settings sourced from environment, .env, and Docker secrets."""
from typing import Optional
from pydantic import field_validator

from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_backend.core.models.inference.enums import ComputeDevice


class Settings(BaseSettings):
    """Master env-derived configuration object."""

    PROJECT_NAME: str = "traffic-guru"

    # --- Infrastructure (non-secret) ---
    # PYTHON_DATABASE_URL carries no password: scheme://user@host:port/db
    PYTHON_DATABASE_URL: str
    QDRANT_HOST: str
    QDRANT_PORT: int
    QDRANT_COLLECTION_PREFIX: str = "traffic_code"
    NEO4J_URI: Optional[str] = None
    NEO4J_USER: Optional[str] = None
    OLLAMA_HOST: str = "http://localhost:11434"
    AWS_REGION: str = "eu-central-1"
    USE_CUDA: bool = True
    INGESTION_BATCH_SIZE: int = 50

    DBOS_SYSTEM_DATABASE_NAME: str = "dbos"

    # --- Secrets (loaded from /run/secrets/<name>, or .env locally) ---
    python_db_password: str
    neo4j_password: Optional[str] = None
    openai_api_key: Optional[str] = None
    hf_token: Optional[str] = None
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_session_token: Optional[str] = None

    @field_validator(
        'python_db_password', 'neo4j_password', 'openai_api_key', 'hf_token',
        'aws_access_key_id', 'aws_secret_access_key', 'aws_session_token',
    )
    @classmethod
    def strip_whitespace_from_secrets(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            return v.strip()
        return v

    @property
    def DATABASE_URL(self) -> str:
        """Full async DSN for the APPLICATION database, password spliced in."""
        scheme, _, rest = self.PYTHON_DATABASE_URL.partition("://")
        userinfo, _, hostpart = rest.partition("@")
        user = userinfo.split(":", 1)[0]
        return f"{scheme}://{user}:{self.python_db_password}@{hostpart}"

    @property
    def DBOS_SYSTEM_DATABASE_URL(self) -> str:
        """Full DSN for the DBOS SYSTEM database, password spliced in.
        """
        app_dsn = self.DATABASE_URL
        # Strip any `+driver` suffix from the scheme (e.g.,
        # postgresql+asyncpg -> postgresql). DBOS bundles psycopg.
        scheme, _, rest = app_dsn.partition("://")
        scheme = scheme.split("+", 1)[0]
        # Swap the database name at the end of the DSN. The DSN has the
        # shape <scheme>://<user>:<pw>@<host>:<port>/<db>(?<query>)?
        auth_host, _, db_and_query = rest.partition("/")
        _, _, query = db_and_query.partition("?")
        db_tail = self.DBOS_SYSTEM_DATABASE_NAME if not query else f"{self.DBOS_SYSTEM_DATABASE_NAME}?{query}"
        return f"{scheme}://{auth_host}/{db_tail}"

    @property
    def device(self) -> ComputeDevice:
        """Select GPU if available; CPU otherwise."""
        import torch
        if self.USE_CUDA and torch.cuda.is_available():
            return ComputeDevice.CUDA
        return ComputeDevice.CPU

    model_config = SettingsConfigDict(
        env_file=".env",
        secrets_dir="/run/secrets",
        extra="ignore",
    )


settings = Settings()  # type: ignore