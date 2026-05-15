"""Application configuration management."""

import re
from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    app_env: str = Field(default="development", alias="APP_ENV")
    app_log_level: str = Field(default="INFO", alias="APP_LOG_LEVEL")
    agent_use_spark: bool = Field(default=False, alias="AGENT_USE_SPARK")
    agent_use_real_tools: bool = Field(default=False, alias="AGENT_USE_REAL_TOOLS")

    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    request_timeout_seconds: int = Field(default=20, alias="REQUEST_TIMEOUT_SECONDS")
    kb_processed_dir: str = Field(default="./data/kb_processed", alias="KB_PROCESSED_DIR")
    vector_store_dir: str = Field(default="./data/vector_store", alias="VECTOR_STORE_DIR")
    exports_dir: str = Field(default="./data/exports", alias="EXPORTS_DIR")
    publish_store_dir: str = Field(
        default="./data/publish_scheduler",
        alias="PUBLISH_STORE_DIR",
    )
    kb_embedding_backend: str = Field(default="auto", alias="KB_EMBEDDING_BACKEND")
    kb_embedding_model: str = Field(
        default="BAAI/bge-small-zh-v1.5",
        alias="KB_EMBEDDING_MODEL",
    )
    kb_embedding_device: str = Field(default="cpu", alias="KB_EMBEDDING_DEVICE")

    spark_app_id: str = Field(default="", alias="SPARK_APP_ID")
    spark_api_key: str = Field(default="", alias="SPARK_API_KEY")
    spark_api_secret: str = Field(default="", alias="SPARK_API_SECRET")
    spark_api_base: str = Field(
        default="wss://spark-api.xf-yun.com/v4.0/chat", alias="SPARK_API_BASE"
    )
    spark_model: str = Field(default="4.0Ultra", alias="SPARK_MODEL")
    spark_temperature: float = Field(default=0.4, alias="SPARK_TEMPERATURE")
    spark_max_tokens: int = Field(default=2048, alias="SPARK_MAX_TOKENS")
    spark_uid: str = Field(default="qianliyan-cli", alias="SPARK_UID")

    chatdoc_enabled: bool = Field(default=False, alias="CHATDOC_ENABLED")
    chatdoc_domain: str = Field(default="chatdoc.xfyun.cn", alias="CHATDOC_DOMAIN")
    chatdoc_app_id: str = Field(default="", alias="CHATDOC_APP_ID")
    chatdoc_api_secret: str = Field(default="", alias="CHATDOC_API_SECRET")
    chatdoc_default_repo_id: str = Field(default="", alias="CHATDOC_DEFAULT_REPO_ID")
    chatdoc_default_file_ids: str = Field(default="", alias="CHATDOC_DEFAULT_FILE_IDS")
    chatdoc_top_n: int = Field(default=5, alias="CHATDOC_TOP_N")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def spark_enabled(self) -> bool:
        return bool(self.spark_app_id and self.spark_api_key and self.spark_api_secret)

    @property
    def chatdoc_effective_app_id(self) -> str:
        return str(self.chatdoc_app_id or self.spark_app_id).strip()

    @property
    def chatdoc_effective_api_secret(self) -> str:
        return str(self.chatdoc_api_secret or self.spark_api_secret).strip()

    @property
    def chatdoc_file_ids(self) -> list[str]:
        raw_value = str(self.chatdoc_default_file_ids).strip()
        if not raw_value:
            return []
        return [item.strip() for item in raw_value.split(",") if item.strip()]

    @property
    def chatdoc_ready(self) -> bool:
        return bool(
            self.chatdoc_enabled
            and self.chatdoc_effective_app_id
            and self.chatdoc_effective_api_secret
            and (self.chatdoc_default_repo_id or self.chatdoc_file_ids)
        )

    @property
    def spark_domain(self) -> str:
        """Return a Spark domain value compatible with current API expectations."""

        raw_value = str(self.spark_model or "").strip()
        if not raw_value:
            return "general"

        lowered = raw_value.lower().strip()
        if lowered in {"lite", "general", "search"}:
            return lowered

        collapsed = re.sub(r"[^a-z0-9]+", "", lowered)
        if "lite" in collapsed:
            return "lite"
        if "search" in collapsed:
            return "search"
        return "general"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()
