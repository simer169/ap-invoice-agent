"""Settings loaded from .env. The only place secrets are read."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=True)

    OPENROUTER_API_KEY: SecretStr
    EXTRACT_MODEL: str
    STRONG_MODEL: str
    DATABASE_URL: SecretStr
    SUPABASE_URL: str
    SUPABASE_SERVICE_KEY: SecretStr
    AWS_PROFILE: str
    AWS_REGION: str = "ca-central-1"
    S3_BUCKET: str
    LANGFUSE_PUBLIC_KEY: SecretStr
    LANGFUSE_SECRET_KEY: SecretStr
    LANGFUSE_HOST: str
    SLACK_WEBHOOK_URL: SecretStr | None = None
    IMAP_HOST: str
    IMAP_USER: str
    IMAP_APP_PASSWORD: SecretStr
    DATE_ORDER: Literal["DMY", "MDY"] = "DMY"  # reading of numeric dates such as 03/11/2026
    DEMO_MODE: bool = False  # dev only: enables the dashboard's "simulate day" button
    UI_DATABASE_URL: SecretStr | None = None  # read-only login for the dashboard (optional)

    @field_validator("*", mode="before")
    @classmethod
    def _blank_is_missing(cls, v: object) -> object:
        """Treat blank values (as in .env.example) as unset."""
        if isinstance(v, str) and not v.strip():
            return None
        return v


class DatabaseSettings(BaseSettings):
    """Only DATABASE_URL, so DB tooling doesn't need every other key configured."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=True)

    DATABASE_URL: SecretStr | None = None
    UI_DATABASE_URL: SecretStr | None = None

    @field_validator("DATABASE_URL", "UI_DATABASE_URL", mode="before")
    @classmethod
    def _blank_is_missing(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v


def get_database_url() -> str | None:
    """Return DATABASE_URL, or None when it is not configured."""
    url = DatabaseSettings().DATABASE_URL
    return url.get_secret_value() if url else None


def get_ui_database_url() -> str | None:
    """Read-only login for the dashboard if configured, else DATABASE_URL (local dev)."""
    s = DatabaseSettings()
    url = s.UI_DATABASE_URL or s.DATABASE_URL
    return url.get_secret_value() if url else None


class SlackSettings(BaseSettings):
    """Only SLACK_WEBHOOK_URL, so the poller runs without every other key configured."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=True)

    SLACK_WEBHOOK_URL: SecretStr | None = None

    @field_validator("SLACK_WEBHOOK_URL", mode="before")
    @classmethod
    def _blank_is_missing(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v


def get_slack_webhook_url() -> str | None:
    """Return the Slack webhook URL (a secret: never print or log it), or None when unset."""
    url = SlackSettings().SLACK_WEBHOOK_URL
    return url.get_secret_value() if url else None


class ApiSettings(BaseSettings):
    """Only the demo API's key and address, so the API and dashboard start without other keys."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=True)

    API_KEY: SecretStr | None = None
    API_URL: str = "http://127.0.0.1:8000"

    @field_validator("API_KEY", "API_URL", mode="before")
    @classmethod
    def _blank_is_missing(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v


def get_api_key() -> str | None:
    """The demo API key (a secret: send it only in the X-API-Key header, never print it)."""
    key = ApiSettings().API_KEY
    return key.get_secret_value() if key else None


def get_api_url() -> str:
    """Base URL the dashboard uses to reach the API."""
    return (ApiSettings().API_URL or "http://127.0.0.1:8000").rstrip("/")


class SettingsError(RuntimeError):
    """Raised when required settings are missing or invalid."""


@lru_cache
def get_settings() -> Settings:
    """Load settings, failing fast with a message listing every missing key."""
    try:
        return Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        names = sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"]})
        raise SettingsError(
            "Missing or invalid settings in .env: "
            + ", ".join(names)
            + ". See .env.example for the full list of keys."
        ) from None
