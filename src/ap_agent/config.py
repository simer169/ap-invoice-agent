"""Settings loaded from .env. The only place secrets are read."""

import os
import re
from dataclasses import dataclass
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
    TEST_DATABASE_URL: SecretStr | None = None  # separate database for pytest; never the dev one

    @field_validator("DATABASE_URL", "UI_DATABASE_URL", "TEST_DATABASE_URL", mode="before")
    @classmethod
    def _blank_is_missing(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v


def use_test_database() -> bool:
    """Point this process's DATABASE_URL at TEST_DATABASE_URL (called by tests/conftest.py).

    Tests must never write to the dev database: approvals made in the app would collide with test
    data. Without TEST_DATABASE_URL the database URL is blanked, so integration tests skip instead
    of falling back to dev. UI_DATABASE_URL is blanked too, so the dashboard login (a dev role)
    falls back to the test database. Returns True when a test database is configured.
    """
    s = DatabaseSettings()
    test = s.TEST_DATABASE_URL.get_secret_value() if s.TEST_DATABASE_URL else ""
    dev = s.DATABASE_URL.get_secret_value() if s.DATABASE_URL else ""
    if test and test == dev:
        raise SettingsError(
            "TEST_DATABASE_URL must point at a different database than DATABASE_URL"
        )
    # Environment variables take priority over .env in pydantic-settings; blank means unset.
    os.environ["DATABASE_URL"] = test
    os.environ["UI_DATABASE_URL"] = ""
    get_settings.cache_clear()
    return bool(test)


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


LANGFUSE_DEFAULT_HOST = "https://cloud.langfuse.com"


class LangfuseSettings(BaseSettings):
    """Optional LLM tracing. Kept out of Settings so blank keys never stop the app."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=True)

    LANGFUSE_PUBLIC_KEY: SecretStr | None = None
    LANGFUSE_SECRET_KEY: SecretStr | None = None
    LANGFUSE_HOST: str | None = None

    @field_validator("*", mode="before")
    @classmethod
    def _blank_is_missing(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v


@dataclass(frozen=True)
class LangfuseConfig:
    public_key: SecretStr
    secret_key: SecretStr
    host: str


def get_langfuse_config() -> LangfuseConfig | None:
    """Langfuse keys and host, or None (tracing off) unless both keys are set."""
    s = LangfuseSettings()
    if s.LANGFUSE_PUBLIC_KEY is None or s.LANGFUSE_SECRET_KEY is None:
        return None
    return LangfuseConfig(
        public_key=s.LANGFUSE_PUBLIC_KEY,
        secret_key=s.LANGFUSE_SECRET_KEY,
        host=s.LANGFUSE_HOST or LANGFUSE_DEFAULT_HOST,
    )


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


class LoginSettings(BaseSettings):
    """Only the dashboard logins, so the login screen works without every other key."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=True)

    DASHBOARD_USERS: SecretStr | None = None


_LOGIN_ENTRY = re.compile(r"([^:,]+):([0-9a-f]{32}\.[0-9a-f]{64})")


def get_dashboard_users() -> dict[str, str]:
    """Name -> password hash (never print it). Empty when no login is configured."""
    raw = LoginSettings().DASHBOARD_USERS
    users: dict[str, str] = {}
    for entry in (raw.get_secret_value() if raw else "").split(","):
        if not entry.strip():
            continue
        m = _LOGIN_ENTRY.fullmatch(entry.strip())
        if m is None or m[1].strip().casefold() in {n.casefold() for n in users}:
            raise SettingsError(
                "DASHBOARD_USERS has a malformed or repeated entry; "
                "create entries with scripts/make_login.py"
            )
        users[m[1].strip()] = m[2]
    return users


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
