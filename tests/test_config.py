"""use_test_database: tests run against TEST_DATABASE_URL and never fall back to the dev database."""

import pytest

from ap_agent.config import SettingsError, get_database_url, get_ui_database_url, use_test_database

DEV = "postgresql://dev.example.invalid/dev"
TEST = "postgresql://test.example.invalid/test"
UI = "postgresql://ui.example.invalid/dev"


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    # setenv on every key so monkeypatch restores the real values after the test
    monkeypatch.setenv("DATABASE_URL", DEV)
    monkeypatch.setenv("UI_DATABASE_URL", UI)
    monkeypatch.setenv("TEST_DATABASE_URL", "")
    return monkeypatch


def test_points_both_urls_at_the_test_database(env: pytest.MonkeyPatch) -> None:
    env.setenv("TEST_DATABASE_URL", TEST)
    assert use_test_database() is True
    assert get_database_url() == TEST
    assert get_ui_database_url() == TEST  # dev read-only login is not used


def test_without_test_url_database_tests_skip_instead_of_using_dev(
    env: pytest.MonkeyPatch,
) -> None:
    assert use_test_database() is False
    assert get_database_url() is None
    assert get_ui_database_url() is None


def test_same_url_as_dev_is_refused(env: pytest.MonkeyPatch) -> None:
    env.setenv("TEST_DATABASE_URL", DEV)
    with pytest.raises(SettingsError, match="different database"):
        use_test_database()
