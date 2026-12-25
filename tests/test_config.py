from __future__ import annotations

from collections.abc import Iterator

import pytest

from backend.core.config import get_settings


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db.example:5432/x")
    monkeypatch.setenv("API_KEY", "s3cret")
    settings = get_settings()
    assert settings.database_url.endswith("db.example:5432/x")
    assert settings.api_key.get_secret_value() == "s3cret"


def test_api_key_is_not_leaked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "s3cret")
    assert "s3cret" not in repr(get_settings())
