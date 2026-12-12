from decimal import Decimal
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import Settings


def test_api_keys_and_pricing_are_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_KEYS", " key-aaaaaaaaaaaaaaaa , key-bbbbbbbbbbbbbbbb ,")
    monkeypatch.setenv(
        "LLM_PRICING", '{"my-model": {"input_per_million": "1.5", "output_per_million": "3"}}'
    )
    monkeypatch.setenv("LLM_MODEL", "my-model")

    settings = Settings(_env_file=None)

    assert [key.get_secret_value() for key in settings.api_keys] == [
        "key-aaaaaaaaaaaaaaaa",
        "key-bbbbbbbbbbbbbbbb",
    ]
    assert settings.llm_pricing["my-model"].input_per_million == Decimal("1.5")
    assert settings.allowed_models == {"my-model"}


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgres://app:secret@db:5432/app", "postgresql+asyncpg://app:secret@db:5432/app"),
        ("postgresql://app:secret@db/app", "postgresql+asyncpg://app:secret@db/app"),
        ("postgresql+asyncpg://app:secret@db/app", "postgresql+asyncpg://app:secret@db/app"),
        ("sqlite:///./local.db", "sqlite+aiosqlite:///./local.db"),
    ],
)
def test_database_urls_are_normalised_to_async_drivers(url: str, expected: str) -> None:
    assert Settings(_env_file=None, database_url=url).database_url == expected


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"database_url": "mysql://app:secret@db/app"}, "Unsupported DATABASE_URL driver"),
        ({"api_keys": [SecretStr("too-short")]}, "at least 16 characters"),
        ({"environment": "production"}, "API_KEYS must be set"),
        (
            {
                "environment": "production",
                "api_keys": [SecretStr("k" * 32)],
                "llm_provider": "fake",
            },
            "LLM_PROVIDER=fake is not allowed",
        ),
    ],
)
def test_unsafe_or_invalid_settings_are_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, **overrides)
