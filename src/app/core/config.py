"""Application settings, loaded from environment variables and an optional ``.env`` file."""

from decimal import Decimal
from functools import lru_cache
from typing import Annotated, Final, Literal, Self

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

Environment = Literal["local", "test", "staging", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

MIN_API_KEY_LENGTH: Final = 16
SUPPORTED_DATABASE_DRIVERS: Final = frozenset({"sqlite+aiosqlite", "postgresql+asyncpg"})
_ASYNC_DRIVER_FOR_SCHEME: Final = {
    "sqlite": "sqlite+aiosqlite",
    "postgres": "postgresql+asyncpg",
    "postgresql": "postgresql+asyncpg",
}


class ModelPricing(BaseModel):
    """List price of a model in USD per one million tokens."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_per_million: Decimal = Field(ge=0)
    output_per_million: Decimal = Field(ge=0)


def default_llm_pricing() -> dict[str, ModelPricing]:
    """OpenAI standard-tier prices for prompts up to 272K tokens, checked on 2026-12-12.

    Prices change: verify them at https://developers.openai.com/api/docs/pricing and override
    the whole table with the ``LLM_PRICING`` environment variable.
    """
    prices = {
        "gpt-6.3-astra": ("8.00", "40.00"),
        "gpt-6.2-sol": ("2.00", "10.00"),
        "gpt-6.1-terra": ("1.00", "5.00"),
        "gpt-6-luna": ("0.10", "0.50"),
        "gpt-4.1-mini": ("0.40", "1.60"),
        "gpt-4o-mini": ("0.15", "0.60"),
    }
    return {
        model: ModelPricing(
            input_per_million=Decimal(price_in), output_per_million=Decimal(price_out)
        )
        for model, (price_in, price_out) in prices.items()
    }


def normalise_database_url(url: str) -> str:
    """Map plain ``postgres://``/``sqlite://`` URLs to their async drivers and reject others."""
    scheme, separator, rest = url.partition("://")
    if not separator:
        raise ValueError("DATABASE_URL must look like '<scheme>://...'")
    driver = _ASYNC_DRIVER_FOR_SCHEME.get(scheme.lower(), scheme.lower())
    if driver not in SUPPORTED_DATABASE_DRIVERS:
        supported = ", ".join(sorted(SUPPORTED_DATABASE_DRIVERS))
        raise ValueError(f"Unsupported DATABASE_URL driver '{scheme}'; use one of: {supported}")
    return f"{driver}://{rest}"


class Settings(BaseSettings):
    """Runtime configuration. Every field maps to the upper-cased environment variable name."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    app_name: str = "fastapi-ai-starter"
    environment: Environment = "local"
    log_level: LogLevel = "INFO"
    max_request_body_bytes: int = Field(default=262_144, ge=1_024)

    database_url: str = "sqlite+aiosqlite:///./app.db"
    database_echo: bool = False
    database_pool_size: int = Field(default=5, ge=1, le=100)
    database_max_overflow: int = Field(default=10, ge=0, le=100)
    readiness_timeout_seconds: float = Field(default=2.0, gt=0, le=30)

    api_keys: Annotated[list[SecretStr], NoDecode] = Field(default_factory=list)
    rate_limit_requests: int = Field(default=60, ge=1)
    rate_limit_window_seconds: float = Field(default=60.0, gt=0)

    llm_provider: Literal["openai", "fake"] = "openai"
    llm_base_url: AnyHttpUrl = AnyHttpUrl("https://api.openai.com/v1")
    llm_api_key: SecretStr | None = None
    llm_model: str = Field(default="gpt-6-luna", min_length=1, max_length=128)
    llm_reasoning_effort: str | None = Field(default=None, min_length=1, max_length=16)
    llm_connect_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    llm_read_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_retry_base_delay_seconds: float = Field(default=0.5, ge=0, le=30)
    llm_retry_max_delay_seconds: float = Field(default=8.0, ge=0, le=120)
    llm_pricing: dict[str, ModelPricing] = Field(default_factory=default_llm_pricing)

    otel_service_name: str | None = None
    otel_traces_exporter: Literal["none", "console", "otlp"] = "none"

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_api_keys(cls, value: object) -> object:
        if isinstance(value, str):
            return [key.strip() for key in value.split(",") if key.strip()]
        return value

    @field_validator("api_keys")
    @classmethod
    def _check_api_key_length(cls, keys: list[SecretStr]) -> list[SecretStr]:
        if any(len(key.get_secret_value()) < MIN_API_KEY_LENGTH for key in keys):
            raise ValueError(f"every API key must be at least {MIN_API_KEY_LENGTH} characters")
        return keys

    @field_validator("database_url")
    @classmethod
    def _normalise_database_url(cls, value: str) -> str:
        return normalise_database_url(value)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.llm_retry_max_delay_seconds < self.llm_retry_base_delay_seconds:
            raise ValueError("LLM_RETRY_MAX_DELAY_SECONDS must be >= LLM_RETRY_BASE_DELAY_SECONDS")
        if self.is_production:
            if not self.api_keys:
                raise ValueError("API_KEYS must be set when ENVIRONMENT=production")
            if self.llm_provider == "fake":
                raise ValueError("LLM_PROVIDER=fake is not allowed when ENVIRONMENT=production")
        return self

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def service_name(self) -> str:
        return self.otel_service_name or self.app_name

    @property
    def allowed_models(self) -> frozenset[str]:
        """Models callers may request: every priced model plus the default model."""
        return frozenset({self.llm_model, *self.llm_pricing})


@lru_cache
def get_settings() -> Settings:
    return Settings()
