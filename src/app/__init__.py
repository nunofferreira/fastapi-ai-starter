"""FastAPI AI starter: a production-ready template for LLM-backed services."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("fastapi-ai-starter")
except PackageNotFoundError:  # pragma: no cover - source checkout without an install
    __version__ = "0.0.0"
