"""API key authentication and per-key rate limiting.

Keys are accepted from ``X-API-Key`` or ``Authorization: Bearer <key>``. Only SHA-256 digests of
the configured keys are kept in memory, and every digest is compared in constant time.
"""

import hashlib
import hmac
import math
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Annotated, Final

from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from pydantic import SecretStr

from app.core.config import Settings

API_KEY_HEADER: Final = "X-API-Key"

_api_key_header = APIKeyHeader(
    name=API_KEY_HEADER, auto_error=False, description="API key in the X-API-Key header."
)
_bearer = HTTPBearer(auto_error=False, description="API key sent as a bearer token.")


@dataclass(frozen=True, slots=True)
class Principal:
    """An authenticated caller; ``key_id`` is a non-reversible key fingerprint, safe to log."""

    key_id: str


def _sha256(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def _fingerprint(digest: bytes) -> str:
    return f"key_{digest.hex()[:16]}"


def key_fingerprint(api_key: str) -> str:
    """Stable identifier for an API key that does not reveal the key itself."""
    return _fingerprint(_sha256(api_key))


class APIKeyAuthenticator:
    """Validates presented API keys against the configured set in constant time."""

    def __init__(self, api_keys: Iterable[SecretStr]) -> None:
        self._digests = tuple(_sha256(key.get_secret_value()) for key in api_keys)

    def authenticate(self, presented: str) -> Principal | None:
        candidate = _sha256(presented)
        matched = False
        for digest in self._digests:
            # No early exit: timing must not reveal whether, or which, key matched.
            matched |= hmac.compare_digest(candidate, digest)
        if not matched:
            return None
        return Principal(key_id=_fingerprint(candidate))


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: float
    retry_after_seconds: float


class SlidingWindowRateLimiter:
    """Sliding-window-log limiter allowing ``limit`` requests per ``window_seconds`` per key.

    State lives in process memory, so each replica enforces its own budget. Back this interface
    with a shared store such as Redis before scaling out horizontally.
    """

    def __init__(
        self,
        limit: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.limit = limit
        self.window_seconds = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def hit(self, key: str) -> RateLimitDecision:
        now = self._clock()
        hits = self._hits.setdefault(key, deque())
        while hits and hits[0] <= now - self.window_seconds:
            hits.popleft()

        if len(hits) >= self.limit:
            wait = hits[0] + self.window_seconds - now
            return RateLimitDecision(
                allowed=False,
                limit=self.limit,
                remaining=0,
                reset_after_seconds=wait,
                retry_after_seconds=wait,
            )

        hits.append(now)
        return RateLimitDecision(
            allowed=True,
            limit=self.limit,
            remaining=self.limit - len(hits),
            reset_after_seconds=hits[0] + self.window_seconds - now,
            retry_after_seconds=0.0,
        )


def install_security(app: FastAPI, settings: Settings) -> None:
    """Attach the authenticator and rate limiter used by the dependencies below."""
    app.state.api_key_authenticator = APIKeyAuthenticator(settings.api_keys)
    app.state.rate_limiter = SlidingWindowRateLimiter(
        settings.rate_limit_requests, settings.rate_limit_window_seconds
    )


def _from_state[T](request: Request, name: str, expected: type[T]) -> T:
    value = getattr(request.app.state, name, None)
    if not isinstance(value, expected):
        raise RuntimeError(f"app.state.{name} is missing; build the app with create_app()")
    return value


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_api_key(
    request: Request,
    api_key: Annotated[str | None, Security(_api_key_header)],
    bearer: Annotated[HTTPAuthorizationCredentials | None, Security(_bearer)],
) -> Principal:
    """Authenticate the caller or fail with 401."""
    authenticator = _from_state(request, "api_key_authenticator", APIKeyAuthenticator)
    presented = api_key or (bearer.credentials if bearer is not None else None)
    if not presented:
        raise _unauthorized("Missing API key")
    principal = authenticator.authenticate(presented)
    if principal is None:
        raise _unauthorized("Invalid API key")
    return principal


async def enforce_rate_limit(
    request: Request,
    response: Response,
    principal: Annotated[Principal, Depends(require_api_key)],
) -> Principal:
    """Authenticate, then spend one request from the caller's budget or fail with 429."""
    limiter = _from_state(request, "rate_limiter", SlidingWindowRateLimiter)
    decision = limiter.hit(principal.key_id)
    headers = {
        "RateLimit-Limit": str(decision.limit),
        "RateLimit-Remaining": str(decision.remaining),
        "RateLimit-Reset": str(math.ceil(decision.reset_after_seconds)),
    }
    if not decision.allowed:
        headers["Retry-After"] = str(max(1, math.ceil(decision.retry_after_seconds)))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
            headers=headers,
        )
    response.headers.update(headers)
    return principal


AuthenticatedPrincipal = Annotated[Principal, Depends(require_api_key)]
RateLimitedPrincipal = Annotated[Principal, Depends(enforce_rate_limit)]
