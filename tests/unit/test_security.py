import pytest
from pydantic import SecretStr

from app.core.security import APIKeyAuthenticator, SlidingWindowRateLimiter, key_fingerprint
from tests.support import API_KEY, OTHER_API_KEY


def test_authenticator_accepts_only_configured_keys_and_never_exposes_them() -> None:
    authenticator = APIKeyAuthenticator([SecretStr(API_KEY), SecretStr(OTHER_API_KEY)])

    primary = authenticator.authenticate(API_KEY)
    secondary = authenticator.authenticate(OTHER_API_KEY)

    assert primary is not None
    assert secondary is not None
    assert primary.key_id == key_fingerprint(API_KEY)
    assert primary.key_id != secondary.key_id
    assert API_KEY not in primary.key_id
    assert authenticator.authenticate(API_KEY + "x") is None
    assert authenticator.authenticate("") is None
    assert APIKeyAuthenticator([]).authenticate(API_KEY) is None


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def test_rate_limiter_enforces_a_sliding_window_per_key() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(limit=2, window_seconds=10, clock=clock)

    assert limiter.hit("a").remaining == 1
    clock.now += 4
    assert limiter.hit("a").remaining == 0

    blocked = limiter.hit("a")
    assert not blocked.allowed
    assert blocked.retry_after_seconds == pytest.approx(6)
    assert limiter.hit("b").allowed

    # The first hit has left the window; the second (t+4s) still counts.
    clock.now += 6
    assert limiter.hit("a").allowed
    assert not limiter.hit("a").allowed
