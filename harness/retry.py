"""Shared exponential-backoff retry wrapper for all API calls.

All callers (agent, subagents, ralph, compactor) import
``api_call_with_retry`` from here so the retry policy lives in one place.

Strategy: full-jitter exponential backoff.
  sleep = random(0, min(CAP, BASE * 2^attempt))

Full jitter is preferred over equal or decorrelated jitter for bursty
transient failures (e.g. a service restart) because it maximally spreads
retries across clients, preventing a thundering herd while still
recovering quickly when the blip is very short.

References:
  https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
"""

import random
import time

from openai import APIStatusError

# ---------------------------------------------------------------------------
# Retry policy constants
# ---------------------------------------------------------------------------

# Maximum total call attempts (1 original + N-1 retries).
RETRY_MAX_ATTEMPTS: int = 10

# Initial backoff window in seconds. First retry sleeps between 0 and 2 s.
RETRY_BASE_SECONDS: float = 1.0

# Hard cap on the backoff window. Keeps worst-case wait at 1 minute.
RETRY_CAP_SECONDS: float = 60.0

# HTTP status codes considered transient and worth retrying.
RETRYABLE_STATUSES: frozenset[int] = frozenset({500, 502, 503, 504})


def api_call_with_retry(fn, *args, **kwargs):
    """Call fn(*args, **kwargs) with exponential-backoff + full-jitter retries.

    Retries on ``APIStatusError`` whose ``status_code`` is in
    ``RETRYABLE_STATUSES`` (5xx transient errors, e.g. 503 "content safety
    screening is temporarily unavailable").  Any other exception propagates
    immediately without retrying.

    Parameters
    ----------
    fn:
        The callable to invoke, e.g. ``client.chat.completions.create``.
    *args, **kwargs:
        Forwarded to *fn* on every attempt.

    Returns the first successful response value.

    Raises the last ``APIStatusError`` when all attempts are exhausted.
    """
    attempt = 0
    while True:
        try:
            return fn(*args, **kwargs)
        except APIStatusError as exc:
            if exc.status_code not in RETRYABLE_STATUSES:
                raise  # non-retryable — propagate immediately

            attempt += 1
            if attempt >= RETRY_MAX_ATTEMPTS:
                raise  # all retries exhausted — re-raise the last error

            # Full-jitter: sleep ∈ [0, min(cap, base * 2^attempt)]
            window = min(RETRY_CAP_SECONDS, RETRY_BASE_SECONDS * (2 ** attempt))
            sleep_for = random.uniform(0, window)

            print(
                f"[Retry {attempt}/{RETRY_MAX_ATTEMPTS - 1}] "
                f"HTTP {exc.status_code} — {exc.message!r}. "
                f"Retrying in {sleep_for:.1f}s…"
            )
            time.sleep(sleep_for)
