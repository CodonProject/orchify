"""Provider-agnostic retry helpers shared by the LLM adapters.

Every adapter talks to its provider through
:meth:`orchify.backend.WebBackend.post_stream_async`, which raises the same
``httpx`` exception types whatever the provider is. Keeping the retry decision in
one place means the OpenAI, Anthropic and Gemini adapters agree on which failures
are transient.
"""

import asyncio
import os
import random
from typing import AsyncGenerator, Callable, Dict, Optional

import httpx

#: HTTP status codes worth retrying: rate limits, overload, timeouts and server errors.
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})

#: Upper bound for one exponential backoff delay, in seconds.
MAX_RETRY_DELAY = 30.0


def is_retryable(exc: BaseException) -> bool:
    '''Decide whether a provider failure is transient.

    Args:
        exc (BaseException): The exception raised by the HTTP layer.

    Returns:
        bool: True for rate limits, server errors, timeouts and transport errors.
    '''
    if isinstance(exc, httpx.HTTPStatusError):
        response = getattr(exc, 'response', None)
        return response is not None and response.status_code in RETRYABLE_STATUS
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException, TimeoutError, ConnectionError)):
        return True
    return False


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    '''Return the server's ``Retry-After`` hint, in seconds, when present.

    Args:
        exc (BaseException): The failure raised by the HTTP layer.

    Returns:
        Optional[float]: Delay hint, or ``None`` when absent/unparseable.
    '''
    if not isinstance(exc, httpx.HTTPStatusError):
        return None
    response = getattr(exc, 'response', None)
    if response is None:
        return None
    raw = response.headers.get('Retry-After')
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def retry_delay(attempt: int, backoff: float, jitter: float = 0.0,
                retry_after: Optional[float] = None) -> float:
    '''Exponential backoff for the given zero-based attempt.

    Args:
        attempt (int): Zero-based attempt index.
        backoff (float): Base delay in seconds.
        jitter (float): Scatter factor; ``0`` keeps the delay deterministic.
        retry_after (Optional[float]): A server ``Retry-After`` hint that wins
            over the backoff.

    Returns:
        float: The delay to sleep, capped at :data:`MAX_RETRY_DELAY`.
    '''
    if retry_after is not None:
        delay = max(0.0, retry_after)
    elif backoff <= 0:
        return 0.0
    else:
        delay = backoff * (2 ** attempt)
    delay = min(delay, MAX_RETRY_DELAY)
    if jitter > 0 and delay > 0:
        fraction = min(jitter, 1.0)
        delay = min(MAX_RETRY_DELAY,
                    delay * (1.0 - fraction + 2.0 * fraction * random.random()))
    return delay


def _jitter_env() -> float:
    '''Read ``ORCHIFY_RETRY_JITTER`` (default 25%).'''
    try:
        return max(0.0, float(os.environ.get('ORCHIFY_RETRY_JITTER', '0.25') or 0))
    except (TypeError, ValueError):
        return 0.25


async def stream_sse(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, object],
    *,
    max_retries: int = 2,
    backoff: float = 0.5,
    label: str = 'llm',
) -> AsyncGenerator[str, None]:
    '''Stream SSE lines from a provider, retrying only before the first line.

    A failure after the first line is raised instead of retried: the caller has
    already emitted part of the answer, so replaying the request would duplicate
    output.

    Args:
        url (str): Streaming endpoint.
        headers (Dict[str, str]): Request headers.
        payload (Dict[str, object]): JSON request body.
        max_retries (int): Extra attempts after the first failure.
        backoff (float): Base delay for the exponential backoff.
        label (str): Name used in log messages.

    Yields:
        str: Lines from the response stream.
    '''
    from orchify.backend import orchify_web_backend

    attempt = 0
    started = False
    while True:
        try:
            async for line in orchify_web_backend.post_stream_async(url, headers, payload):
                started = True
                yield line
            return
        except Exception as exc:
            if started or attempt >= max(0, int(max_retries)) or not is_retryable(exc):
                raise
            delay = retry_delay(attempt, backoff, jitter=_jitter_env(),
                                retry_after=retry_after_seconds(exc))
            from orchify._meter import note_retry
            note_retry()
            attempt += 1
            if delay:
                await asyncio.sleep(delay)
