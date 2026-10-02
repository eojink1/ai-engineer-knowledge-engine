"""HTTP access for ingestion: retried GETs and full-article fetches."""

import asyncio
import logging

import httpx
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception, stop_after_attempt

from app.core.structured_logging import get_logger, log_event, safe_url
from app.ingestion.parsing import clean_html, entry_html, parse_article_page
from app.sources import SourceConfig


logger = get_logger("collector.fetch")

FETCH_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 1.0
MAX_RETRY_DELAY_SECONDS = 10.0
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


async def get_with_retries(
    client: httpx.AsyncClient, url: str, *, run_id: str | None = None
) -> httpx.Response:
    """GET a URL, retrying timeouts, connection errors, and transient HTTP statuses."""

    def log_retry(state: RetryCallState) -> None:
        error = state.outcome.exception()
        log_event(
            logger,
            "fetch_retry",
            level=logging.WARNING,
            run_id=run_id,
            url=safe_url(url),
            attempt=state.attempt_number,
            http_status=_status(error),
            exception_type=None if _status(error) else type(error).__name__,
            delay_ms=int(state.next_action.sleep * 1000),
        )

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(FETCH_ATTEMPTS),
        wait=_wait,
        retry=retry_if_exception(_is_transient),
        before_sleep=log_retry,
        sleep=asyncio.sleep,
        reraise=True,
    ):
        with attempt:
            response = await client.get(url)
            response.raise_for_status()
            return response
    raise AssertionError("unreachable")


def _status(error: BaseException | None) -> int | None:
    return error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None


def _is_transient(error: BaseException) -> bool:
    return isinstance(error, httpx.TransportError) or _status(error) in RETRYABLE_STATUS_CODES


def _wait(state: RetryCallState) -> float:
    error = state.outcome.exception()
    retry_after = error.response.headers.get("Retry-After") if _status(error) else None
    return retry_delay(state.attempt_number, retry_after)


def retry_delay(attempt: int, retry_after: str | None) -> float:
    """Exponential backoff, or the server's Retry-After seconds when given, capped."""
    delay = RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1)
    if retry_after and retry_after.strip().isdigit():
        delay = float(retry_after.strip())
    return min(delay, MAX_RETRY_DELAY_SECONDS)


async def fetch_full_article(
    client: httpx.AsyncClient, config: SourceConfig, entry: dict, *, run_id: str | None = None
) -> dict:
    """Fetch an entry's article page and replace its content with the full text."""
    response = await get_with_retries(client, entry["link"], run_id=run_id)
    return parse_article_page(config, entry, response.text, str(response.url))


def failed_fetch_entry(entry: dict, error: Exception) -> dict:
    """Keep the feed's own text when the full-article fetch fails, with an error code."""
    feed_text = clean_html(entry_html(entry)).strip()
    extraction_status = "feed_excerpt_only" if feed_text else "title_only"

    http_status = None
    if isinstance(error, httpx.HTTPStatusError):
        http_status = error.response.status_code

    if http_status == 403:
        error_code = "http_forbidden"
    elif http_status == 404:
        error_code = "http_not_found"
    elif http_status is not None:
        error_code = "http_error"
    elif isinstance(error, httpx.RequestError):
        error_code = "network_error"
    elif isinstance(error, ValueError):
        error_code = "content_incomplete"
    else:
        error_code = "unknown_error"

    return {
        **entry,
        "_extraction_status": extraction_status,
        "_full_article_fetch_http_status": http_status,
        "_full_article_fetch_error_code": error_code,
    }
