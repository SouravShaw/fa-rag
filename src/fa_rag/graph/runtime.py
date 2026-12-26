"""
LangGraph 1.2+ execution policies and `AsyncPostgresSaver` lifecycle management.

Design invariants (v2.6):
- **NodeTimeoutError must NOT be retried on `coupled_intake`:** LangGraph's default
  `RetryPolicy` treats `NodeTimeoutError` as retryable, which would double a 2.0 s
  timeout into ~4.5-5.0 s before regex fallback fires. `intake_retry_policy()`
  explicitly restricts retries to transient HTTP 429/5xx or schema `ValidationError`.
- **PostgreSQL Checkpointing:** `AsyncPostgresSaver` (`langgraph-checkpoint-postgres` 3.2+)
  requires `autocommit=True` and `row_factory=dict_row` on the underlying `AsyncConnectionPool`
  and a one-time `await checkpointer.setup()` call to create checkpoint tables.

Example:
    >>> async with open_postgres_checkpointer(run_setup=False) as saver:  # doctest: +SKIP
    ...     graph = build_phase1_graph(repo=repo, checkpointer=saver)
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.errors import NodeTimeoutError
from langgraph.types import RetryPolicy, TimeoutPolicy
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import ValidationError

from fa_rag.config import settings

# Explicitly allow our Pydantic state models in LangGraph 1.2 msgpack checkpoints
# so deserialization stays warning-free and compatible with LANGGRAPH_STRICT_MSGPACK=true.
# Any new Pydantic model stored in GraphState must be registered here.
ALLOWED_CHECKPOINT_TYPES: tuple[tuple[str, str], ...] = (
    ("fa_rag.domain.models", "CompanyInfo"),
    ("fa_rag.domain.models", "ConceptPassage"),
    ("fa_rag.domain.models", "ComputeFact"),
    ("fa_rag.domain.models", "ComputeOutput"),
    ("fa_rag.domain.models", "DeltaSpec"),
    ("fa_rag.domain.models", "FindingSpec"),
    ("fa_rag.domain.models", "QuotedFigure"),
    ("fa_rag.domain.models", "RawIntakeResult"),
    ("fa_rag.domain.models", "ResolvedTurn"),
    ("fa_rag.domain.models", "SavedReportPayload"),
    ("fa_rag.domain.models", "SectionOutput"),
    ("fa_rag.domain.models", "StructuredAnswer"),
    ("fa_rag.domain.models", "VerificationReport"),
)


def _is_retryable_provider_error(exc: BaseException) -> bool:
    """Inspect exception + `__cause__` chain for Gemini `google.genai.errors.APIError` or HTTP 429/5xx."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, NodeTimeoutError):
            return False
        if isinstance(cur, ValidationError):
            return True
        if isinstance(cur, httpx.HTTPStatusError):
            return cur.response.status_code in {429, 500, 502, 503, 504}
        if isinstance(cur, (httpx.ConnectError, httpx.RemoteProtocolError)):
            return True
        # Match `google.genai.errors.APIError` (`ClientError` 429 / `ServerError` 5xx) and wrapped errors
        status_code = getattr(cur, "code", None) or getattr(cur, "status_code", None)
        if isinstance(status_code, int) and status_code in {429, 500, 502, 503, 504}:
            return True
        cls_name = type(cur).__name__
        if cls_name in {"ClientError", "ServerError", "APIError", "ChatGoogleGenerativeAIError"}:
            msg = str(cur).lower()
            if any(tok in msg for tok in ("429", "resource_exhausted", "503", "502", "504", "500", "unavailable", "rate limit")):
                return True
        cur = cur.__cause__ or cur.__context__
    return False


def should_retry_intake_error(exc: Exception) -> bool:
    """
    Retry predicate for `coupled_intake` (`RetryPolicy(retry_on=...)`).

    Retries ONLY fast transient failures (Pydantic `ValidationError`, HTTP/Gemini 429/5xx,
    or connection resets). Explicitly returns `False` for `NodeTimeoutError` so a
    2.0 s intake timeout degrades immediately to the zero-LLM SQL fallback path.

    Args:
        exc: Exception raised by a `coupled_intake` attempt.

    Returns:
        `True` if the attempt should be retried; `False` to fail fast or degrade.

    Example:
        >>> from langgraph.errors import NodeTimeoutError
        >>> should_retry_intake_error(NodeTimeoutError("timed out"))
        False
    """
    if isinstance(exc, NodeTimeoutError):
        return False
    return _is_retryable_provider_error(exc)


def intake_timeout_policy(run_timeout: float = 2.0) -> TimeoutPolicy:
    """Hard per-attempt wall-clock cap for `coupled_intake`.

    Args:
        run_timeout: Maximum seconds allowed per `coupled_intake` attempt.

    Returns:
        Configured LangGraph `TimeoutPolicy`.

    Example:
        >>> policy = intake_timeout_policy(run_timeout=2.0)
        >>> policy.run_timeout
        2.0
    """
    return TimeoutPolicy(run_timeout=run_timeout)


def intake_retry_policy(max_attempts: int = 2) -> RetryPolicy:
    """Bounded retry policy for `coupled_intake` excluding `NodeTimeoutError`.

    Args:
        max_attempts: Total attempts (1 initial + retries) before degrading.

    Returns:
        LangGraph `RetryPolicy` with jittered exponential backoff.

    Example:
        >>> policy = intake_retry_policy(max_attempts=2)
        >>> policy.max_attempts
        2
    """
    # Jittered backoff (0.25s -> 0.5s) avoids thundering-herd retries on HTTP 429.
    return RetryPolicy(
        max_attempts=max_attempts,
        initial_interval=0.25,
        backoff_factor=2.0,
        jitter=True,
        retry_on=should_retry_intake_error,
    )


@asynccontextmanager
async def open_postgres_checkpointer(
    dsn: str | None = None,
    *,
    max_pool_size: int = 10,
    run_setup: bool = False,
) -> AsyncIterator[AsyncPostgresSaver]:
    """
    Open an async PostgreSQL connection pool and yield a configured `AsyncPostgresSaver`.

    `autocommit=True` and `row_factory=dict_row` are mandated by `langgraph-checkpoint-postgres`.
    Pass `run_setup=True` during `fa-rag init-db` to create LangGraph's checkpoint tables.

    Args:
        dsn: Optional PostgreSQL DSN override; defaults to `settings.require_database_url()`.
        max_pool_size: Maximum connections in the underlying `AsyncConnectionPool`.
        run_setup: When True, run `await checkpointer.setup()` to create/migrate tables.

    Yields:
        Configured `AsyncPostgresSaver` bound to `ALLOWED_CHECKPOINT_TYPES`.

    Example:
        >>> async with open_postgres_checkpointer(run_setup=True) as cp:  # doctest: +SKIP
        ...     pass
    """
    conn_str = dsn or settings.require_database_url()
    pool_kwargs: dict[str, object] = {"autocommit": True, "row_factory": dict_row}
    if "connect_timeout" not in conn_str:
        pool_kwargs["connect_timeout"] = 5
    # `autocommit=True` and `dict_row` are required by AsyncPostgresSaver internals.
    async with AsyncConnectionPool(
        conninfo=conn_str,
        max_size=max_pool_size,
        timeout=10.0,
        kwargs=pool_kwargs,
    ) as pool:
        serde = JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_TYPES)
        checkpointer = AsyncPostgresSaver(pool, serde=serde)
        if run_setup:
            await checkpointer.setup()
        yield checkpointer
