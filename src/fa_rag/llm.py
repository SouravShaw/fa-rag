"""
Centralized LangChain LLM & Embedding factories supporting three switchable chat providers
with a fast/pro two-tier architecture and Opencode as automatic fallback:

1. `gemini`      — Native `ChatGoogleGenerativeAI` (e.g. `gemini-3.8-flash`) + Explicit Context Caching
2. `tokenharbor` — TokenHarbor OpenAI-compatible endpoint (`ChatOpenAI`, e.g. `mimo-v2.6-flash:free`)
3. `opencode`    — Opencode Chat Completions endpoint (`ChatOpenAI` with `use_responses_api=False`
                   and `reasoning_effort="none"`, e.g. `deepseek-v4.1-flash`); also used as the
                   automatic `.with_fallbacks([...])` fallback whenever `gemini` or `tokenharbor`
                   is active and `OPENCODE_BASE_URL` + `OPENCODE_API_KEY` are configured.

Switch providers cleanly via `.env` (`LLM_PROVIDER=gemini | tokenharbor | opencode`)
or per-call via `provider="..."` and `model="..."`.

Embeddings are switched independently via `EMBEDDING_PROVIDER=ollama | gemini`
(local multimodal EmbeddingGemma 2 through Ollama by default; see
`OllamaMultimodalEmbeddings` and `build_embeddings`).
"""

from __future__ import annotations

import base64
import logging
from collections.abc import Callable
from typing import Any, Literal, Protocol, TypeVar

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from fa_rag.config import settings

logger = logging.getLogger(__name__)

LLMProvider = Literal["gemini", "tokenharbor", "opencode"]
LLMTier = Literal["fast", "pro"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)


# =====================================================================
# 1. SECRET & PROVIDER RESOLUTION
# =====================================================================


def _resolve_secret_key(
    api_key: SecretStr | str | None,
    *,
    env_name: str,
    fallback: Callable[[], str],
) -> SecretStr:
    """Resolve and strip an explicit API key override or fail fast from `.env` settings."""
    if isinstance(api_key, SecretStr):
        cleaned = api_key.get_secret_value().strip()
        if not cleaned:
            raise RuntimeError(f"{env_name} cannot be empty.")
        return SecretStr(cleaned)
    if isinstance(api_key, str):
        cleaned = api_key.strip()
        if not cleaned:
            raise RuntimeError(f"{env_name} cannot be empty.")
        return SecretStr(cleaned)
    return SecretStr(fallback().strip())


def _resolve_provider(
    provider: LLMProvider | None = None,
    *,
    cached_content: str | None = None,
) -> LLMProvider:
    """Resolve the active chat provider (`gemini` | `tokenharbor` | `opencode`)."""
    if provider is not None:
        return provider
    if cached_content is not None:
        return "gemini"
    if settings.llm_provider != "auto":
        return settings.llm_provider
    active = settings.active_llm_provider
    if active != "none":
        return active
    return "gemini"


def get_active_chat_model_name(
    tier: LLMTier = "pro",
    *,
    provider: LLMProvider | None = None,
) -> str:
    """Return the configured model identifier for the active provider and tier."""
    resolved_provider = _resolve_provider(provider)
    if resolved_provider == "gemini":
        return settings.gemini_fast_model if tier == "fast" else settings.gemini_pro_model
    if resolved_provider == "tokenharbor":
        return settings.tokenharbor_fast_model if tier == "fast" else settings.tokenharbor_pro_model
    return settings.opencode_fast_model if tier == "fast" else settings.opencode_pro_model


# =====================================================================
# 2. EMBEDDINGS FACTORY
# =====================================================================


class OllamaMultimodalEmbeddings(Embeddings):
    """LangChain `Embeddings` over Ollama's native `POST /api/embed` (raw `httpx`).

    The OpenAI-compatible `/v1/embeddings` endpoint is text-only and the typed
    Ollama client rejects dict inputs, so both text batches (`input: [str, …]`)
    and single multimodal items (`input: {"image": "<base64>"}` for
    EmbeddingGemma 2's text+vision variants) go through the native endpoint.
    Media inputs are sent unprefixed, per the EmbeddingGemma 2 model card.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        dimensions: int = 768,
        timeout: float = 120.0,
        keep_alive: str = "30m",
        transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dimensions = dimensions
        self.timeout = timeout
        self.keep_alive = keep_alive
        self._transport = transport

    def _payload(self, input_value: Any) -> dict[str, Any]:
        return {
            "model": self.model,
            "input": input_value,
            "keep_alive": self.keep_alive,
            "truncate": True,
        }

    @staticmethod
    def _extract(data: Any) -> list[list[float]]:
        vectors = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(vectors, list) or not vectors:
            raise RuntimeError(f"Ollama embed response missing 'embeddings': {str(data)[:200]}")
        return [[float(x) for x in vec] for vec in vectors]

    def _check_dims(self, vectors: list[list[float]]) -> list[list[float]]:
        for vec in vectors:
            if len(vec) != self.dimensions:
                raise RuntimeError(
                    f"Ollama model {self.model!r} returned {len(vec)} dims, "
                    f"expected {self.dimensions} (check EMBEDDING_MODEL/EMBEDDING_DIMS)."
                )
        return vectors

    def _post_sync(self, input_value: Any) -> list[list[float]]:
        try:
            with httpx.Client(
                base_url=self.base_url, timeout=self.timeout, transport=self._transport  # type: ignore[arg-type]
            ) as client:
                resp = client.post("/api/embed", json=self._payload(input_value))
                resp.raise_for_status()
        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Ollama embeddings unreachable at {self.base_url}. "
                f"Start the daemon and run: ollama pull {self.model}"
            ) from exc
        return self._check_dims(self._extract(resp.json()))

    async def _post_async(self, input_value: Any) -> list[list[float]]:
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=self.timeout, transport=self._transport  # type: ignore[arg-type]
            ) as client:
                resp = await client.post("/api/embed", json=self._payload(input_value))
                resp.raise_for_status()
        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Ollama embeddings unreachable at {self.base_url}. "
                f"Start the daemon and run: ollama pull {self.model}"
            ) from exc
        return self._check_dims(self._extract(resp.json()))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed text documents via one batched Ollama `/api/embed` request."""
        if not texts:
            return []
        return self._post_sync(list(texts))

    def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query."""
        return self._post_sync(text)[0]

    async def aembed_documents(self, texts: list[str], **_kwargs: Any) -> list[list[float]]:
        """Async batched text embedding (extra Google-style kwargs are ignored)."""
        if not texts:
            return []
        return await self._post_async(list(texts))

    async def aembed_query(self, text: str, **_kwargs: Any) -> list[float]:
        """Async single-query embedding (extra Google-style kwargs are ignored)."""
        return (await self._post_async(text))[0]

    def embed_image(self, image_png: bytes) -> list[float]:
        """Embed one PNG/JPEG page image (base64, unprefixed) into the shared 768d space."""
        return self._post_sync({"image": base64.b64encode(image_png).decode("ascii")})[0]

    async def aembed_image(self, image_png: bytes) -> list[float]:
        """Async single-image embedding into the same vector space as text."""
        payload = {"image": base64.b64encode(image_png).decode("ascii")}
        return (await self._post_async(payload))[0]


async def acheck_embedding_provider() -> None:
    """Fail fast with an actionable message when the embedding provider is unusable.

    For local Ollama this verifies the daemon is reachable and the configured
    model tag is pulled; for Gemini it verifies the API key is configured.
    Construction of `build_embeddings()` itself performs no network I/O.
    """
    if settings.embedding_provider != "ollama":
        settings.require_gemini_api_key()
        return
    base_url = (settings.ollama_base_url or "").rstrip("/")
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
            resp = await client.get("/api/tags")
            resp.raise_for_status()
            tags = resp.json().get("models", [])
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Ollama unreachable at {base_url}. Start the daemon (`ollama serve`) "
            f"and run: ollama pull {settings.embedding_model}"
        ) from exc
    available = {str(m.get("name", "")) for m in tags if isinstance(m, dict)}
    wanted = settings.embedding_model
    # Ollama reports pulled tags verbatim; also accept a bare-repo match.
    bare_repo_match = any(name.rsplit(":", 1)[0] == wanted.rsplit(":", 1)[0] for name in available)
    if (
        wanted not in available
        and f"{wanted}:latest" not in available
        and not bare_repo_match
    ):
        raise RuntimeError(
            f"Ollama model {wanted!r} is not pulled (available: {sorted(available)}). "
            f"Run: ollama pull {wanted}"
        )


def build_embeddings(
    *,
    api_key: SecretStr | str | None = None,
    model: str | None = None,
    output_dimensionality: int | None = None,
    provider: Literal["ollama", "gemini"] | None = None,
    base_url: str | None = None,
) -> Embeddings:
    """Build the active embeddings client (`ollama` local multimodal | `gemini` legacy cloud).

    Defaults come from `settings.embedding_provider` (`EMBEDDING_PROVIDER`).
    Local Ollama construction performs no network I/O — call
    `acheck_embedding_provider()` at startup/ingestion boundaries to fail fast.
    """
    resolved_provider = provider or settings.embedding_provider
    resolved_dims = output_dimensionality or settings.embedding_dims
    if resolved_provider == "ollama":
        if resolved_dims != 768:
            raise ValueError(
                f"Ollama EmbeddingGemma 2 returns a native 768 dims; "
                f"got EMBEDDING_DIMS/output_dimensionality={resolved_dims}."
            )
        return OllamaMultimodalEmbeddings(
            model=model or settings.embedding_model,
            base_url=base_url or settings.ollama_base_url,
            dimensions=resolved_dims,
            timeout=settings.ollama_embedding_timeout_seconds,
            keep_alive=settings.ollama_keep_alive,
        )
    return GoogleGenerativeAIEmbeddings(
        model=model or settings.embedding_model,
        google_api_key=_resolve_secret_key(
            api_key,
            env_name="GEMINI_API_KEY",
            fallback=settings.require_gemini_api_key,
        ),
        output_dimensionality=resolved_dims,
    )


def build_embeddings_or_none() -> Embeddings | None:
    """Build embeddings when the configured provider is usable, else `None` (FTS-only retrieval)."""
    if not settings.has_embedding_provider:
        return None
    return build_embeddings()


# =====================================================================
# 3. THREE CLEAN CHAT LLM BUILDERS (`gemini` | `tokenharbor` | `opencode`)
# =====================================================================


def _supports_custom_temperature(model_name: str) -> bool:
    """Return False for Gemini 4 models that enforce fixed sampling defaults."""
    return "gemini-4" not in model_name.lower()


def _supports_explicit_context_cache(model_name: str) -> bool:
    """Return False for Gemini 4 models that do not support explicit `caches.create`."""
    return "gemini-4" not in model_name.lower()


def _build_gemini_chat_llm(
    *,
    resolved_model: str,
    api_key: SecretStr | str | None,
    temperature: float,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None = None,
    thinking_budget: int | None = None,
    cached_content: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Provider 1: Native Google Gemini (`ChatGoogleGenerativeAI`)."""
    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "google_api_key": _resolve_secret_key(
            api_key,
            env_name="GEMINI_API_KEY",
            fallback=settings.require_gemini_api_key,
        ),
        "timeout": max(10.0, timeout) if timeout is not None else settings.llm_timeout_seconds,
    }
    if _supports_custom_temperature(resolved_model):
        kwargs["temperature"] = temperature
    if reasoning_effort == "none":
        kwargs["thinking_budget"] = 0
    elif reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    elif thinking_budget is not None:
        kwargs["thinking_budget"] = thinking_budget
    if cached_content is not None:
        kwargs["cached_content"] = cached_content
    return ChatGoogleGenerativeAI(**kwargs)


def _build_tokenharbor_chat_llm(
    *,
    resolved_model: str,
    api_key: SecretStr | str | None,
    base_url: str | None,
    temperature: float,
    timeout: float | None,
) -> ChatOpenAI:
    """Provider 2: TokenHarbor (`ChatOpenAI` pointed at `TOKENHARBOR_BASE_URL`)."""
    resolved_base_url = (base_url or settings.tokenharbor_base_url or "").strip()
    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "api_key": _resolve_secret_key(
            api_key,
            env_name="TOKENHARBOR_API_KEY",
            fallback=settings.require_tokenharbor_api_key,
        ),
        "temperature": temperature,
        "timeout": timeout if timeout is not None else settings.llm_timeout_seconds,
    }
    if resolved_base_url:
        kwargs["base_url"] = resolved_base_url
    return ChatOpenAI(**kwargs)


def _build_opencode_chat_llm(
    *,
    tier: LLMTier,
    resolved_model: str,
    api_key: SecretStr | str | None,
    base_url: str | None,
    temperature: float,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None = None,
) -> ChatOpenAI:
    """Provider 3: Opencode (`ChatOpenAI` with `use_responses_api=False` and `reasoning_effort`)."""
    resolved_base_url = (base_url or "").strip() or settings.require_opencode_base_url()
    tier_default = (
        settings.opencode_fast_reasoning_effort
        if tier == "fast"
        else settings.opencode_pro_reasoning_effort
    )
    configured_effort = (tier_default or "none").strip().lower()
    if configured_effort == "auto":
        effective_effort = reasoning_effort or "none"
    else:
        effective_effort = configured_effort
    return ChatOpenAI(
        model=resolved_model,
        base_url=resolved_base_url,
        api_key=_resolve_secret_key(
            api_key,
            env_name="OPENCODE_API_KEY",
            fallback=settings.require_opencode_api_key,
        ),
        use_responses_api=False,
        reasoning_effort=effective_effort,
        temperature=temperature,
        timeout=timeout if timeout is not None else settings.llm_timeout_seconds,
    )


def _build_chat_llm(
    tier: LLMTier,
    *,
    provider: LLMProvider | None = None,
    model: str | None = None,
    api_key: SecretStr | str | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
    timeout: float | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    thinking_budget: int | None = None,
    cached_content: str | None = None,
    use_fallback: bool = True,
) -> Runnable[Any, Any]:
    """Internal dispatcher routing `fast` / `pro` tiers to the active provider with Opencode fallback."""
    resolved_provider = _resolve_provider(provider, cached_content=cached_content)
    resolved_model = model or get_active_chat_model_name(tier, provider=resolved_provider)

    primary: ChatGoogleGenerativeAI | ChatOpenAI
    if resolved_provider == "gemini":
        primary = _build_gemini_chat_llm(
            resolved_model=resolved_model,
            api_key=api_key,
            temperature=temperature,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            thinking_budget=thinking_budget,
            cached_content=cached_content,
        )
    elif resolved_provider == "tokenharbor":
        primary = _build_tokenharbor_chat_llm(
            resolved_model=resolved_model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            timeout=timeout,
        )
    else:
        return _build_opencode_chat_llm(
            tier=tier,
            resolved_model=resolved_model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
        )

    # Attach Opencode (matching fast/pro tier) as automatic fallback when configured.
    # Skip fallback on Gemini explicit-cache calls (`cached_content` delta prompts depend on the cache).
    if use_fallback and cached_content is None and settings.has_opencode_llm:
        opencode_fallback = _build_opencode_chat_llm(
            tier=tier,
            resolved_model=get_active_chat_model_name(tier, provider="opencode"),
            api_key=None,
            base_url=None,
            temperature=temperature,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
        )
        return primary.with_fallbacks([opencode_fallback])
    return primary


def build_fast_llm(
    *,
    api_key: SecretStr | str | None = None,
    model: str | None = None,
    provider: LLMProvider | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
    top_p: float | None = None,
    max_completion_tokens: int | None = None,
    seed: int | None = None,
    thinking_budget: int | None = 0,
    reasoning_effort: ReasoningEffort | None = None,
    timeout: float | None = 15.0,
    cached_content: str | None = None,
    use_fallback: bool = True,
) -> Runnable[Any, Any]:
    """Build the fast low-latency LLM (`coupled_intake`, `grader`, CaMeL extraction)."""
    _ = (top_p, max_completion_tokens, seed)
    return _build_chat_llm(
        "fast",
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
        thinking_budget=thinking_budget,
        cached_content=cached_content,
        use_fallback=use_fallback,
    )


def build_pro_llm(
    *,
    api_key: SecretStr | str | None = None,
    model: str | None = None,
    provider: LLMProvider | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
    top_p: float | None = None,
    max_completion_tokens: int | None = None,
    seed: int | None = None,
    reasoning_effort: ReasoningEffort = "medium",
    timeout: float | None = 30.0,
    cached_content: str | None = None,
    use_fallback: bool = True,
) -> Runnable[Any, Any]:
    """Build the frontier reasoning/synthesis LLM (`Planner`, `Answer`, Report DAG)."""
    _ = (top_p, max_completion_tokens, seed)
    return _build_chat_llm(
        "pro",
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
        cached_content=cached_content,
        use_fallback=use_fallback,
    )


# =====================================================================
# 4. STRUCTURED OUTPUTS, TELEMETRY & COST ACCOUNTING
# =====================================================================


def build_structured_llm(
    llm: ChatGoogleGenerativeAI | ChatOpenAI | Any,
    schema: type[SchemaT],
    *,
    include_raw: bool = False,
) -> Runnable[Any, Any]:
    """Bind a Pydantic schema using `method="json_schema"` for reliable structured output."""
    try:
        return llm.with_structured_output(schema, method="json_schema", include_raw=include_raw)
    except TypeError:
        return llm.with_structured_output(schema, include_raw=include_raw)


def unwrap_structured_output(
    result: Any,
    schema: type[SchemaT],
) -> tuple[SchemaT, dict[str, int]]:
    """Extract `(parsed_model, usage_dict)` uniformly from raw or direct structured output."""
    usage: dict[str, int] = {}
    parsed_obj = result

    if isinstance(result, dict) and "parsed" in result and "raw" in result:
        raw_msg = result.get("raw")
        parsed_obj = result.get("parsed")
        parsing_err = result.get("parsing_error")
        if parsed_obj is None and parsing_err is not None:
            raise (
                parsing_err if isinstance(parsing_err, Exception) else ValueError(str(parsing_err))
            )

        meta = getattr(raw_msg, "usage_metadata", None)
        if isinstance(meta, dict):
            in_tok = int(meta.get("input_tokens") or 0)
            out_tok = int(meta.get("output_tokens") or 0)
            tot_tok = int(meta.get("total_tokens") or (in_tok + out_tok))
            in_details = meta.get("input_token_details") or {}
            cache_read = int(in_details.get("cache_read") or meta.get("cache_read_tokens") or 0)
            cache_write = int(
                in_details.get("cache_creation") or meta.get("cache_write_tokens") or 0
            )
            usage = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": tot_tok,
                "cache_read_tokens": cache_read,
                "cache_write_tokens": cache_write,
            }
    else:
        meta = getattr(result, "usage_metadata", None)
        if isinstance(meta, dict):
            in_tok = int(meta.get("input_tokens") or 0)
            out_tok = int(meta.get("output_tokens") or 0)
            usage = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": int(meta.get("total_tokens") or (in_tok + out_tok)),
                "cache_read_tokens": int(meta.get("cache_read_tokens") or 0),
                "cache_write_tokens": int(meta.get("cache_write_tokens") or 0),
            }

    model_inst = parsed_obj if isinstance(parsed_obj, schema) else schema.model_validate(parsed_obj)
    return model_inst, usage


# Conservative USD per-1M token list-price rates for Gemini telemetry cost accounting
_GEMINI_RATES_PER_M: dict[str, tuple[float, float]] = {
    "flash": (0.15, 0.60),
    "pro": (1.25, 10.00),
}


def estimate_gemini_cost_usd(model_name: str, usage: dict[str, int]) -> float:
    """Estimate USD cost for a single Gemini node call (`$0.0` for `:free` or non-Gemini models)."""
    if not usage:
        return 0.0
    low = model_name.lower()
    if ":free" in low or ("gemini" not in low and "neon" not in low):
        return 0.0
    in_rate, out_rate = (
        _GEMINI_RATES_PER_M["pro"]
        if "pro" in low or "neon" in low
        else _GEMINI_RATES_PER_M["flash"]
    )
    in_tok = max(0, int(usage.get("input_tokens", 0)))
    cache_read = max(0, min(in_tok, int(usage.get("cache_read_tokens", 0))))
    cache_write = max(0, int(usage.get("cache_write_tokens", 0)))
    uncached_in = max(0, in_tok - cache_read)
    standalone_cache_write = cache_write if in_tok == 0 else 0
    out_tok = max(0, int(usage.get("output_tokens", 0)))
    cost = (
        ((uncached_in + standalone_cache_write) / 1_000_000.0) * in_rate
        + (cache_read / 1_000_000.0) * (in_rate * 0.25)
        + (out_tok / 1_000_000.0) * out_rate
    )
    return round(cost, 6)


# =====================================================================
# 5. GEMINI EXPLICIT CONTEXT CACHE MANAGER (`client.aio.caches`)
# =====================================================================


class ExplicitCacheHandle(BaseModel):
    """Metadata handle returned when creating a Gemini Explicit Context Cache."""

    name: str
    model: str
    cache_write_tokens: int = 0


class ExplicitCacheManagerProtocol(Protocol):
    """Protocol for lifecycle management of Gemini Explicit Context Caches (Spec §6.4.3)."""

    async def acreate(
        self,
        *,
        system_instruction: str,
        shared_context: str,
        display_name: str,
        model: str | None = None,
        ttl_seconds: int | None = None,
    ) -> ExplicitCacheHandle | None: ...

    async def adelete(self, cache_name: str) -> None: ...


class GeminiExplicitCacheManager:
    """Production Gemini Explicit Context Cache lifecycle wrapper (`client.aio.caches`)."""

    def __init__(self, *, api_key: SecretStr | str | None = None) -> None:
        self._api_key = api_key
        self._llms_by_model: dict[str, ChatGoogleGenerativeAI] = {}

    def _get_client_llm(self, model_name: str) -> ChatGoogleGenerativeAI:
        llm = self._llms_by_model.get(model_name)
        if llm is None:
            llm = _build_gemini_chat_llm(
                resolved_model=model_name,
                api_key=self._api_key,
                temperature=0.0,
                timeout=30.0,
            )
            self._llms_by_model[model_name] = llm
        return llm

    async def acreate(
        self,
        *,
        system_instruction: str,
        shared_context: str,
        display_name: str,
        model: str | None = None,
        ttl_seconds: int | None = None,
    ) -> ExplicitCacheHandle | None:
        if settings.active_llm_provider != "gemini" and self._api_key is None:
            return None
        target_model = model or settings.gemini_pro_model
        if not _supports_explicit_context_cache(target_model):
            logger.debug(
                "Skipping explicit context cache for %s (not supported by model); using inline prefix.",
                target_model,
            )
            return None
        ttl = ttl_seconds if ttl_seconds is not None else settings.report_cache_ttl_seconds
        llm = self._get_client_llm(target_model)
        try:
            cached = await llm.client.aio.caches.create(
                model=target_model,
                config={
                    "display_name": display_name[:120],
                    "ttl": f"{int(ttl)}s",
                    "system_instruction": system_instruction,
                    "contents": [shared_context],
                },
            )
            cache_name = str(getattr(cached, "name", "") or "")
            if not cache_name:
                return None
            um = getattr(cached, "usage_metadata", None)
            tok_count = int(getattr(um, "total_token_count", 0) or 0) if um is not None else 0
            return ExplicitCacheHandle(
                name=cache_name,
                model=target_model,
                cache_write_tokens=tok_count,
            )
        except Exception as exc:  # noqa: BLE001 - graceful fallback when < min cache tokens
            logger.info(
                "Explicit context cache creation skipped/degraded (%s: %s); falling back to inline prefix.",
                type(exc).__name__,
                exc,
            )
            return None

    async def adelete(self, cache_name: str) -> None:
        """Delete an Explicit Context Cache resource best-effort inside a `finally` block."""
        if not cache_name:
            return
        if settings.active_llm_provider != "gemini" and self._api_key is None:
            return
        try:
            llm = self._get_client_llm(settings.gemini_pro_model)
            await llm.client.aio.caches.delete(name=cache_name)
        except Exception as exc:  # noqa: BLE001 - cleanup must never mask report results
            logger.debug("Explicit context cache delete skipped for %s: %s", cache_name, exc)
