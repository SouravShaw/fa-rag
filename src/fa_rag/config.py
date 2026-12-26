"""
Application configuration and secret management.

Design invariants (v2.6):
- Sensitive credentials (PostgreSQL DSNs and Gemini API keys) are NEVER hardcoded
  in source files; they must come from `.env` or process environment variables and
  are wrapped in Pydantic `SecretStr` so accidental `repr()`/`str()` logging never
  exposes raw passwords or API keys.
- `require_database_url()` and `require_gemini_api_key()` fail fast only when an
  operation actually needs a DB connection or Gemini call, allowing offline commands
  (such as `--help`, unit tests, and local Varsity/lecture chunking) to run without
  requiring live credentials.

Example:
    >>> from fa_rag.config import settings
    >>> settings.embedding_dims
    768
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings loaded from `.env` and environment variables.

    All credential fields use Pydantic `SecretStr` so `repr(settings)` masks
    secrets in logs and tracebacks. Call `require_database_url()` or
    `require_gemini_api_key()` at runtime boundaries that actually need them.

    Example:
        >>> s = Settings(_env_file=None)
        >>> s.gemini_fast_model
        'gemini-3.8-flash'
    """

    # Ignore unrelated env vars so shell/CI environments don't fail startup.
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ------------------------------------------------------------------
    # Database Connections (loaded strictly from .env / environment)
    # ------------------------------------------------------------------
    # Primary read/write DSN used by ETL/ingestion scripts and migrations.
    database_url: SecretStr | None = None
    # Least-privilege read-only PostgreSQL role DSN used by Agent tools & MCP server.
    database_readonly_url: SecretStr | None = None

    # ------------------------------------------------------------------
    # Chat LLM Provider Selection (`gemini` | `tokenharbor` | `opencode`)
    # ------------------------------------------------------------------
    # Switch between the 3 chat providers with one env var (`LLM_PROVIDER`).
    # `auto` is accepted for backwards compatibility and selects the first
    # configured provider (`gemini` -> `tokenharbor` -> `opencode`).
    llm_provider: Literal["gemini", "tokenharbor", "opencode", "auto"] = "gemini"
    llm_timeout_seconds: float = 120.0

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_llm_provider(cls, value: object) -> object:
        """Normalize `.env` casing/whitespace (`GEMINI`, `TokenHarbor`, `Opencode`)."""
        return value.strip().lower() if isinstance(value, str) else value

    # ------------------------------------------------------------------
    # 1. Google Gemini (Native Chat + Explicit Context Caching)
    # ------------------------------------------------------------------
    gemini_api_key: SecretStr | None = None
    gemini_fast_model: str = "gemini-3.8-flash"
    gemini_pro_model: str = "gemini-3.8-flash"

    # ------------------------------------------------------------------
    # 1b. Embeddings (`ollama` local multimodal | `gemini` legacy cloud)
    # ------------------------------------------------------------------
    # Switch with `EMBEDDING_PROVIDER=ollama | gemini` in `.env`. The chat LLM
    # provider (`LLM_PROVIDER`) is independent: local Ollama embeddings need no
    # API key, while `gemini` embeddings reuse `GEMINI_API_KEY`.
    embedding_provider: Literal["ollama", "gemini"] = "ollama"
    # Ollama tag for the unified text+image EmbeddingGemma 2 model (768 dims).
    embedding_model: str = "embeddinggemma-2:440m"
    # Internal PostgreSQL vector-space lock tag (`chunk_embeddings.embedding_version`).
    # Not sent to any embedding API; bump this whenever `embedding_dims`, the
    # model, or the prompt-prefix formatting changes so vector spaces never mix.
    embedding_version: str = "v1_eg2_440m_768_multimodal"
    # Native output dimensionality of the active embedding model.
    embedding_dims: int = 768
    # Local Ollama daemon (loopback only; no auth required).
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_keep_alive: str = "30m"
    ollama_embedding_timeout_seconds: float = 120.0
    # Render & embed 1-page images for single-page `visual`/`table` filing chunks.
    embed_page_images: bool = True

    @field_validator("embedding_provider", mode="before")
    @classmethod
    def _normalize_embedding_provider(cls, value: object) -> object:
        """Normalize `.env` casing/whitespace (`OLLAMA`, `Gemini`)."""
        return value.strip().lower() if isinstance(value, str) else value

    # ------------------------------------------------------------------
    # 2. TokenHarbor (OpenAI-compatible endpoint)
    # ------------------------------------------------------------------
    tokenharbor_api_key: SecretStr | None = None
    tokenharbor_base_url: str = "https://tokenharbor.ai/v1"
    tokenharbor_fast_model: str = "mimo-v2.6-flash:free"
    tokenharbor_pro_model: str = "mimo-v2.6-flash:free"

    # ------------------------------------------------------------------
    # 3. Opencode (OpenAI-compatible Chat Completions: use_responses_api=False)
    # ------------------------------------------------------------------
    opencode_api_key: SecretStr | None = None
    opencode_base_url: str | None = None
    opencode_fast_model: str = "deepseek-v4.1-flash"
    opencode_pro_model: str = "deepseek-v4.1-flash"
    # Per-tier reasoning effort (`"none"` disables thinking; set `"low"`/`"medium"`/`"high"` or `"auto"`).
    opencode_fast_reasoning_effort: str = "none"
    opencode_pro_reasoning_effort: str = "none"
    # Control-plane LLM timeouts (allow cold-TLS + Gemini structured-output headroom in CLI;
    # zero-retry timeout degradation still fires immediately if exceeded; CI chaos tests override).
    intake_timeout_seconds: float = 60.0
    answer_timeout_seconds: float = 90.0
    # CRAG-style relevance floor for `Learn` lane when FTS returns 0 hits (triggers honest S0).
    min_concept_vector_score: float = 0.55
    # Bounded LRU cache cap for `Learn` concept retrieval in long-running FastAPI workers.
    concepts_cache_maxsize: int = 256

    # ------------------------------------------------------------------
    # Local Filesystem Paths & Crawl Targets
    # ------------------------------------------------------------------
    data_dir: Path = Path("data")
    # Zerodha Varsity modules crawled into the unified `concepts` RAG collection.
    # Can be overridden in `.env` as a JSON array: VARSITY_MODULE_URLS='["...","..."]'
    varsity_module_urls: list[str] = Field(
        default_factory=lambda: [
            "https://zerodha.com/varsity/module/fundamental-analysis/",
            "https://zerodha.com/varsity/module/sector-analysis/",
        ]
    )
    lectures_dir: Path = Path("data/lectures")
    filings_dir: Path = Path("data/filings")
    migrations_dir: Path = Path("db/migrations")

    # ------------------------------------------------------------------
    # Phase 2 & Phase 3 Retrieval, Reranker, Planner & Local MCP Settings
    # ------------------------------------------------------------------
    reranker_provider: str = "heuristic"  # 'heuristic' | 'local_http' | 'cohere' | 'voyage'
    reranker_base_url: str | None = None  # e.g. 'http://127.0.0.1:8085/v1/rerank' for llama-server
    reranker_api_key: SecretStr | None = None
    reranker_model: str = "rerank-v3.5"
    reranker_timeout_seconds: float = 6.0
    grader_pass_threshold: float = 0.62
    grader_borderline_threshold: float = 0.28
    planner_max_tool_calls: int = 12
    research_timeout_seconds: float = 15.0
    planner_synthesis_reserve_seconds: float = 3.5
    mcp_bearer_token: SecretStr | None = None

    # ------------------------------------------------------------------
    # Phase 4 Explicitly Cached QGLP Report DAG Settings
    # ------------------------------------------------------------------
    report_cache_ttl_seconds: int = 300
    report_section_concurrency: int = 1
    report_section_timeout_seconds: float = 240.0
    report_total_timeout_seconds: float = 1200.0
    default_user_id: str = "poc_default"

    # ------------------------------------------------------------------
    # Live External Providers (Trusted News & NSE Intraday Quotes)
    # ------------------------------------------------------------------
    enable_live_news: bool = True
    news_timeout_seconds: float = 4.0
    enable_live_quotes: bool = True
    live_quote_timeout_seconds: float = 3.5
    live_quote_cache_ttl_seconds: int = 60

    @property
    def varsity_base_url(self) -> str:
        """Primary Varsity module URL (backwards-compatible alias for `varsity_module_urls[0]`).

        Example:
            >>> settings.varsity_base_url
            'https://zerodha.com/varsity/module/fundamental-analysis/'
        """
        return self.varsity_module_urls[0]

    def require_database_url(self, *, readonly: bool = False) -> str:
        """Return the raw PostgreSQL DSN or raise an actionable error if unconfigured.

        Args:
            readonly: When True, read `DATABASE_READONLY_URL` instead of `DATABASE_URL`
                so agent query tools run under a least-privilege PostgreSQL role.

        Returns:
            Non-empty PostgreSQL connection string.

        Raises:
            RuntimeError: If the requested environment variable is unset or blank.

        Example:
            >>> dsn = settings.require_database_url(readonly=True)  # doctest: +SKIP
        """
        secret = self.database_readonly_url if readonly else self.database_url
        env_name = "DATABASE_READONLY_URL" if readonly else "DATABASE_URL"
        # Reject whitespace-only placeholders (e.g., `DATABASE_URL=""`) as unconfigured.
        if secret is None or not secret.get_secret_value().strip():
            raise RuntimeError(
                f"{env_name} is not configured. Set it in your .env file or environment."
            )
        return secret.get_secret_value()

    def require_gemini_api_key(self) -> str:
        """Return the Gemini API key or raise an actionable error if unconfigured.

        Returns:
            Non-empty Gemini API key string.

        Raises:
            RuntimeError: If `GEMINI_API_KEY` is unset or blank.

        Example:
            >>> api_key = settings.require_gemini_api_key()  # doctest: +SKIP
        """
        # Reject whitespace-only placeholders so missing keys fail before HTTP calls.
        if self.gemini_api_key is None or not self.gemini_api_key.get_secret_value().strip():
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set it in your .env file or environment."
            )
        return self.gemini_api_key.get_secret_value().strip()

    @property
    def has_gemini_llm(self) -> bool:
        """Return True when `GEMINI_API_KEY` is configured."""
        return bool(
            self.gemini_api_key is not None and self.gemini_api_key.get_secret_value().strip()
        )

    @property
    def has_embedding_provider(self) -> bool:
        """Return True when the configured embedding provider is usable.

        Local Ollama needs no credential (reachability is verified separately by
        `fa_rag.llm.acheck_embedding_provider`); Gemini embeddings need a key.
        """
        if self.embedding_provider == "ollama":
            return bool(self.ollama_base_url and self.ollama_base_url.strip())
        return self.has_gemini_llm

    @property
    def has_tokenharbor_llm(self) -> bool:
        """Return True when `TOKENHARBOR_API_KEY` is configured."""
        return bool(
            self.tokenharbor_api_key is not None
            and self.tokenharbor_api_key.get_secret_value().strip()
        )

    @property
    def has_opencode_llm(self) -> bool:
        """Return True when both `OPENCODE_BASE_URL` and `OPENCODE_API_KEY` are configured."""
        return bool(
            self.opencode_base_url
            and self.opencode_base_url.strip()
            and self.opencode_api_key is not None
            and self.opencode_api_key.get_secret_value().strip()
        )

    @property
    def active_llm_provider(self) -> Literal["gemini", "tokenharbor", "opencode", "none"]:
        """Resolve the active chat LLM provider (`gemini` | `tokenharbor` | `opencode` | `none`)."""
        if self.llm_provider == "gemini":
            return "gemini" if self.has_gemini_llm else "none"
        if self.llm_provider == "tokenharbor":
            return "tokenharbor" if self.has_tokenharbor_llm else "none"
        if self.llm_provider == "opencode":
            return "opencode" if self.has_opencode_llm else "none"
        if self.has_gemini_llm:
            return "gemini"
        if self.has_tokenharbor_llm:
            return "tokenharbor"
        if self.has_opencode_llm:
            return "opencode"
        return "none"

    @property
    def has_chat_llm(self) -> bool:
        """Return True when the active chat LLM provider has valid credentials configured."""
        return self.active_llm_provider != "none"

    def require_tokenharbor_api_key(self) -> str:
        """Return the TokenHarbor API key or raise an actionable error if unconfigured."""
        if (
            self.tokenharbor_api_key is None
            or not self.tokenharbor_api_key.get_secret_value().strip()
        ):
            raise RuntimeError(
                "TOKENHARBOR_API_KEY is not configured. Set it in your .env file or environment."
            )
        return self.tokenharbor_api_key.get_secret_value().strip()

    def require_opencode_api_key(self) -> str:
        """Return the Opencode API key or raise an actionable error if unconfigured."""
        if self.opencode_api_key is None or not self.opencode_api_key.get_secret_value().strip():
            raise RuntimeError(
                "OPENCODE_API_KEY is not configured. Set it in your .env file or environment."
            )
        return self.opencode_api_key.get_secret_value().strip()

    def require_opencode_base_url(self) -> str:
        """Return the Opencode base URL or raise an actionable error if unconfigured."""
        if not self.opencode_base_url or not self.opencode_base_url.strip():
            raise RuntimeError(
                "OPENCODE_BASE_URL is not configured. Set it in your .env file or environment."
            )
        return self.opencode_base_url.strip()


# Module-level singleton read once at import time; safe to import without live credentials.
settings = Settings()
