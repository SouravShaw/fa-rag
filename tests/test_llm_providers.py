"""Unit tests for the 3-provider fast/pro LLM architecture with Opencode automatic fallback."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from langchain_core.runnables.fallbacks import RunnableWithFallbacks
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from fa_rag.config import settings
from fa_rag.llm import (
    build_fast_llm,
    build_pro_llm,
    get_active_chat_model_name,
)


@pytest.fixture
def llm_settings() -> Iterator[None]:
    fields = (
        "llm_provider",
        "gemini_api_key",
        "gemini_fast_model",
        "gemini_pro_model",
        "tokenharbor_api_key",
        "tokenharbor_base_url",
        "tokenharbor_fast_model",
        "tokenharbor_pro_model",
        "opencode_api_key",
        "opencode_base_url",
        "opencode_fast_model",
        "opencode_pro_model",
        "opencode_fast_reasoning_effort",
        "opencode_pro_reasoning_effort",
    )
    orig = {f: getattr(settings, f) for f in fields}
    try:
        yield
    finally:
        for f, v in orig.items():
            setattr(settings, f, v)


def test_switch_to_gemini_fast_and_pro_without_fallback(llm_settings: None) -> None:
    settings.llm_provider = "gemini"
    settings.gemini_api_key = SecretStr("gem-key")
    settings.gemini_fast_model = "gemini-3.8-flash"
    settings.gemini_pro_model = "gemini-2.5-pro"
    settings.opencode_base_url = None
    settings.opencode_api_key = None

    assert settings.active_llm_provider == "gemini"
    assert get_active_chat_model_name("fast") == "gemini-3.8-flash"
    assert get_active_chat_model_name("pro") == "gemini-2.5-pro"

    fast = build_fast_llm()
    pro = build_pro_llm()
    assert isinstance(fast, ChatGoogleGenerativeAI)
    assert isinstance(pro, ChatGoogleGenerativeAI)
    assert fast.model == "gemini-3.8-flash"
    assert pro.model == "gemini-2.5-pro"


def test_gemini_and_tokenharbor_fallback_to_opencode_per_tier(llm_settings: None) -> None:
    settings.gemini_api_key = SecretStr("gem-key")
    settings.gemini_fast_model = "gemini-3.8-flash"
    settings.gemini_pro_model = "gemini-2.5-pro"
    settings.tokenharbor_api_key = SecretStr("th-key")
    settings.tokenharbor_base_url = "https://tokenharbor.ai/v1"
    settings.tokenharbor_fast_model = "mimo-v2.6-flash:free"
    settings.tokenharbor_pro_model = "qwen-3-pro:free"
    settings.opencode_base_url = "https://opencode.example.com/v1"
    settings.opencode_api_key = SecretStr("oc-key")
    settings.opencode_fast_model = "deepseek-v4.1-flash"
    settings.opencode_pro_model = "deepseek-v4.1-pro"
    settings.opencode_fast_reasoning_effort = "none"
    settings.opencode_pro_reasoning_effort = "none"

    # 1. Gemini -> Opencode fallback (matching fast/pro tiers)
    settings.llm_provider = "gemini"
    g_fast = build_fast_llm()
    assert isinstance(g_fast, RunnableWithFallbacks)
    assert isinstance(g_fast.runnable, ChatGoogleGenerativeAI)
    assert g_fast.runnable.model == "gemini-3.8-flash"
    assert len(g_fast.fallbacks) == 1
    assert isinstance(g_fast.fallbacks[0], ChatOpenAI)
    assert g_fast.fallbacks[0].model_name == "deepseek-v4.1-flash"
    assert g_fast.fallbacks[0].use_responses_api is False
    assert g_fast.fallbacks[0].reasoning_effort == "none"

    g_pro = build_pro_llm()
    assert isinstance(g_pro, RunnableWithFallbacks)
    assert isinstance(g_pro.runnable, ChatGoogleGenerativeAI)
    assert g_pro.runnable.model == "gemini-2.5-pro"
    assert isinstance(g_pro.fallbacks[0], ChatOpenAI)
    assert g_pro.fallbacks[0].model_name == "deepseek-v4.1-pro"

    # Explicit-cache Gemini calls skip uncached fallback so delta prompts never lose cache context
    g_cached = build_pro_llm(cached_content="cachedContents/abc")
    assert isinstance(g_cached, ChatGoogleGenerativeAI)
    assert g_cached.cached_content == "cachedContents/abc"

    # `use_fallback=False` opts out cleanly
    assert isinstance(build_fast_llm(use_fallback=False), ChatGoogleGenerativeAI)

    # 2. TokenHarbor -> Opencode fallback (matching fast/pro tiers)
    settings.llm_provider = "tokenharbor"
    th_fast = build_fast_llm()
    assert isinstance(th_fast, RunnableWithFallbacks)
    assert isinstance(th_fast.runnable, ChatOpenAI)
    assert th_fast.runnable.model_name == "mimo-v2.6-flash:free"
    assert th_fast.runnable.openai_api_base == "https://tokenharbor.ai/v1"
    assert th_fast.fallbacks[0].model_name == "deepseek-v4.1-flash"
    assert th_fast.fallbacks[0].openai_api_base == "https://opencode.example.com/v1"

    th_pro = build_pro_llm()
    assert isinstance(th_pro, RunnableWithFallbacks)
    assert th_pro.runnable.model_name == "qwen-3-pro:free"
    assert th_pro.fallbacks[0].model_name == "deepseek-v4.1-pro"


def test_switch_to_opencode_fast_and_pro_no_self_fallback(llm_settings: None) -> None:
    settings.llm_provider = "opencode"
    settings.opencode_base_url = "https://opencode.example.com/v1"
    settings.opencode_api_key = SecretStr("oc-key")
    settings.opencode_fast_model = "deepseek-v4.1-flash"
    settings.opencode_pro_model = "deepseek-v4.1-pro"
    settings.opencode_fast_reasoning_effort = "none"
    settings.opencode_pro_reasoning_effort = "none"

    assert settings.active_llm_provider == "opencode"
    assert get_active_chat_model_name("fast") == "deepseek-v4.1-flash"
    assert get_active_chat_model_name("pro") == "deepseek-v4.1-pro"

    fast = build_fast_llm()
    pro = build_pro_llm(reasoning_effort="low")
    assert isinstance(fast, ChatOpenAI)
    assert isinstance(pro, ChatOpenAI)
    assert fast.model_name == "deepseek-v4.1-flash"
    assert fast.use_responses_api is False
    assert fast.reasoning_effort == "none"
    assert pro.model_name == "deepseek-v4.1-pro"
    assert pro.use_responses_api is False
    assert pro.reasoning_effort == "none"

    # Independent pro reasoning effort when enabled
    settings.opencode_pro_reasoning_effort = "medium"
    assert build_pro_llm().reasoning_effort == "medium"

    # "auto" forwards caller reasoning_effort on pro tier
    settings.opencode_pro_reasoning_effort = "auto"
    assert build_pro_llm(reasoning_effort="low").reasoning_effort == "low"


def test_per_call_provider_override_and_missing_key_errors(llm_settings: None) -> None:
    settings.llm_provider = "gemini"
    settings.gemini_api_key = SecretStr("gem-key")
    settings.tokenharbor_api_key = SecretStr("th-key")
    settings.opencode_base_url = None
    settings.opencode_api_key = None

    th_fast = build_fast_llm(provider="tokenharbor", model="mimo-v2.6-flash:free")
    assert isinstance(th_fast, ChatOpenAI)
    assert th_fast.model_name == "mimo-v2.6-flash:free"

    with pytest.raises(RuntimeError, match="OPENCODE_BASE_URL"):
        build_pro_llm(provider="opencode")

    # Cross-verification edge cases: case-insensitive LLM_PROVIDER, key whitespace trimming, Gemini reasoning_effort="none"
    from fa_rag.config import Settings

    s_upper = Settings(_env_file=None, llm_provider="  OpenCode  ")  # type: ignore[arg-type]
    assert s_upper.llm_provider == "opencode"

    g_no_think = build_pro_llm(provider="gemini", api_key="  gem-trimmed  ", reasoning_effort="none")
    assert isinstance(g_no_think, ChatGoogleGenerativeAI)
    assert g_no_think.thinking_budget == 0
    assert g_no_think.google_api_key.get_secret_value() == "gem-trimmed"
