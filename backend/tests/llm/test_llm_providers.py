"""Tests for provider switching in the model-agnostic LLM client."""

import importlib.util
from unittest.mock import patch

import pytest

from backend.llm import llm_client
from backend.llm.llm_client import LLMClient


# ---------------------------------------------------------------------------
# Mocked init_chat_model: verify every provider spec is forwarded correctly
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "spec, expected_model, expected_provider",
    [
        ("deepseek:deepseek-chat", "deepseek-chat", "deepseek"),
        ("google_genai:gemini-2.5-flash", "gemini-2.5-flash", "google_genai"),
        ("gemini-2.5-flash", "gemini-2.5-flash", "google_genai"),
        ("openai:gpt-4o", "gpt-4o", "openai"),
        ("anthropic:claude-3-5-sonnet-latest", "claude-3-5-sonnet-latest", "anthropic"),
        ("gpt-4o", "gpt-4o", None),
    ],
)
def test_client_forwards_provider_and_model_to_init_chat_model(
    spec, expected_model, expected_provider
):
    with patch.object(llm_client, "init_chat_model") as mock_init:
        mock_init.return_value = object()
        client = LLMClient(spec, 0.3, "fake-key")

    mock_init.assert_called_once_with(
        model=expected_model,
        model_provider=expected_provider,
        temperature=0.3,
        api_key="fake-key",
        timeout=60,
        max_retries=2,
    )
    assert client.model == spec
    assert client.temp == 0.3
    assert client.api_key == "fake-key"


def test_switching_between_multiple_providers_uses_each_providers_args():
    """Simulate a user switching providers during one session."""
    sequence = [
        ("deepseek:deepseek-chat", 0.2, "deepseek-key"),
        ("google_genai:gemini-2.5-flash", 0.5, "gemini-key"),
        ("openai:gpt-4o", 0.7, "openai-key"),
        ("deepseek:deepseek-chat", 0.0, "deepseek-key-2"),
    ]

    created = []
    with patch.object(llm_client, "init_chat_model") as mock_init:
        mock_init.side_effect = lambda **kwargs: created.append(kwargs) or object()
        clients = [LLMClient(model, temp, key) for model, temp, key in sequence]

    assert len(clients) == len(sequence)
    assert [c["model_provider"] for c in created] == [
        "deepseek",
        "google_genai",
        "openai",
        "deepseek",
    ]
    assert [c["model"] for c in created] == [
        "deepseek-chat",
        "gemini-2.5-flash",
        "gpt-4o",
        "deepseek-chat",
    ]
    assert [c["api_key"] for c in created] == [
        "deepseek-key",
        "gemini-key",
        "openai-key",
        "deepseek-key-2",
    ]
    assert [c["temperature"] for c in created] == [0.2, 0.5, 0.7, 0.0]


def test_missing_provider_package_raises_actionable_import_error():
    with patch.object(
        llm_client,
        "init_chat_model",
        side_effect=ImportError("No module named 'langchain_anthropic'"),
    ):
        with pytest.raises(ImportError, match="pip install langchain-"):
            LLMClient("anthropic:claude-3-5-sonnet-latest", 0.5, "fake-key")


def test_invalid_model_raises_value_error_wrapped():
    with patch.object(
        llm_client, "init_chat_model", side_effect=ValueError("bad model")
    ):
        with pytest.raises(ValueError, match="Could not initialize model"):
            LLMClient("deepseek:not-a-real-model", 0.5, "fake-key")


# ---------------------------------------------------------------------------
# Real init_chat_model: provider packages resolve without any network call
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "spec, expected_class",
    [
        ("deepseek:deepseek-chat", "ChatDeepSeek"),
        ("google_genai:gemini-2.5-flash", "ChatGoogleGenerativeAI"),
        ("gemini-2.5-flash", "ChatGoogleGenerativeAI"),
    ],
)
def test_real_provider_switching_instantiates_expected_chat_class(
    spec, expected_class
):
    client = LLMClient(spec, 0.5, "fake-key")
    assert type(client.client).__name__ == expected_class


def test_real_switching_between_installed_providers_keeps_instances_independent():
    deepseek = LLMClient("deepseek:deepseek-chat", 0.2, "deepseek-key")
    gemini = LLMClient("google_genai:gemini-2.5-flash", 0.6, "gemini-key")

    assert type(deepseek.client).__name__ == "ChatDeepSeek"
    assert type(gemini.client).__name__ == "ChatGoogleGenerativeAI"
    assert deepseek.client is not gemini.client
    assert deepseek.model != gemini.model

    # Switching back still produces a fresh client of the original provider
    deepseek_again = LLMClient("deepseek:deepseek-chat", 0.4, "other-key")
    assert type(deepseek_again.client).__name__ == "ChatDeepSeek"
    assert deepseek_again.client is not deepseek.client


@pytest.mark.skipif(
    importlib.util.find_spec("langchain_anthropic") is not None,
    reason="langchain-anthropic is installed; ImportError path not reachable",
)
def test_real_missing_provider_package_raises_import_error():
    with pytest.raises(ImportError, match="Provider integration for 'anthropic'"):
        LLMClient("anthropic:claude-3-5-sonnet-latest", 0.5, "fake-key")
