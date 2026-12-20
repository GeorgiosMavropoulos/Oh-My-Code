import pytest
from backend.api_errors.error_mapping import LLMErrors


def test_llm_errors_formatting():
    errors = LLMErrors()

    # 1. Exact (code, canonical status) match via provider alias (Gemini / OpenAI / Anthropic)
    class MockError(Exception):
        def __init__(self, message, code=429, status="RESOURCE_EXHAUSTED"):
            super().__init__(message)
            self.code = code
            self.status = status

    err = MockError("Rate limit exceeded")
    result = errors.format_error(err)
    assert "[429 RATE_LIMIT]" in result
    assert "retryable=True" in result

    # 2. Distinguish 429 quota exhaustion (non-retryable) from rate limit
    quota_err = MockError("Quota exceeded", code=429, status="insufficient_quota")
    quota_result = errors.format_error(quota_err)
    assert "[429 QUOTA_EXCEEDED]" in quota_result
    assert "retryable=False" in quota_result

    # 3. Code and status extracted via regex/aliases from raw message
    class MockErrorRegex(Exception):
        def __init__(self, message):
            super().__init__(message)

    err_regex = MockErrorRegex("Error 500 internal server error")
    result_regex = errors.format_error(err_regex)
    assert "[500 INTERNAL_ERROR]" in result_regex
    assert "retryable=True" in result_regex

    # 4. Fallback by HTTP status code alone (e.g., Anthropic 529 overloaded)
    err_529 = MockErrorRegex("HTTP 529")
    result_529 = errors.format_error(err_529)
    assert "[529 OVERLOADED]" in result_529
    assert "retryable=True" in result_529

    # 5. Transport / network exceptions without HTTP status codes
    timeout_result = errors.format_error(TimeoutError("Read timed out"))
    assert "[TIMEOUT]" in timeout_result
    assert "retryable=True" in timeout_result

    conn_result = errors.format_error(ConnectionError("Connection refused"))
    assert "[CONNECTION_ERROR]" in conn_result
    assert "retryable=True" in conn_result

    # 6. Unknown error fallback
    err_unknown = Exception("Something totally random happened")
    result_unknown = errors.format_error(err_unknown)
    assert "[UNEXPECTED_ERROR]" in result_unknown
    assert "retryable=False" in result_unknown
    assert "Something totally random happened" in result_unknown
