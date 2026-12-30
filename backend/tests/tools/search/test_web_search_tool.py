"""Unit tests for the WebSearchTool search and scraping pipeline."""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from backend.tools.search.web_search import WebSearchTool


class FakeResponse:
    """Minimal httpx response stand-in used by the search tests."""

    def __init__(self, text="", status_error=None):
        self.text = text
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error is not None:
            raise self.status_error


class FakeAsyncClient:
    """Async context manager mimicking httpx.AsyncClient for a single request."""

    response = FakeResponse()
    calls = []

    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, data=None, follow_redirects=None):
        FakeAsyncClient.calls.append(("post", url, data, follow_redirects))
        return FakeAsyncClient.response

    async def get(self, url, follow_redirects=None):
        FakeAsyncClient.calls.append(("get", url, follow_redirects))
        return FakeAsyncClient.response


class TestWebSearchTool:
    def test_web_search_tool_init_defaults_and_custom_values(self):
        """Constructor stores defaults and accepts valid boundary values."""
        default_tool = WebSearchTool()
        assert default_tool.default_max_results == 3
        assert default_tool.default_max_chars == 4000
        assert default_tool.timeout == 10.0

        custom_tool = WebSearchTool(
            default_max_results=20, default_max_chars=100, timeout=1
        )
        assert custom_tool.default_max_results == 20
        assert custom_tool.default_max_chars == 100
        assert custom_tool.timeout == 1


    @pytest.mark.parametrize("value", [0, -1, 21, "3", 2.5, None])
    def test_web_search_tool_rejects_invalid_default_max_results(self, value):
        """default_max_results must be an integer from 1 to 20."""
        with pytest.raises(ValueError, match="default_max_results"):
            WebSearchTool(default_max_results=value)


    @pytest.mark.parametrize("value", [99, 0, -10, "4000", 100.5, None])
    def test_web_search_tool_rejects_invalid_default_max_chars(self, value):
        """default_max_chars must be an integer of at least 100."""
        with pytest.raises(ValueError, match="default_max_chars"):
            WebSearchTool(default_max_chars=value)


    @pytest.mark.parametrize("value", [0, -1, -0.5, "10", None])
    def test_web_search_tool_rejects_invalid_timeout(self, value):
        """timeout must be a positive number."""
        with pytest.raises(ValueError, match="timeout"):
            WebSearchTool(timeout=value)


    def test_validate_search_inputs_strips_query_and_accepts_boundaries(self):
        """Search validation strips whitespace and accepts boundary lengths/limits."""
        tool = WebSearchTool()

        assert tool._validate_search_inputs(query="  python  ", max_results=1) == "python"
        assert tool._validate_search_inputs(query="x" * 500, max_results=20) == "x" * 500
        assert tool._validate_search_inputs(query="x" * 500 + "   ", max_results=20) == "x" * 500


    @pytest.mark.parametrize("query", ["", "   ", None, 123])
    def test_validate_search_inputs_rejects_empty_or_non_string_query(self, query):
        """Empty or non-string queries are rejected."""
        tool = WebSearchTool()
        with pytest.raises(ValueError, match="non-empty string"):
            tool._validate_search_inputs(query=query, max_results=3)


    def test_validate_search_inputs_rejects_query_over_500_chars(self):
        """Queries longer than 500 characters after stripping are rejected."""
        tool = WebSearchTool()
        with pytest.raises(ValueError, match="500 characters"):
            tool._validate_search_inputs(query="x" * 501, max_results=3)


    @pytest.mark.parametrize("value", [0, 21, "3", 1.5, None])
    def test_validate_search_inputs_rejects_invalid_max_results(self, value):
        """max_results must be an integer from 1 to 20."""
        tool = WebSearchTool()
        with pytest.raises(ValueError, match="max_results"):
            tool._validate_search_inputs(query="python", max_results=value)


    def test_validate_fetch_inputs_accepts_valid_inputs(self):
        """Valid client, result and max_chars pass validation."""
        tool = WebSearchTool()
        client = MagicMock(spec=httpx.AsyncClient)
        tool._validate_fetch_inputs(
            client=client,
            result={"url": "https://example.com/page"},
            max_chars=100,
        )


    def test_validate_fetch_inputs_rejects_invalid_client_or_result_type(self):
        """client and result must have the correct types."""
        tool = WebSearchTool()

        with pytest.raises(TypeError, match="AsyncClient"):
            tool._validate_fetch_inputs(
                client=object(), result={"url": "https://example.com"}, max_chars=100
            )

        client = MagicMock(spec=httpx.AsyncClient)
        with pytest.raises(TypeError, match="dictionary"):
            tool._validate_fetch_inputs(
                client=client, result=["https://example.com"], max_chars=100
            )


    @pytest.mark.parametrize("url", ["", "   ", None, 123])
    def test_validate_fetch_inputs_rejects_missing_or_non_string_url(self, url):
        """result['url'] must be a non-empty string."""
        tool = WebSearchTool()
        client = MagicMock(spec=httpx.AsyncClient)
        with pytest.raises(ValueError, match="non-empty 'url'"):
            tool._validate_fetch_inputs(
                client=client, result={"url": url}, max_chars=100
            )


    @pytest.mark.parametrize(
        "url",
        ["ftp://example.com/file", "javascript:alert(1)", "https://", "example.com"],
    )
    def test_validate_fetch_inputs_rejects_unsupported_urls(self, url):
        """Only http/https URLs with a host are accepted."""
        tool = WebSearchTool()
        client = MagicMock(spec=httpx.AsyncClient)
        with pytest.raises(ValueError, match="Invalid or unsupported URL"):
            tool._validate_fetch_inputs(
                client=client, result={"url": url}, max_chars=100
            )


    @pytest.mark.parametrize("value", [99, 0, "100", 100.5, None])
    def test_validate_fetch_inputs_rejects_invalid_max_chars(self, value):
        """max_chars must be an integer of at least 100."""
        tool = WebSearchTool()
        client = MagicMock(spec=httpx.AsyncClient)
        with pytest.raises(ValueError, match="max_chars"):
            tool._validate_fetch_inputs(
                client=client,
                result={"url": "https://example.com"},
                max_chars=value,
            )


    def test_search_ddg_html_parses_results_and_unwraps_redirects(self):
        """search_ddg_html extracts titles, clean URLs and snippets."""
        html = """
        <div class="result__body">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage">Example Title</a>
          <a class="result__snippet">Example snippet</a>
        </div>
        <div class="result__body">
          <a class="result__a" href="https://direct.example.org/doc">Direct Title</a>
        </div>
        <div class="result__body">
          <span class="result__snippet">No title here</span>
        </div>
        """
        FakeAsyncClient.response = FakeResponse(text=html)
        FakeAsyncClient.calls = []

        tool = WebSearchTool(default_max_results=5)
        with patch("backend.tools.search.web_search.httpx.AsyncClient", FakeAsyncClient):
            results = asyncio.run(tool.search_ddg_html("  python async  "))

        assert results == [
            {
                "title": "Example Title",
                "url": "https://example.com/page",
                "snippet": "Example snippet",
            },
            {
                "title": "Direct Title",
                "url": "https://direct.example.org/doc",
                "snippet": "",
            },
        ]
        assert FakeAsyncClient.calls == [
            (
                "post",
                "https://html.duckduckgo.com/html/",
                {"q": "python async"},
                True,
            )
        ]


    def test_search_ddg_html_propagates_http_status_error(self):
        """DuckDuckGo HTTP errors are raised to the caller."""
        FakeAsyncClient.response = FakeResponse(
            text="", status_error=httpx.HTTPStatusError("bad", request=None, response=None)
        )
        FakeAsyncClient.calls = []

        tool = WebSearchTool()
        with patch("backend.tools.search.web_search.httpx.AsyncClient", FakeAsyncClient):
            with pytest.raises(httpx.HTTPStatusError):
                asyncio.run(tool.search_ddg_html("python"))


    def test_fetch_and_clean_extracts_and_truncates_content(self):
        """fetch_and_clean uses trafilatura output and respects max_chars."""
        tool = WebSearchTool(default_max_chars=4000)
        client = MagicMock()
        client.get = AsyncMock(
            return_value=FakeResponse(text="<html><body>raw page</body></html>")
        )
        result = {"title": "t", "url": "https://example.com", "snippet": "fallback"}

        with patch(
            "backend.tools.search.web_search.trafilatura.extract", return_value="A" * 500
        ) as mock_extract:
            enriched = asyncio.run(tool.fetch_and_clean(client, result, max_chars=100))

        assert enriched["content"] == "A" * 100
        mock_extract.assert_called_once_with(
            "<html><body>raw page</body></html>",
            include_comments=False,
            include_tables=True,
        )


    def test_fetch_and_clean_falls_back_to_snippet_when_extraction_is_empty(self):
        """When trafilatura returns None the search snippet is used."""
        tool = WebSearchTool()
        client = MagicMock()
        client.get = AsyncMock(return_value=FakeResponse(text="<html>no text</html>"))
        result = {"title": "t", "url": "https://example.com", "snippet": "snippet text"}

        with patch("backend.tools.search.web_search.trafilatura.extract", return_value=None):
            enriched = asyncio.run(tool.fetch_and_clean(client, result))

        assert enriched["content"] == "snippet text"


    def test_fetch_and_clean_falls_back_to_snippet_on_request_failure(self):
        """Network/HTTP failures fall back to the search snippet."""
        tool = WebSearchTool()
        client = MagicMock()
        client.get = AsyncMock(side_effect=httpx.ConnectError("blocked"))
        result = {"title": "t", "url": "https://example.com", "snippet": "snippet text"}

        enriched = asyncio.run(tool.fetch_and_clean(client, result))

        assert enriched["content"] == "snippet text"


    def test_custom_web_search_returns_message_when_no_results(self):
        """An empty result list produces a clear message instead of a network fetch."""
        tool = WebSearchTool()
        tool.search_ddg_html = AsyncMock(return_value=[])

        output = asyncio.run(tool.custom_web_search.coroutine(tool, "nothing"))

        assert output == "No search results found."
        tool.search_ddg_html.assert_awaited_once_with("nothing")


    def test_custom_web_search_formats_enriched_results(self):
        """custom_web_search enriches concurrently and formats numbered results."""
        tool = WebSearchTool()
        tool.search_ddg_html = AsyncMock(
            return_value=[
                {"title": "First", "url": "https://one.example", "snippet": "s1"},
                {"title": "Second", "url": "https://two.example", "snippet": "s2"},
            ]
        )
        tool.fetch_and_clean = AsyncMock(
            side_effect=[
                {"title": "First", "url": "https://one.example", "content": "C1"},
                {"title": "Second", "url": "https://two.example", "content": "C2"},
            ]
        )

        with patch("backend.tools.search.web_search.httpx.AsyncClient", FakeAsyncClient):
            output = asyncio.run(tool.custom_web_search.coroutine(tool, "query"))

        assert "[1] First\nURL: https://one.example\nContent:\nC1\n" in output
        assert "[2] Second\nURL: https://two.example\nContent:\nC2\n" in output
        assert "\n---\n" in output
        assert tool.fetch_and_clean.await_count == 2