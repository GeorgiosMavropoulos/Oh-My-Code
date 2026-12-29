"""
    Model-agnostic asynchronous web search and content scraping tool for LangChain.

    This module provides the `WebSearchTool` class, which queries DuckDuckGo's
    lightweight HTML endpoint (`https://duckduckgo.com`), extracts clean
    result URLs, downloads target pages concurrently via `httpx`, and strips HTML
    boilerplate using `trafilatura`.

    Key Components:
        - `WebSearchTool`: Encapsulates search, parallel scraping, input validation
        via `**kwargs` validator methods, and LangChain `StructuredTool` binding.

    Example:
         search_engine = WebSearchTool(default_max_results=3, default_max_chars=4000)
         search_tool = search_engine.as_langchain_tool()
         # Pass [search_tool] into create_agent() or llm.bind_tools([search_tool])
"""

import asyncio
from urllib.parse import parse_qs, urlparse
import httpx
from bs4 import BeautifulSoup
import trafilatura
from langchain_core.tools import tool

class WebSearchTool:
    def __init__(self, default_max_results: int = 3, default_max_chars: int = 4000, timeout: float = 10.0):
        self._validate_init(
            default_max_results=default_max_results,
            default_max_chars=default_max_chars,
            timeout=timeout,
        )
        self.default_max_results = default_max_results
        self.default_max_chars = default_max_chars
        self.timeout = timeout
        self.HEADERS = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Referer": "https://html.duckduckgo.com/html/",
        }


    # --- Private Validators---

    def _validate_init(self, **kwargs) -> None:
        """
        Validate constructor arguments passed via keyword arguments.

        Keyword Args:
            default_max_results (int): Must be an integer between 1 and 20.
            default_max_chars (int): Must be an integer of at least 100.
            timeout (int | float): Must be a positive number.

        Raises:
            ValueError: If any initialization value is invalid.
        """
        max_results = kwargs.get("default_max_results")
        max_chars = kwargs.get("default_max_chars")
        timeout = kwargs.get("timeout")

        if not isinstance(max_results, int) or not (1 <= max_results <= 20):
            raise ValueError("default_max_results must be an integer between 1 and 20.")
        if not isinstance(max_chars, int) or max_chars < 100:
            raise ValueError("default_max_chars must be an integer of at least 100.")
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be a positive number.")

    def _validate_search_inputs(self, **kwargs) -> str:
        """
            Validate search query and result limit parameters.

            Keyword Args:
                query (str): The search query string (1–500 characters after stripping).
                max_results (int): Number of results to return (1–20).

            Returns:
                str: The sanitized, stripped search query.

            Raises:
                ValueError: If `query` is empty/too long or `max_results` is out of bounds.
        """
        query = kwargs.get("query")
        max_results = kwargs.get("max_results")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if len(query.strip()) > 500:
            raise ValueError("query exceeds maximum length of 500 characters.")
        if not isinstance(max_results, int) or not (1 <= max_results <= 20):
            raise ValueError("max_results must be an integer between 1 and 20.")

        return query.strip()

    def _validate_fetch_inputs(self, **kwargs) -> None:
        """
            Validate HTTP client, search result dictionary, and character limit inputs.

            Keyword Args:
                client (httpx.AsyncClient): Active async HTTP client instance.
                result (dict): Search result dictionary containing a valid `url` key.
                max_chars (int): Maximum character length for extracted content (>= 100).

            Raises:
                TypeError: If `client` is not an `httpx.AsyncClient` or `result` is not a `dict`.
                ValueError: If `url` is missing/invalid or `max_chars` is less than 100.
        """
        client = kwargs.get("client")
        result = kwargs.get("result")
        max_chars = kwargs.get("max_chars")

        if not isinstance(client, httpx.AsyncClient):
            raise TypeError("client must be an active httpx.AsyncClient instance.")
        if not isinstance(result, dict):
            raise TypeError("result must be a dictionary.")

        url = result.get("url")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("result dictionary must contain a non-empty 'url' string.")

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid or unsupported URL scheme: '{url}'. Only http/https allowed.")

        if not isinstance(max_chars, int) or max_chars < 100:
            raise ValueError("max_chars must be an integer of at least 100.")
        self.HEADERS = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        }

    # --- Core Search & Scrape Methods ---

    async def search_ddg_html(self,query: str) -> list[dict]:
        """
            Query DuckDuckGo's lightweight HTML endpoint and extract clean result URLs.

            Args:
                query: Search phrase to look up.
                

            Returns:
                list[dict]: A list of dictionaries, each containing `title`, `url`,
                    and `snippet` keys.

            Raises:
                ValueError: If `query` fails validation.
                httpx.HTTPStatusError: If DuckDuckGo returns a non-2xx HTTP status code.
        """
        clean_query = self._validate_search_inputs(
            query=query, max_results=self.default_max_results
        )

        url = "https://html.duckduckgo.com/html/"
        async with httpx.AsyncClient(headers=self.HEADERS, timeout=10.0) as client:
            resp = await client.post(url, data={"q": clean_query}, follow_redirects=True)
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        results = []

        for item in soup.select(".result__body"):
            title_el = item.select_one(".result__a")
            snippet_el = item.select_one(".result__snippet")
            if not title_el:
                continue

            # DuckDuckGo wraps URLs in a redirect parameter (?uddg=...)
            raw_href = title_el.get("href", "")
            parsed = urlparse(raw_href)
            clean_url = parse_qs(parsed.query).get("uddg", [raw_href])[0]

            results.append({
                "title": title_el.get_text(strip=True),
                "url": clean_url,
                "snippet": snippet_el.get_text(strip=True) if snippet_el else "",
            })

        return results

    async def fetch_and_clean(self,client: httpx.AsyncClient, result: dict, max_chars: int = 4000) -> dict:
        """
            Download a target webpage and extract its primary readable text.

            Falls back to the search snippet if the page blocks scraping or fails to load.

            Args:
                client: Shared `httpx.AsyncClient` session for connection pooling.
                result: Dictionary containing at least `url` and optional `snippet`.
                max_chars: Optional override for `self.default_max_chars`.

            Returns:
                dict: The updated `result` dictionary populated with a `content` key.

            Raises:
                TypeError: If `client` or `result` has an invalid type.
                ValueError: If `result['url']` or `max_chars` fails validation.
        """
        try:
            resp = await client.get(result["url"], follow_redirects=True)
            resp.raise_for_status()
            # trafilatura strips navbars, footers, scripts, and ads automatically
            clean_text = trafilatura.extract(resp.text, include_comments=False, include_tables=True)
            result["content"] = (clean_text or result["snippet"])[:max_chars]
        except Exception:
            # Fallback to the search snippet if a site blocks scraping
            result["content"] = result["snippet"]
        return result

    @tool
    async def custom_web_search(self,query: str) -> str:
        """Search the web and return clean full-text content from the top 3 results."""
        results = await self.search_ddg_html(query)
        if not results:
            return "No search results found."

        async with httpx.AsyncClient(headers=self.HEADERS, timeout=10.0) as client:
            tasks = [self.fetch_and_clean(client, r) for r in results]
            enriched_results = await asyncio.gather(*tasks)

        formatted = []
        for i, r in enumerate(enriched_results, 1):
            formatted.append(
                f"[{i}] {r['title']}\nURL: {r['url']}\nContent:\n{r['content']}\n"
            )
        return "\n---\n".join(formatted)


