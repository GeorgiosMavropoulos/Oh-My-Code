"""Web search agent node for the orchestrator workflow.

This module defines `SearchAgent`, a LangGraph node that answers research
questions by calling the `custom_web_search(query)` tool from
`backend.tools.web_search`, then summarizing the retrieved page content.
"""

import os
from typing import Dict, List

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool

from backend.api_errors.error_mapping import LLMErrors
from backend.llm.llm_client import LLMClient, MODEL_ENV, get_api_key
from backend.state.state import State
from backend.tools.agent.tool_thought import ThoughtTool
from backend.tools.search.web_search import WebSearchTool

SEARCH_SYSTEM_PROMPT = """You are the web search agent of Oh My Code.
Your job is to research the user's request on the web and report accurate,
up-to-date findings.

You have access to these tools: {available_tools}.

## Rules
- Always use `custom_web_search` with a focused search query before answering.
- You may call `custom_web_search` more than once with refined queries when the
  first results are insufficient.
- Base your answer only on the retrieved content. If the results do not contain
  the answer, say so plainly instead of guessing.
- Include the source URLs you relied on in your final answer.
- Do not write, edit, or execute code files.
- Keep your final answer concise and directly address the user's request.
"""


class SearchAgent:
    """LangGraph agent node that searches the web and summarizes results."""

    def __init__(self) -> None:
        """Initialize the LLM client, web search tool, and tool bindings."""
        model = os.getenv(MODEL_ENV)
        api_key = get_api_key()
        temp = 0.5

        self.llm = LLMClient(model, temp, api_key)
        self.llm_errors = LLMErrors()
        self.web_search_tool = WebSearchTool()

        # Expose the web_search tool with a clean `query`-only schema. The
        # StructuredTool defined on WebSearchTool is bound to an unbound method
        # that still expects `self`, so invoke its coroutine with the instance.
        async def custom_web_search(query: str) -> str:
            return await self.web_search_tool.custom_web_search.coroutine(
                self.web_search_tool, query
            )

        self.tools = [
            StructuredTool.from_function(
                coroutine=custom_web_search,
                name="custom_web_search",
                description=(
                    "Search the web for the given query and return clean "
                    "full-text content from the top results."
                ),
            ),
            ThoughtTool.tool_thought,
        ]
        self.tools_by_name = {t.name: t for t in self.tools}
        self.llm_with_tools = self.llm.client.bind_tools(self.tools)

    async def _execute_tool_call(self, tool_call: Dict) -> ToolMessage:
        """Execute a single LLM tool call and return its output as a ToolMessage."""
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        try:
            tool_obj = self.tools_by_name.get(tool_name)
            if tool_obj is None:
                tool_result = f"Error: unknown tool '{tool_name}'"
            else:
                tool_result = await tool_obj.ainvoke(tool_args)
        except Exception as e:
            tool_result = f"Error: {e}"

        return ToolMessage(content=str(tool_result), tool_call_id=tool_call["id"])

    async def search_web(self, state: State) -> Dict:
        """Run the search agent loop asynchronously and return its findings."""
        tool_names = ", ".join(self.tools_by_name.keys())
        system_text = SEARCH_SYSTEM_PROMPT.format(available_tools=tool_names)

        task_msg = HumanMessage(content=state["task"])
        new_messages: List[AnyMessage] = [task_msg]

        messages: List[AnyMessage] = [
            SystemMessage(content=system_text),
            *state.get("messages", []),
            task_msg,
        ]

        try:
            for _ in range(10):
                response = None
                async for chunk in self.llm_with_tools.astream(messages):
                    response = chunk if response is None else response + chunk
                messages.append(response)
                new_messages.append(response)

                final_text = (
                    response.content
                    if isinstance(response.content, str)
                    else "".join(
                        block.get("text", "") if isinstance(block, dict) else str(block)
                        for block in response.content
                    )
                )

                if not response.tool_calls:
                    return {
                        "search_results": final_text,
                        "messages": new_messages,
                    }

                for tool_call in response.tool_calls:
                    tool_message = await self._execute_tool_call(tool_call)
                    messages.append(tool_message)
                    new_messages.append(tool_message)

            return {
                "search_results": "",
                "messages": new_messages,
                "error": "Max tool iterations reached",
            }

        except Exception as e:
            return {
                "search_results": "",
                "messages": new_messages,
                "error": self.llm_errors.format_error(e),
            }
