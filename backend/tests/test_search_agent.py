"""Unit tests for the web search agent."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import HumanMessage, ToolMessage

from backend.agents.search_agent import SearchAgent


def _make_agent(responses):
    """Build a SearchAgent whose LLM streams the supplied responses in order."""
    with patch("backend.agents.search_agent.LLMClient") as mock_llm_cls, \
            patch("backend.agents.search_agent.WebSearchTool") as mock_search_cls, \
            patch("backend.agents.search_agent.get_api_key", return_value="key"):
        mock_llm_instance = MagicMock()
        mock_llm_cls.return_value = mock_llm_instance
        mock_search_cls.return_value = MagicMock()

        def fake_astream_factory(messages):
            value = responses.pop(0) if responses else None

            async def fake_astream():
                if isinstance(value, Exception):
                    raise value
                yield value

            return fake_astream()

        mock_llm_instance.client.bind_tools.return_value.astream = (
            fake_astream_factory
        )
        agent = SearchAgent()
        return agent, mock_llm_instance


def _response(content="", tool_calls=None):
    response = MagicMock()
    response.content = content
    response.tool_calls = tool_calls or []
    return response


def _state(task="What is the latest Python version?"):
    return {
        "task": task,
        "code": "",
        "docs": "",
        "checklist": [],
        "test_checklist": [],
        "generated_files": [],
        "search_results": "",
        "messages": [],
        "error": "",
    }


class TestSearchAgent:
    def test_search_agent_initializes_tools_and_binds_them(self):
        """SearchAgent registers custom_web_search and tool_thought tools."""
        agent, mock_llm_instance = _make_agent([])

        assert set(agent.tools_by_name) == {"custom_web_search", "tool_thought"}
        mock_llm_instance.client.bind_tools.assert_called_once_with(agent.tools)


    def test_search_agent_returns_final_answer_without_tool_calls(self):
        """A direct LLM response is returned as search_results."""
        response = _response(content="Python 3.13 is the latest release.")
        agent, _ = _make_agent([response])

        result = asyncio.run(agent.search_web(_state()))

        assert result["search_results"] == "Python 3.13 is the latest release."
        assert len(result["messages"]) == 2
        assert isinstance(result["messages"][0], HumanMessage)
        assert result["messages"][1] is response
        assert "error" not in result


    def test_search_agent_extracts_text_from_content_blocks(self):
        """List-form content blocks are flattened into plain text."""
        response = _response(content=[{"text": "Hello "}, "world"])
        agent, _ = _make_agent([response])

        result = asyncio.run(agent.search_web(_state()))

        assert result["search_results"] == "Hello world"


    def test_search_agent_executes_web_search_tool_call(self):
        """Tool calls are executed and their output is added as a ToolMessage."""
        tool_call = {
            "name": "custom_web_search",
            "args": {"query": "latest python version"},
            "id": "call_1",
        }
        response_with_tool = _response(tool_calls=[tool_call])
        final_response = _response(content="Python 3.13 is the latest version.")
        agent, _ = _make_agent([response_with_tool, final_response])

        fake_tool = MagicMock()
        fake_tool.ainvoke = AsyncMock(return_value="[1] Python release notes")
        agent.tools_by_name["custom_web_search"] = fake_tool

        result = asyncio.run(agent.search_web(_state()))

        fake_tool.ainvoke.assert_awaited_once_with({"query": "latest python version"})
        assert result["search_results"] == "Python 3.13 is the latest version."
        tool_messages = [
            message for message in result["messages"] if isinstance(message, ToolMessage)
        ]
        assert len(tool_messages) == 1
        assert tool_messages[0].content == "[1] Python release notes"
        assert tool_messages[0].tool_call_id == "call_1"


    def test_search_agent_executes_multiple_tool_calls_in_one_turn(self):
        """Multiple tool calls in one response each produce a ToolMessage."""
        response_with_tools = _response(
            tool_calls=[
                {"name": "custom_web_search", "args": {"query": "a"}, "id": "1"},
                {"name": "custom_web_search", "args": {"query": "b"}, "id": "2"},
            ]
        )
        final_response = _response(content="Combined answer")
        agent, _ = _make_agent([response_with_tools, final_response])

        fake_tool = MagicMock()
        fake_tool.ainvoke = AsyncMock(side_effect=["result A", "result B"])
        agent.tools_by_name["custom_web_search"] = fake_tool

        result = asyncio.run(agent.search_web(_state()))

        assert fake_tool.ainvoke.await_count == 2
        tool_messages = [
            message for message in result["messages"] if isinstance(message, ToolMessage)
        ]
        assert [m.content for m in tool_messages] == ["result A", "result B"]
        assert result["search_results"] == "Combined answer"


    def test_execute_tool_call_unknown_tool_returns_error_message(self):
        """Unknown tool names return an error ToolMessage without raising."""
        agent, _ = _make_agent([])

        message = asyncio.run(
            agent._execute_tool_call(
                {"name": "missing_tool", "args": {}, "id": "call_unknown"}
            )
        )

        assert isinstance(message, ToolMessage)
        assert message.content == "Error: unknown tool 'missing_tool'"
        assert message.tool_call_id == "call_unknown"


    def test_execute_tool_call_tool_exception_returns_error_message(self):
        """Exceptions raised by a tool are converted to an error ToolMessage."""
        agent, _ = _make_agent([])
        fake_tool = MagicMock()
        fake_tool.ainvoke = AsyncMock(side_effect=RuntimeError("tool exploded"))
        agent.tools_by_name["custom_web_search"] = fake_tool

        message = asyncio.run(
            agent._execute_tool_call(
                {"name": "custom_web_search", "args": {"query": "x"}, "id": "call_err"}
            )
        )

        assert message.content == "Error: tool exploded"
        assert message.tool_call_id == "call_err"


    def test_search_agent_max_iterations_returns_error(self):
        """The agent stops after 10 tool-calling rounds with an error."""
        tool_call = {
            "name": "custom_web_search",
            "args": {"query": "loop"},
            "id": "call_loop",
        }
        response_with_tool = _response(tool_calls=[tool_call])
        agent, _ = _make_agent([response_with_tool] * 10)

        fake_tool = MagicMock()
        fake_tool.ainvoke = AsyncMock(return_value="result")
        agent.tools_by_name["custom_web_search"] = fake_tool

        result = asyncio.run(agent.search_web(_state()))

        assert result["error"] == "Max tool iterations reached"
        assert result["search_results"] == ""
        assert fake_tool.ainvoke.await_count == 10
        assert len(result["messages"]) == 21


    def test_search_agent_formats_llm_exceptions(self):
        """LLM/stream exceptions are formatted through LLMErrors."""
        agent, _ = _make_agent([RuntimeError("boom")])
        agent.llm_errors = MagicMock()
        agent.llm_errors.format_error.return_value = "[code 500 STATUS] failed"

        result = asyncio.run(agent.search_web(_state()))

        assert result["error"] == "[code 500 STATUS] failed"
        assert result["search_results"] == ""
        agent.llm_errors.format_error.assert_called_once()


    def test_search_agent_includes_existing_messages_in_prompt(self):
        """Prior conversation messages from state are forwarded to the LLM."""
        captured = {}
        agent, _ = _make_agent([])

        previous = HumanMessage(content="earlier question")

        async def capturing_astream(messages):
            captured["messages"] = list(messages)
            yield _response(content="answer")

        agent.llm_with_tools.astream = capturing_astream

        state = _state()
        state["messages"] = [previous]
        asyncio.run(agent.search_web(state))

        contents = [getattr(message, "content", "") for message in captured["messages"]]
        assert "earlier question" in contents
        assert "What is the latest Python version?" in contents