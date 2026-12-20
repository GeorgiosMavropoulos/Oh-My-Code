"""Unit tests for the coding, documentation, and test-writing agents.

Coding and test-writing agents consume streamed async LLM responses, so their
tests mock ``astream`` with an async generator and execute the agent coroutine
through ``asyncio.run``.
"""

import asyncio
import pytest
from unittest.mock import MagicMock, patch
from backend.agents.coding_agent import CodingAgent
from backend.agents.documentation_write import DocumentationWriter
from backend.agents.test_writer import TestWriter
from backend.state.state import State

@patch("backend.agents.coding_agent.LLMClient")
def test_coding_agent(mock_llm_client_cls):
    mock_llm_instance = MagicMock()
    mock_llm_client_cls.return_value = mock_llm_instance
    
    mock_response = MagicMock()
    mock_response.tool_calls = []
    mock_response.content = "print('generated code')"

    # Async generator emulating astream yielding a single response chunk.
    async def fake_astream(*args, **kwargs):
        yield mock_response

    mock_llm_instance.client.bind_tools.return_value.astream = fake_astream

    agent = CodingAgent()
    state: State = {
        "task": "Write a hello world script",
        "code": "",
        "docs": "",
        "checklist": [],
        "messages": [],
        "error": ""
    }

    # The agent method is now async, so run it to completion on an event loop.
    result = asyncio.run(agent.generate_code(state))
    assert result["code"] == "print('generated code')"
    assert "messages" in result

@patch("backend.agents.documentation_write.LLMClient")
def test_documentation_writer(mock_llm_client_cls):
    mock_llm_instance = MagicMock()
    mock_llm_client_cls.return_value = mock_llm_instance

    mock_response = MagicMock()
    mock_response.content = "This is documentation for the code."
    mock_llm_instance.client.invoke.return_value = mock_response

    writer = DocumentationWriter()
    state: State = {
        "task": "Document code",
        "code": "x = 1",
        "docs": "",
        "checklist": [],
        "messages": [],
        "error": ""
    }

    result = writer.write_documentation(state)
    assert result["docs"] == "This is documentation for the code."

@patch("backend.agents.test_writer.LLMClient")
def test_test_writer(mock_llm_client_cls):
    mock_llm_instance = MagicMock()
    mock_llm_client_cls.return_value = mock_llm_instance

    mock_response = MagicMock()
    mock_response.tool_calls = []
    mock_response.content = "def test_foo(): assert True"

    # Async generator emulating astream yielding a single response chunk.
    async def fake_astream(*args, **kwargs):
        yield mock_response

    mock_llm_instance.client.bind_tools.return_value.astream = fake_astream

    writer = TestWriter()
    state: State = {
        "task": "Write unit tests",
        "code": "def foo(): pass",
        "docs": "",
        "checklist": [],
        "messages": [],
        "error": "",
        "generated_files": []
    }

    # The agent method is now async, so run it to completion on an event loop.
    result = asyncio.run(writer.write_tests(state))
    assert "def test_foo()" in result["code"]

    assert "messages" in result
    assert "messages" in result


@patch("backend.agents.orchestrator_agent.TestWriter")
@patch("backend.agents.orchestrator_agent.CodingAgent")
@patch("backend.agents.orchestrator_agent.LLMClient")
def test_orchestrator_routes_and_passes_context(
    mock_llm_client_cls, mock_coding_cls, mock_test_cls
):
    """Orchestrator calls agents as tools and passes context coding -> tester."""
    mock_llm_instance = MagicMock()
    mock_llm_client_cls.return_value = mock_llm_instance

    coding_agent = MagicMock()
    test_agent = MagicMock()
    mock_coding_cls.return_value = coding_agent
    mock_test_cls.return_value = test_agent

    received = {}

    async def fake_generate_code(state):
        received["coding"] = dict(state)
        return {
            "code": "created main.py",
            "generated_files": ["main.py"],
            "checklist": [{"step": "build", "done": True}],
            "messages": [],
        }

    async def fake_write_tests(state):
        received["testing"] = dict(state)
        return {
            "code": "tests written",
            "generated_files": state.get("generated_files", []),
            "checklist": state.get("checklist", []),
            "messages": [],
        }

    coding_agent.generate_code = fake_generate_code
    test_agent.write_tests = fake_write_tests

    response_code = MagicMock()
    response_code.content = ""
    response_code.tool_calls = [
        {
            "name": "call_coding_agent",
            "args": {"task": "Build a calculator"},
            "id": "call_1",
        }
    ]
    response_test = MagicMock()
    response_test.content = ""
    response_test.tool_calls = [
        {
            "name": "call_testing_agent",
            "args": {"task": "Write tests for it"},
            "id": "call_2",
        }
    ]
    response_final = MagicMock()
    response_final.content = "All done"
    response_final.tool_calls = []

    responses = iter([response_code, response_test, response_final])

    async def fake_astream(*args, **kwargs):
        yield next(responses)

    mock_llm_instance.client.bind_tools.return_value.astream = fake_astream

    from backend.agents.orchestrator_agent import OrchestratorAgent

    agent = OrchestratorAgent()
    result = asyncio.run(
        agent.orchestrate(
            {
                "task": "Build a calculator and write tests",
                "code": "",
                "docs": "",
                "checklist": [],
                "generated_files": [],
                "messages": [],
                "error": "",
            }
        )
    )

    assert {tool.name for tool in agent.tools} == {
        "tool_thought",
        "call_coding_agent",
        "call_testing_agent",
    }
    assert received["coding"]["task"] == "Build a calculator"
    assert received["testing"]["task"] == "Write tests for it"
    assert received["testing"]["generated_files"] == ["main.py"]
    assert result["code"] == "All done"
    assert result["generated_files"] == ["main.py"]
    assert result["checklist"] == [{"step": "build", "done": True}]
    assert result["error"] == ""


@patch("backend.agents.orchestrator_agent.TestWriter")
@patch("backend.agents.orchestrator_agent.CodingAgent")
@patch("backend.agents.orchestrator_agent.LLMClient")
def test_orchestrator_rejects_empty_task(
    mock_llm_client_cls, mock_coding_cls, mock_test_cls
):
    """Orchestrator returns an error and calls no agent for an empty task."""
    mock_llm_client_cls.return_value = MagicMock()
    mock_coding_cls.return_value = MagicMock()
    mock_test_cls.return_value = MagicMock()

    from backend.agents.orchestrator_agent import OrchestratorAgent

    agent = OrchestratorAgent()
    result = asyncio.run(
        agent.orchestrate(
            {
                "task": "   ",
                "code": "",
                "docs": "",
                "checklist": [],
                "generated_files": [],
                "messages": [],
                "error": "",
            }
        )
    )

    assert result["error"] == "Error: task cannot be empty."
    mock_coding_cls.return_value.generate_code.assert_not_called()
    mock_test_cls.return_value.write_tests.assert_not_called()
