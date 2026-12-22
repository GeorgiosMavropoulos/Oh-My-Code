import pytest
from backend.prompts.code_prompt.code_prompt import CodePrompt
from backend.prompts.test_code_prompt.tester_prompt import TestPrompt

def test_code_prompt():
    cp = CodePrompt()
    prompt = cp.get_coding_prompt(available_tools="create_code_file")
    assert "You are a coding agent" in prompt
    assert "create_code_file" in prompt

def test_test_prompt():
    tp = TestPrompt()
    prompt = tp.get_testing_prompt(code_files=["main.py"], available_tools="read_file")
    assert "You are a coding test agent" in prompt
    assert "main.py" in prompt
    assert "read_file" in prompt
    assert "Happy paths" in prompt
    assert "Edge cases" in prompt
    assert "Exceptions" in prompt


def test_orchestrator_prompt_routing_rules():
    from backend.prompts.orchestrator_prompt.orchestrator_prompt import (
        OrchestratorPrompt,
    )

    prompt = OrchestratorPrompt().get_orchestrator_prompt()
    assert "1 -> call_coding_agent" in prompt
    assert "2 -> call_testing_agent" in prompt
    assert "3 -> call_web_search_agent" in prompt
    assert "4 -> call_documentation_agent" in prompt
    assert "tool_thought" in prompt
    assert "specifically" in prompt


def test_code_prompt_requires_defensive_coding():
    cp = CodePrompt()
    prompt = cp.get_coding_prompt(available_tools="create_code_file")
    assert "Defensive coding" in prompt
    assert "Validate every external input" in prompt
