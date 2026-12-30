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


def _git_prompt():
    from backend.prompts.code_prompt.code_prompt import CodePrompt
    from backend.prompts.test_code_prompt.tester_prompt import TestPrompt

    return [
        CodePrompt().get_coding_prompt(),
        TestPrompt().get_testing_prompt(code_files=["main.py"]),
    ]


@pytest.mark.parametrize("prompt", _git_prompt())
def test_prompts_include_git_commands_section_and_tools(prompt):
    """Both prompts list every git tool inside the Git Commands section."""
    assert "## Git Commands" in prompt
    for tool in (
        "view_git_branch",
        "view_git_status",
        "change_branch",
        "delete_branch",
        "git_add",
        "execute_commit",
        "push_changes",
    ):
        assert tool in prompt


@pytest.mark.parametrize("prompt", _git_prompt())
def test_prompts_include_git_guardrails(prompt):
    """Both prompts forbid unsolicited git use and hallucinated results."""
    section = prompt.split("## Git Commands", 1)[1]
    assert "Guardrail (FORBIDDEN)" in section
    assert "ONLY when the user" in section
    assert "Never hallucinate git usage" in section
    assert "EXACTLY the remote repository" in section
    assert "ask the user for the" in section
    assert "must not call any git tool" in section
    assert "STOP" in section
    assert "commit message" in section

