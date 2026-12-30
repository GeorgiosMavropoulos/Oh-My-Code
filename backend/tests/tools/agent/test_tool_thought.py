"""Unit tests for the terminal-facing ThoughtTool."""

import pytest

from backend.tools.agent.tool_thought import ThoughtTool


def test_tool_thought_prints_thought(capsys):
    """Verify the tool prints the agent's reasoning and returns confirmation."""
    result = ThoughtTool.tool_thought.invoke({"thought": "  I should inspect the workspace.  "})

    assert result == "Thought displayed to the user."
    assert "THOUGHT: I should inspect the workspace." in capsys.readouterr().out


def test_tool_thought_rejects_empty_thought(capsys):
    """Verify blank reasoning is rejected and nothing is printed."""
    with pytest.raises(ValueError):
        ThoughtTool.tool_thought.invoke({"thought": "   "})

    assert capsys.readouterr().out == ""
