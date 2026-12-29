"""Tool for displaying an agent's chain-of-thought reasoning in the terminal.

The `ThoughtTool` exposes a single LangChain tool, `tool_thought`, that agents
call before taking an action. The reasoning is printed to the terminal so a
user watching the run can follow the agent's decisions step by step.
"""

from langchain_core.tools import tool


class ThoughtTool:
    """Exposes the agent's reasoning as a terminal output tool."""

    @staticmethod
    @tool
    def tool_thought(thought: str) -> str:
        """Print the agent's chain-of-thought reasoning to the terminal for the user.

        Call this before every action to explain why you are taking that action.
        The user sees this text in real time on the terminal.

        Args:
            thought: The agent's step-by-step reasoning for the next action.

        Returns:
            A confirmation message that the thought was displayed.

        Raises:
            ValueError: If `thought` is not a string or is empty.
        """
        if not isinstance(thought, str):
            raise ValueError("thought must be a string.")
        cleaned = thought.strip()
        if not cleaned:
            raise ValueError("thought cannot be empty.")

        print(f"\nTHOUGHT: {cleaned}\n", flush=True)
        return "Thought displayed to the user."
