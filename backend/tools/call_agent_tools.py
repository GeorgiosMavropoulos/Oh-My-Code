"""Routing tools that let the orchestrator delegate work to specialist agents.

The `CallAgentTools` class isolates the two orchestrator routing tools:

    call_coding_agent  -> delegates a task to the coding agent
    call_testing_agent -> delegates a task to the testing agent

The actual delegation logic lives in the orchestrator and is injected as
async callables, so this module stays free of agent/state dependencies.
"""

from typing import Awaitable, Callable

from langchain_core.tools import BaseTool, StructuredTool


class CallAgentTools:
    """Exposes the orchestrator's specialist delegation tools."""

    def __init__(
        self,
        coding_delegate: Callable[[str], Awaitable[str]],
        testing_delegate: Callable[[str], Awaitable[str]],
    ) -> None:
        """Store the async delegation callbacks for each specialist agent.

        Args:
            coding_delegate: Coroutine function that runs the coding agent with
                the given task and returns its result summary.
            testing_delegate: Coroutine function that runs the testing agent
                with the given task and returns its result summary.
        """
        self._coding_delegate = coding_delegate
        self._testing_delegate = testing_delegate

    async def call_coding_agent(self, task: str) -> str:
        """Tool 1: delegate to the CODING agent.

        Use this to create code from scratch, edit or refactor an existing
        code base, or fix bugs in source files. Pass the user's complete
        request as `task`.
        """
        return await self._coding_delegate(task)

    async def call_testing_agent(self, task: str) -> str:
        """Tool 2: delegate to the TESTING agent.

        Use this ONLY when the user specifically requests tests for
        existing code (unit tests, coverage, verifying behavior). Pass the
        user's complete request as `task`.
        """
        return await self._testing_delegate(task)

    def as_tools(self) -> list[BaseTool]:
        """Return the routing tools bound to this instance."""
        return [
            StructuredTool.from_function(
                coroutine=self.call_coding_agent,
                name="call_coding_agent",
                description=(
                    "Tool 1: delegate to the CODING agent. Use this to create "
                    "code from scratch, edit or refactor an existing code "
                    "base, or fix bugs in source files. Pass the user's "
                    "complete request as `task`."
                ),
            ),
            StructuredTool.from_function(
                coroutine=self.call_testing_agent,
                name="call_testing_agent",
                description=(
                    "Tool 2: delegate to the TESTING agent. Use this ONLY "
                    "when the user specifically requests tests for existing "
                    "code (unit tests, coverage, verifying behavior). Pass "
                    "the user's complete request as `task`."
                ),
            ),
        ]
