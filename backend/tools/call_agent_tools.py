"""Routing tools that let the orchestrator delegate work to specialist agents.

The `CallAgentTools` class isolates the orchestrator routing tools:

    call_coding_agent        -> delegates a task to the coding agent (1)
    call_testing_agent       -> delegates a task to the testing agent (2)
    call_web_search_agent    -> delegates a task to the web search agent (3)
    call_documentation_agent -> delegates a task to the documentation agent (4)

The actual delegation logic lives in the orchestrator and is injected as
async callables, so this module stays free of agent/state dependencies.
"""

from typing import Awaitable, Callable, Optional

from langchain_core.tools import BaseTool, StructuredTool


class CallAgentTools:
    """Exposes the orchestrator's specialist delegation tools."""

    def __init__(
        self,
        coding_delegate: Callable[[str], Awaitable[str]],
        testing_delegate: Callable[[str], Awaitable[str]],
        web_search_delegate: Optional[Callable[[str], Awaitable[str]]] = None,
        documentation_delegate: Optional[Callable[[str], Awaitable[str]]] = None,
    ) -> None:
        """Store the async delegation callbacks for each specialist agent.

        Args:
            coding_delegate: Coroutine function that runs the coding agent with
                the given task and returns its result summary.
            testing_delegate: Coroutine function that runs the testing agent
                with the given task and returns its result summary.
            web_search_delegate: Optional coroutine function that runs the web
                search agent with the given task and returns its result summary.
            documentation_delegate: Optional coroutine function that runs the
                documentation agent with the given task and returns its result
                summary.
        """
        self._coding_delegate = coding_delegate
        self._testing_delegate = testing_delegate
        self._web_search_delegate = web_search_delegate
        self._documentation_delegate = documentation_delegate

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

    async def call_web_search_agent(self, task: str) -> str:
        """Tool 3: delegate to the WEB SEARCH agent.

        Use this when the user asks for current information, facts, or
        research that requires searching the web. Pass the user's complete
        request as `task`.
        """
        return await self._web_search_delegate(task)

    async def call_documentation_agent(self, task: str) -> str:
        """Tool 4: delegate to the DOCUMENTATION agent.

        Use this when the user asks for documentation for existing code
        (README files, docstrings, comments, or guides). Pass the user's
        complete request as `task`.
        """
        return await self._documentation_delegate(task)

    def as_tools(self) -> list[BaseTool]:
        """Return the routing tools bound to this instance."""
        tools = [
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
        if self._web_search_delegate is not None:
            tools.append(
                StructuredTool.from_function(
                    coroutine=self.call_web_search_agent,
                    name="call_web_search_agent",
                    description=(
                        "Tool 3: delegate to the WEB SEARCH agent. Use this "
                        "when the user asks for current information, facts, "
                        "or research that requires searching the web. Pass "
                        "the user's complete request as `task`."
                    ),
                )
            )
        if self._documentation_delegate is not None:
            tools.append(
                StructuredTool.from_function(
                    coroutine=self.call_documentation_agent,
                    name="call_documentation_agent",
                    description=(
                        "Tool 4: delegate to the DOCUMENTATION agent. Use "
                        "this when the user asks for documentation for "
                        "existing code (README files, docstrings, comments, "
                        "or guides). Pass the user's complete request as "
                        "`task`."
                    ),
                )
            )
        return tools
