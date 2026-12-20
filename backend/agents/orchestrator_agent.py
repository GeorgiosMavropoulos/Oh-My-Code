"""Orchestrator agent node that routes requests to the coding or testing agent.

The orchestrator binds the coding and testing agents to the LLM as tools:

    tool 1: call_coding_agent  -> ``CodingAgent.generate_code``
    tool 2: call_testing_agent -> ``TestWriter.write_tests``

Routing is performed by the LLM through tool calls, so the LangGraph workflow
needs a single orchestrator node and no conditional edges. Each specialist is
wrapped in a ``RunnableLambda`` so the shared workflow context/state is passed
in, updated with the returned state, and handed back to the orchestrator for
the final response.
"""

import os
from typing import Dict, List

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import tool

from backend.agents.coding_agent import CodingAgent
from backend.agents.test_writer import TestWriter
from backend.api_errors.gemini_errors import GeminiErrors
from backend.llm.llm_client import LLMClient, MODEL_ENV, get_api_key
from backend.prompts.orchestrator_prompt.orchestrator_prompt import (
    OrchestratorPrompt,
)
from backend.state.state import State
from backend.tools.tool_thought import ThoughtTool


class OrchestratorAgent:
    """LangGraph agent node that delegates work to specialist agents as tools."""

    def __init__(self, workdir: str = "generated") -> None:
        """Initialize the LLM, specialist agents, runnables, and routing tools."""
        model = os.getenv(MODEL_ENV)
        api_key = get_api_key()
        temp = 0.5

        self.llm = LLMClient(model, temp, api_key)
        self.gemini_errors = GeminiErrors()
        self.orchestrator_prompt = OrchestratorPrompt()

        self.coding_agent = CodingAgent(workdir=workdir)
        self.test_agent = TestWriter(workdir=workdir)

        # Runnable wrappers let the shared state flow into each specialist and
        # return its state update to the orchestrator.
        self.coding_runnable: Runnable = RunnableLambda(
            self.coding_agent.generate_code
        )
        self.testing_runnable: Runnable = RunnableLambda(
            self.test_agent.write_tests
        )

        # Shared context passed between specialists and back to the orchestrator.
        self._context: Dict = self._empty_context()

        @tool
        async def call_coding_agent(task: str) -> str:
            """Tool 1: delegate to the CODING agent.

            Use this to create code from scratch, edit or refactor an existing
            code base, or fix bugs in source files. Pass the user's complete
            request as `task`.
            """
            return await self._delegate(
                self.coding_runnable, task, label="coding"
            )

        @tool
        async def call_testing_agent(task: str) -> str:
            """Tool 2: delegate to the TESTING agent.

            Use this ONLY when the user specifically requests tests for
            existing code (unit tests, coverage, verifying behavior). Pass the
            user's complete request as `task`.
            """
            return await self._delegate(
                self.testing_runnable, task, label="testing"
            )

        self.coding_tool = call_coding_agent
        self.testing_tool = call_testing_agent
        self.tools = [
            ThoughtTool.tool_thought,
            self.coding_tool,
            self.testing_tool,
        ]
        self.tools_by_name = {t.name: t for t in self.tools}
        self.llm_with_tools = self.llm.client.bind_tools(self.tools)

    @staticmethod
    def _empty_context() -> Dict:
        """Return a fresh shared context state for the specialists."""
        return {
            "task": "",
            "code": "",
            "docs": "",
            "checklist": [],
            "generated_files": [],
            "messages": [],
            "error": "",
        }

    async def _delegate(
        self, runnable: Runnable, task: str, label: str
    ) -> str:
        """Run a specialist agent with the shared context and merge its result.

        The specialist receives the accumulated context (checklist, generated
        files, code) so work done by one agent is visible to the other. Its
        returned state update is merged back into ``self._context``, which the
        orchestrator returns to the graph at the end of its turn.
        """
        if not isinstance(task, str) or not task.strip():
            return "Error: task must be a non-empty string."

        clean_task = task.strip()
        agent_state: Dict = {
            **self._empty_context(),
            "task": clean_task,
            "code": self._context.get("code", ""),
            "docs": self._context.get("docs", ""),
            "checklist": [dict(item) for item in self._context.get("checklist", [])],
            "generated_files": list(self._context.get("generated_files", [])),
        }

        try:
            update = await runnable.ainvoke(agent_state)
        except Exception as e:
            error = self.gemini_errors.format_gemini_error(e)
            self._context["error"] = error
            return f"Error from {label} agent: {error}"

        if not isinstance(update, dict):
            error = (
                f"Error from {label} agent: expected a state dict, "
                f"got {type(update).__name__}."
            )
            self._context["error"] = error
            return error

        # Merge the specialist's returned state back into the shared context.
        for key in ("checklist", "generated_files"):
            if key in update and isinstance(update[key], list):
                self._context[key] = update[key]

        for key in ("code", "docs"):
            if update.get(key):
                self._context[key] = update[key]

        error = update.get("error")
        if error:
            self._context["error"] = str(error)
            return f"Error from {label} agent: {error}"

        self._context["error"] = ""
        summary = update.get("code") or f"The {label} agent completed the task."
        files = self._context.get("generated_files", [])
        files_line = ", ".join(files) if files else "none"
        return (
            f"{label.capitalize()} agent result:\n{summary}\n"
            f"Generated files: {files_line}"
        )

    async def orchestrate(self, state: State) -> Dict:
        """Route the user's request to the right specialist agent asynchronously."""
        checklist = [dict(item) for item in state.get("checklist", [])]
        generated_files = list(state.get("generated_files", []))
        self._context = {
            "task": state.get("task", ""),
            "code": state.get("code", ""),
            "docs": state.get("docs", ""),
            "checklist": checklist,
            "generated_files": generated_files,
            "messages": [],
            "error": "",
        }

        task_text = self._context["task"]
        if not isinstance(task_text, str) or not task_text.strip():
            return {
                "code": "",
                "docs": "",
                "checklist": checklist,
                "generated_files": generated_files,
                "messages": [],
                "error": "Error: task cannot be empty.",
            }

        tool_names = ", ".join(self.tools_by_name.keys())
        system_text = self.orchestrator_prompt.get_orchestrator_prompt(
            available_tools=tool_names
        )

        task_msg = HumanMessage(content=task_text)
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
                        "code": final_text,
                        "docs": self._context.get("docs", ""),
                        "checklist": self._context.get("checklist", checklist),
                        "generated_files": self._context.get(
                            "generated_files", generated_files
                        ),
                        "messages": new_messages,
                        "error": self._context.get("error", ""),
                    }

                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool_obj = self.tools_by_name.get(tool_name)
                    try:
                        if tool_obj is None:
                            tool_result = f"Error: unknown tool '{tool_name}'"
                        else:
                            tool_result = await tool_obj.ainvoke(tool_args)
                    except Exception as e:
                        tool_result = f"Error: {e}"

                    tool_message = ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call["id"],
                    )
                    messages.append(tool_message)
                    new_messages.append(tool_message)

            return {
                "code": "",
                "docs": self._context.get("docs", ""),
                "checklist": self._context.get("checklist", checklist),
                "generated_files": self._context.get(
                    "generated_files", generated_files
                ),
                "messages": new_messages,
                "error": "Max tool iterations reached",
            }

        except Exception as e:
            return {
                "code": "",
                "docs": self._context.get("docs", ""),
                "checklist": self._context.get("checklist", checklist),
                "generated_files": self._context.get(
                    "generated_files", generated_files
                ),
                "messages": new_messages,
                "error": self.gemini_errors.format_gemini_error(e),
            }
