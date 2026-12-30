from __future__ import annotations

from contextvars import ContextVar
import inspect
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from backend.agents.coding_agent import CodingAgent
from backend.agents.documentation_write import DocumentationWriter
from backend.agents.search_agent import SearchAgent
from backend.agents.test_writer import TestWriter
from backend.api_errors.error_mapping import LLMErrors
from backend.llm.llm_client import LLMClient, MODEL_ENV, get_api_key
from backend.prompts.orchestrator_prompt.orchestrator_prompt import (
    OrchestratorPrompt,
)
from backend.state.state import State
from backend.tools.agent.call_agent_tools import CallAgentTools
from backend.tools.agent.tool_thought import ThoughtTool

# Isolate context per async/await
_CURRENT_CONTEXT: ContextVar[Optional[Dict]] = ContextVar(
    "_CURRENT_CONTEXT", default=None
)


class OrchestratorAgent:
    """LangGraph agent node that delegates work to specialist agents as tools."""

    def __init__(self, workdir: str | Path | None = None) -> None:
        model = os.getenv(MODEL_ENV)
        api_key = get_api_key()
        self.llm = LLMClient(model, 0.5, api_key)
        self.llm_errors = LLMErrors()
        self.orchestrator_prompt = OrchestratorPrompt()

        self.coding_agent = CodingAgent(workdir=workdir)
        self.test_agent = TestWriter(workdir=workdir)
        self.search_agent = SearchAgent()
        self.documentation_agent = DocumentationWriter()

        async def delegate_coding(task: str) -> str:
            return await self._delegate(
                self.coding_agent.generate_code, task, label="coding"
            )

        async def delegate_testing(task: str) -> str:
            return await self._delegate(
                self.test_agent.write_tests, task, label="testing"
            )

        async def delegate_web_search(task: str) -> str:
            return await self._delegate(
                self.search_agent.search_web, task, label="web_search"
            )

        async def delegate_documentation(task: str) -> str:
            return await self._delegate(
                self.documentation_agent.write_documentation,
                task,
                label="documentation",
            )

        self.call_agent_tools = CallAgentTools(
            coding_delegate=delegate_coding,
            testing_delegate=delegate_testing,
            web_search_delegate=delegate_web_search,
            documentation_delegate=delegate_documentation,
        )
        self.tools = [
            ThoughtTool.tool_thought,
            *self.call_agent_tools.as_tools(),
        ]
        self.tools_by_name = {t.name: t for t in self.tools}
        self.llm_with_tools = self.llm.client.bind_tools(self.tools)

    @staticmethod
    async def _run_agent(agent_fn: Callable, agent_state: Dict) -> Any:
        if inspect.iscoroutinefunction(agent_fn):
            return await agent_fn(agent_state)
        return agent_fn(agent_state)

    async def _delegate(
        self, agent_fn: Callable, task: str, label: str
    ) -> str:
        context = _CURRENT_CONTEXT.get()
        if context is None:
            return "Error: orchestrator context is not initialized."

        if not isinstance(task, str) or not task.strip():
            return "Error: task must be a non-empty string."

        agent_state: Dict = {
            "task": task.strip(),
            "code": context.get("code", ""),
            "docs": context.get("docs", ""),
            "search_results": context.get("search_results", ""),
            "checklist": [dict(item) for item in context.get("checklist", [])],
            "test_checklist": [
                dict(item) for item in context.get("test_checklist", [])
            ],
            "generated_files": list(context.get("generated_files", [])),
            "messages": [],
            "error": "",
        }

        try:
            update = await self._run_agent(agent_fn, agent_state)
        except Exception as e:
            error = self.llm_errors.format_error(e)
            context["error"] = error
            return f"Error from {label} agent: {error}"

        if not isinstance(update, dict):
            error = (
                f"Error from {label} agent: expected a state dict, "
                f"got {type(update).__name__}."
            )
            context["error"] = error
            return error

        for key in ("checklist", "test_checklist", "generated_files"):
            if key in update and isinstance(update[key], list):
                context[key] = update[key]

        for key in ("code", "docs", "search_results"):
            if update.get(key):
                context[key] = update[key]

        if update.get("error"):
            context["error"] = str(update["error"])
            return f"Error from {label} agent: {update['error']}"

        context["error"] = ""
        summary = (
            update.get("code")
            or update.get("docs")
            or update.get("search_results")
            or f"The {label} agent completed the task."
        )
        files = context.get("generated_files", [])
        files_line = ", ".join(files) if files else "none"
        return (
            f"{label.capitalize()} agent result:\n{summary}\n"
            f"Generated files: {files_line}"
        )

    async def orchestrate(self, state: State) -> Dict:
        checklist = [dict(item) for item in state.get("checklist", [])]
        test_checklist = [dict(item) for item in state.get("test_checklist", [])]
        generated_files = list(state.get("generated_files", []))

        context: Dict = {
            "task": state.get("task", ""),
            "code": state.get("code", ""),
            "docs": state.get("docs", ""),
            "search_results": "",
            "checklist": checklist,
            "test_checklist": test_checklist,
            "generated_files": generated_files,
            "messages": [],
            "error": "",
        }

        task_text = context["task"]
        if not isinstance(task_text, str) or not task_text.strip():
            return {**context, "error": "Error: task cannot be empty."}

        token = _CURRENT_CONTEXT.set(context)
        try:
            system_text = self.orchestrator_prompt.get_orchestrator_prompt(
                available_tools=", ".join(self.tools_by_name.keys())
            )
            task_msg = HumanMessage(content=task_text)
            new_messages: List[AnyMessage] = [task_msg]
            messages: List[AnyMessage] = [
                SystemMessage(content=system_text),
                *state.get("messages", []),
                task_msg,
            ]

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
                        "docs": context["docs"],
                        "checklist": context["checklist"],
                        "test_checklist": context["test_checklist"],
                        "generated_files": context["generated_files"],
                        "messages": new_messages,
                        "error": context["error"],
                    }

                for tool_call in response.tool_calls:
                    tool_obj = self.tools_by_name.get(tool_call["name"])
                    try:
                        if tool_obj is None:
                            tool_result = f"Error: unknown tool '{tool_call['name']}'"
                        else:
                            tool_result = await tool_obj.ainvoke(tool_call["args"])
                    except Exception as e:
                        tool_result = f"Error: {e}"

                    tool_msg = ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call["id"],
                    )
                    messages.append(tool_msg)
                    new_messages.append(tool_msg)

            return {
                **context,
                "code": "",
                "messages": new_messages,
                "error": "Max tool iterations reached",
            }
        except Exception as e:
            return {
                **context,
                "code": "",
                "messages": new_messages,
                "error": self.llm_errors.format_error(e),
            }
        finally:
            _CURRENT_CONTEXT.reset(token)
