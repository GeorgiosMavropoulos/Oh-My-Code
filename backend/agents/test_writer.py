"""Test-writing agent node for the code-generation workflow.

This module implements `TestWriter`, a LangGraph node responsible for reading
generated application code, authoring unit tests, and updating workflow
progress checklists. It manages an iterative tool-calling loop with a Gemini
LLM client and handles file creation, editing, checklist updates, and API
error formatting.

Classes:
    TestWriter: Coordinates LLM tool calls to read source files, write test
        files, and return updated graph state.
"""

import os
from typing import Dict, List

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from backend.api_errors.gemini_errors import GeminiErrors
from backend.llm.llm_client import LLMClient, MODEL_ENV, get_api_key
from backend.prompts.test_code_prompt.tester_prompt import TestPrompt
from backend.state.state import State
from backend.tools.checklist_tools import ChecklistTool
from backend.tools.create_code_file import CodeTool
from backend.tools.tool_thought import ThoughtTool


class TestWriter:
    """LangGraph agent node that reads generated code and writes unit tests."""

    __test__ = False

    def __init__(self, workdir: str = "generated") -> None:
        """Initialize the LLM client, workspace-bound file tools, and prompt."""
        model = os.getenv(MODEL_ENV)
        api_key = get_api_key()
        temp = 0.5

        self.llm = LLMClient(model, temp, api_key)
        self.testing_tool = CodeTool(workdir=workdir)
        self.check_list_tool = ChecklistTool()
        self.gemini_errors = GeminiErrors()
        self.test_prompt = TestPrompt()

        self.tools = [
            *self.testing_tool.as_tools(),  # create_code_file, edit_file, read_file, display_covered_testing
            ChecklistTool.add_step,
            ChecklistTool.complete_step,
            ThoughtTool.tool_thought,   # tool_thought (prints reasoning to terminal)
        ]
        self.tools_by_name = {t.name: t for t in self.tools}

        self.llm_with_tools = self.llm.client.bind_tools(self.tools)

    def _execute_tool_call(
        self,
        tool_call: Dict,
        generated_files: List[str],
        checklist: List[Dict],
    ) -> ToolMessage:
        """Execute a single LLM tool call and return its output as a ToolMessage."""
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        try:
            tool_obj = self.tools_by_name.get(tool_name)
            if tool_obj is None:
                tool_result = f"Error: unknown tool '{tool_name}'"

            elif tool_name == "add_step":
                cleaned_step = tool_obj.invoke(tool_args)
                checklist.append({"step": cleaned_step, "done": False})
                tool_result = f"Added step {len(checklist)}: {cleaned_step}"

            elif tool_name == "complete_step":
                tool_result = tool_obj.invoke(tool_args)
                idx = tool_args["index"] - 1
                if 0 <= idx < len(checklist):
                    checklist[idx]["done"] = True
                else:
                    tool_result = f"Error: invalid step index {tool_args['index']}"

            elif tool_name == "tool_thought":
                # Prints the agent's reasoning to the terminal for the user.
                tool_result = tool_obj.invoke(tool_args)

            else:
                # Handles create_code_file, edit_file, read_file, display_covered_testing
                tool_result = tool_obj.invoke(tool_args)
                if (
                    tool_name == "create_code_file"
                    and isinstance(tool_result, str)
                    and tool_result.startswith("Success:")
                ):
                    filename = tool_args.get("filename")
                    if filename and filename not in generated_files:
                        generated_files.append(filename)

        except Exception as e:
            tool_result = f"Error: {e}"

        return ToolMessage(content=str(tool_result), tool_call_id=tool_call["id"])

    async def write_tests(self, state: State) -> Dict:
        """Asynchronously stream, author, and return unit tests for generated files."""
        tool_names = ", ".join(self.tools_by_name.keys())
        # The test writer owns its own checklist. It must never read or write
        # the coding agent's `checklist`, otherwise the coder's completed steps
        # would be replaced by the tester's plan.
        test_checklist = [dict(item) for item in state.get("test_checklist", [])]
        code_files = list(state.get("generated_files", []))
        generated_files = list(code_files)

        system_text = (
            f"{self.test_prompt.get_testing_prompt(available_tools=tool_names, code_files=code_files)}\n\n"
            f"Current test checklist:\n{self.check_list_tool.format_checklist(test_checklist)}"
        )

        task_msg = HumanMessage(content=state["task"])
        new_messages: List[AnyMessage] = [task_msg]

        messages: List[AnyMessage] = [
            SystemMessage(content=system_text),
            *state.get("messages", []),
            task_msg,
        ]

        try:
            for _ in range(20):
                response = None
                async for chunk in self.llm_with_tools.astream(messages):
                    response = chunk if response is None else response + chunk
                messages.append(response)
                new_messages.append(response)

                #convert the response to a str just to be sure because gemini returns errors in dict format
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
                                        "generated_files": generated_files,
                                        "test_checklist": test_checklist,
                                        "messages": new_messages,
                                    }

                for tool_call in response.tool_calls:
                    tool_message = self._execute_tool_call(
                        tool_call, generated_files, test_checklist
                    )
                    messages.append(tool_message)
                    new_messages.append(tool_message)

            return {
                "code": "",
                "generated_files": generated_files,
                "test_checklist": test_checklist,
                "messages": new_messages,
                "error": "Max tool iterations reached",
            }

        except Exception as e:
            return {
                "code": "",
                "generated_files": generated_files,
                "test_checklist": test_checklist,
                "messages": new_messages,
                "error": self.gemini_errors.format_gemini_error(e),
            }
