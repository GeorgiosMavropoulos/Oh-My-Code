"""Test-writing agent node for the code-generation workflow.

This module implements `TestWriter`, a LangGraph node responsible for reading
generated application code, authoring unit tests, and updating workflow
progress checklists. It manages an iterative tool-calling loop with an LLM
client and handles file creation, editing, checklist updates, and API
error formatting.

Classes:
    TestWriter: Coordinates LLM tool calls to read source files, write test
        files, and return updated graph state.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from backend.api_errors.error_mapping import LLMErrors
from backend.llm.llm_client import LLMClient, MODEL_ENV, get_api_key
from backend.prompts.test_code_prompt.tester_prompt import TestPrompt
from backend.state.state import State
from backend.tools.agent.checklist_tools import ChecklistTool
from backend.tools.code.create_code_file import CodeTool
from backend.tools.git.git_commands_execution_tool import (
    GitExecutionTool,
    GitRepositoryNotInitializedError,
)
from backend.tools.agent.tool_thought import ThoughtTool


class TestWriter:
    """LangGraph agent node that reads generated code and writes unit tests."""

    __test__ = False

    _GIT_ACTIONS = {
        "branch": "view_git_branch",
        "view_git_branch": "view_git_branch",
        "status": "view_git_status",
        "view_git_status": "view_git_status",
        "checkout": "change_branch",
        "change_branch": "change_branch",
        "delete": "delete_branch",
        "delete_branch": "delete_branch",
        "push": "push_changes",
        "push_changes": "push_changes",
        "commit": "execute_commit",
        "execute_commit": "execute_commit",
    }
    _BRANCH_ACTIONS = ("change_branch", "delete_branch", "push_changes")
    _COMMIT_ACTION = "execute_commit"

    def __init__(self, workdir: str | Path | None = None) -> None:
        """Initialize the LLM client, workspace-bound file tools, and prompt."""
        model = os.getenv(MODEL_ENV)
        api_key = get_api_key()
        temp = 0.5

        self.llm = LLMClient(model, temp, api_key)
        self.testing_tool = CodeTool(workdir=workdir)
        self.git_tool = self._create_git_tool(workdir)
        self.check_list_tool = ChecklistTool()
        self.llm_errors = LLMErrors()
        self.test_prompt = TestPrompt()

        self.tools = [
            *self.testing_tool.as_tools(),  # create_code_file, edit_file, read_file, display_covered_testing
            *(self.git_tool.as_tools() if self.git_tool is not None else []),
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

                # Convert response content to str in case provider returns content blocks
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
                "error": self.llm_errors.format_error(e),
            }

    async def execute_git_commands(
        self,
        branch_name: str | None = None,
        repository: str | None = None,
        workdir: str | Path | None = None,
        git_action: str | None = None,
        commit_message: str | None = None,
    ) -> str:
        """Run a git action on a repository outside the test generation loop.

        Executes a single git operation through `GitExecutionTool` without
        invoking the LLM tool-calling loop, so it can be called after test
        generation finishes (for example from a workflow node or CLI flow) to
        inspect, organize, or publish the generated work.

        Args:
            branch_name: Branch the action applies to. Required for the
                `checkout`, `delete`, and `push` actions.
            repository: Optional remote name used by the `push` action.
                Defaults to `"origin"` and must be a remote the user has
                already configured in the repository.
            workdir: Optional repository directory to run the git command in.
                Defaults to the agent's shared workspace directory.
            git_action: Action to perform. Supported values: `"branch"`,
                `"status"`, `"checkout"`, `"delete"`, `"commit"`, and `"push"`.
                The underlying method names (`view_git_branch`,
                `view_git_status`, `change_branch`, `delete_branch`,
                `execute_commit`, `push_changes`) are accepted as aliases.
            commit_message: Commit message supplied by the user. Required for
                the `commit` action.

        Returns:
            The git command output as a string, or a validation error message
            when the action or its required parameters are missing or invalid.
        """
        resolved_action = self._GIT_ACTIONS.get(
            git_action.strip() if isinstance(git_action, str) else git_action
        )
        if resolved_action is None:
            supported = ", ".join(sorted(self._GIT_ACTIONS))
            return f"Error: unsupported git_action '{git_action}'. Supported actions: {supported}."

        parameter_error = self._validate_git_command_parameters(
            git_action, resolved_action, branch_name, commit_message
        )
        if parameter_error is not None:
            return parameter_error

        try:
            git_tool = self._git_tool_for(workdir)
        except (GitRepositoryNotInitializedError, TypeError, ValueError) as exc:
            return f"Error: {exc}"
        if git_tool is None:
            return (
                f"Error: '{self.testing_tool.workdir}' is not an initialized git repository. "
                "Run 'git init' in that directory first."
            )

        return self._dispatch_git_action(
            git_tool, resolved_action, branch_name, repository, commit_message
        )

    def _create_git_tool(self, workdir: str | Path | None) -> GitExecutionTool | None:
        """Create the git tool, or return None when the workspace is not a repo.

        Args:
            workdir: Shared workspace directory passed to the agent.

        Returns:
            A `GitExecutionTool` bound to the workspace, or `None` when that
            directory is not an initialized git repository. Missing git
            support never prevents the agent from writing tests.
        """
        try:
            return GitExecutionTool(workdir=workdir)
        except GitRepositoryNotInitializedError:
            return None

    def _git_tool_for(self, workdir: str | Path | None) -> GitExecutionTool | None:
        """Return a git tool bound to `workdir`, or the agent's own workspace.

        Args:
            workdir: Optional repository directory to target, or `None` to use
                the agent's own git tool.

        Returns:
            A `GitExecutionTool` for the requested directory, or `None` when
            the agent's own workspace is not an initialized git repository.

        Raises:
            GitRepositoryNotInitializedError: If an explicit `workdir` is not
                an initialized git repository.
        """
        if workdir is None:
            return self.git_tool
        return GitExecutionTool(workdir=workdir)

    def _validate_git_command_parameters(
        self,
        git_action: str | None,
        action: str,
        branch_name: str | None,
        commit_message: str | None,
    ) -> str | None:
        """Validate that every parameter required by `action` was provided.

        Args:
            git_action: Raw action name from the caller, used in error messages.
            action: Resolved `GitExecutionTool` method name.
            branch_name: Branch name supplied by the caller.
            commit_message: Commit message supplied by the caller.

        Returns:
            An error message when a required parameter is missing, otherwise
            `None`.
        """
        if action in self._BRANCH_ACTIONS and (
            not isinstance(branch_name, str) or not branch_name.strip()
        ):
            return f"Error: branch_name is required for git_action '{git_action}'."
        if action == self._COMMIT_ACTION and (
            not isinstance(commit_message, str) or not commit_message.strip()
        ):
            return f"Error: commit_message is required for git_action '{git_action}'."
        return None

    def _dispatch_git_action(
        self,
        git_tool: GitExecutionTool,
        action: str,
        branch_name: str | None,
        repository: str | None,
        commit_message: str | None = None,
    ) -> str:
        """Invoke the resolved `GitExecutionTool` method for the given action.

        Args:
            git_tool: Git tool bound to the target repository.
            action: Resolved `GitExecutionTool` method name.
            branch_name: Validated branch name for branch-based actions.
            repository: Optional remote name for push actions.
            commit_message: Validated commit message for the commit action.

        Returns:
            The git command output or validation error string.
        """
        if action == "view_git_branch":
            return git_tool.view_git_branch()
        if action == "view_git_status":
            return git_tool.view_git_status()
        if action == "change_branch":
            return git_tool.change_branch(branch_name)
        if action == "delete_branch":
            return git_tool.delete_branch(branch_name)
        if action == "execute_commit":
            return git_tool.execute_commit(commit_message)
        return git_tool.push_changes(repository or "origin", branch_name)
