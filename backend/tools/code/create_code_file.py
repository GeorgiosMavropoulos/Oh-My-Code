from __future__ import annotations
"""Tools allowing LLM agents to safely create, read, and inspect code files.

All file operations are strictly confined to a designated workspace directory
(defaulting to the current working directory, i.e. the folder the user started
the agent in) to stay synchronized with `CodeExecutionTool` and prevent
path-traversal access outside that folder.
"""


import subprocess
from pathlib import Path
from langchain_core.tools import StructuredTool


class CodeTool:
    """Provides sandboxed file creation, reading, and test-summary tools."""

    def __init__(self, workdir: str | Path | None = None) -> None:
        """Initialize `CodeTool` bound to a specific workspace directory.

        Args:
            workdir: Base folder where all generated files are stored and read.
                Defaults to the current working directory (the folder the user
                started the agent in). Must match the `workdir` used by
                `CodeExecutionTool`.
        """
        self.workdir = Path(workdir).resolve() if workdir is not None else Path.cwd().resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)

    def _resolve_safe_path(self, filename: str) -> Path | None:
        """Resolve `filename` inside `self.workdir` and block path traversal."""
        if not filename or not isinstance(filename, str) or not filename.strip():
            return None
        target = (self.workdir / filename).resolve()
        if not target.is_relative_to(self.workdir) or target == self.workdir:
            return None
        return target

    def create_code_file(self, filename: str, code: str) -> str:
        """Create or overwrite a file inside the workspace with the given code.

        Args:
            filename: Relative file path inside the workspace (e.g., 'main.py'
                or 'src/utils.py').
            code: The complete, runnable source code to write into the file.

        Returns:
            A success message or an error string if validation or writing fails.
        """
        target = self._resolve_safe_path(filename)
        if target is None:
            return f"Error: Invalid or unsafe filename '{filename}'."

        if code is None or not isinstance(code, str):
            return "Error: Code content must be a valid string."

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(code, encoding="utf-8")
            rel_path = target.relative_to(self.workdir).as_posix()
            return f"Success: Code written to '{rel_path}'."
        except OSError as e:
            return f"Error: Cannot write code to '{filename}': {e}"

    def read_file(self, filename: str) -> str:
        """Read a file from the workspace directory.

        Args:
            filename: Relative path of the file inside the workspace.

        Returns:
            The contents of the file as a string, or an error message.
        """
        target = self._resolve_safe_path(filename)
        if target is None:
            return f"Error: Invalid or unsafe filename '{filename}'."

        if not target.is_file():
            return f"Error: File not found: '{filename}'."

        try:
            return target.read_text(encoding="utf-8")
        except OSError as e:
            return f"Error: Cannot read file '{filename}': {e}"

    def display_covered_testing(self, test_cases: list[str]) -> str:
        """Format all covered test cases into a numbered list.

        Args:
            test_cases: A list of test case descriptions covered by the suite.

        Returns:
            A numbered string listing all covered test cases, or an error message.
        """
        if not isinstance(test_cases, list) or not test_cases:
            return "Error: test_cases must be a non-empty list of strings."

        cleaned = []
        for i, tc in enumerate(test_cases, start=1):
            if not isinstance(tc, str) or not tc.strip():
                return f"Error: Test case at position {i} must be a non-empty string."
            cleaned.append(f"{i}. {tc.strip()}")

        return "\n".join(cleaned)

    
    def run_ls(self, directory_path: str = ".") -> str:
        """List available files and folders inside a workspace directory."""
        if directory_path in ("", "."):
            target = self.workdir
        else:
            target = self._resolve_safe_path(directory_path)

        if target is None or not target.is_dir():
            return f"Error: Directory not found or outside workspace: '{directory_path}'."

        items = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return "\n".join(items) if items else "(empty directory)"


    def edit_file(self, filename: str, old_code: str, new_code: str) -> str:
        """Replace a specific, unique snippet of code inside an existing file.

        Use this tool to fix bugs or update parts of a file without rewriting
        the entire file. Read the file first with `read_file` to make sure
        `old_code` matches the exact text and indentation.

        Args:
            filename: Relative path of the file inside the workspace.
            old_code: The exact existing code block to replace. Must appear
                exactly once in the file.
            new_code: The replacement code block.

        Returns:
            A success message or a descriptive error if the file is missing,
            `old_code` is not found, or `old_code` matches multiple locations.
        """
        target = self._resolve_safe_path(filename)
        if target is None:
            return f"Error: Invalid or unsafe filename '{filename}'."

        if not target.is_file():
            return f"Error: File not found: '{filename}'."

        if not old_code or not isinstance(old_code, str):
            return "Error: 'old_code' must be a non-empty string."

        if new_code is None or not isinstance(new_code, str):
            return "Error: 'new_code' must be a valid string."

        try:
            content = target.read_text(encoding="utf-8")
        except OSError as e:
            return f"Error: Cannot read file '{filename}': {e}"

        occurrences = content.count(old_code)
        if occurrences == 0:
            return (
                f"Error: 'old_code' was not found in '{filename}'. "
                "Call `read_file` first to verify exact text and indentation."
            )
        if occurrences > 1:
            return (
                f"Error: 'old_code' matched {occurrences} locations in '{filename}'. "
                "Include more surrounding lines so the match is unique."
            )

        updated_content = content.replace(old_code, new_code, 1)
        try:
            target.write_text(updated_content, encoding="utf-8")
            rel_path = target.relative_to(self.workdir).as_posix()
            return f"Success: Edited '{rel_path}'."
        except OSError as e:
            return f"Error: Cannot write changes to '{filename}': {e}"

    def as_tools(self) -> list[StructuredTool]:
        """Expose all file and reporting methods as LangChain tools."""
        return [
            StructuredTool.from_function(self.create_code_file),
            StructuredTool.from_function(self.read_file),
            StructuredTool.from_function(self.display_covered_testing),
            StructuredTool.from_function(self.run_ls),
            StructuredTool.from_function(self.edit_file),]

"""Tools allowing LLM agents to safely create, read, and inspect code files.

All file operations are strictly confined to a designated workspace directory
(defaulting to the current working directory, i.e. the folder the user started
the agent in) to stay synchronized with `CodeExecutionTool` and prevent
path-traversal access outside that folder.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from langchain_core.tools import StructuredTool


class CodeTool:
    """Provides sandboxed file creation, reading, and test-summary tools."""

    def __init__(self, workdir: str | Path | None = None) -> None:
        """Initialize `CodeTool` bound to a specific workspace directory.

        Args:
            workdir: Base folder where all generated files are stored and read.
                Defaults to the current working directory (the folder the user
                started the agent in). Must match the `workdir` used by
                `CodeExecutionTool`.
        """
        self.workdir = Path(workdir).resolve() if workdir is not None else Path.cwd().resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)

    def _resolve_safe_path(self, filename: str) -> Path | None:
        """Resolve `filename` inside `self.workdir` and block path traversal."""
        if not filename or not isinstance(filename, str) or not filename.strip():
            return None
        target = (self.workdir / filename).resolve()
        if not target.is_relative_to(self.workdir) or target == self.workdir:
            return None
        return target

    def create_code_file(self, filename: str, code: str) -> str:
        """Create or overwrite a file inside the workspace with the given code.

        Args:
            filename: Relative file path inside the workspace (e.g., 'main.py'
                or 'src/utils.py').
            code: The complete, runnable source code to write into the file.

        Returns:
            A success message or an error string if validation or writing fails.
        """
        target = self._resolve_safe_path(filename)
        if target is None:
            return f"Error: Invalid or unsafe filename '{filename}'."

        if code is None or not isinstance(code, str):
            return "Error: Code content must be a valid string."

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(code, encoding="utf-8")
            rel_path = target.relative_to(self.workdir).as_posix()
            return f"Success: Code written to '{rel_path}'."
        except OSError as e:
            return f"Error: Cannot write code to '{filename}': {e}"

    def read_file(self, filename: str) -> str:
        """Read a file from the workspace directory.

        Args:
            filename: Relative path of the file inside the workspace.

        Returns:
            The contents of the file as a string, or an error message.
        """
        target = self._resolve_safe_path(filename)
        if target is None:
            return f"Error: Invalid or unsafe filename '{filename}'."

        if not target.is_file():
            return f"Error: File not found: '{filename}'."

        try:
            return target.read_text(encoding="utf-8")
        except OSError as e:
            return f"Error: Cannot read file '{filename}': {e}"

    def display_covered_testing(self, test_cases: list[str]) -> str:
        """Format all covered test cases into a numbered list.

        Args:
            test_cases: A list of test case descriptions covered by the suite.

        Returns:
            A numbered string listing all covered test cases, or an error message.
        """
        if not isinstance(test_cases, list) or not test_cases:
            return "Error: test_cases must be a non-empty list of strings."

        cleaned = []
        for i, tc in enumerate(test_cases, start=1):
            if not isinstance(tc, str) or not tc.strip():
                return f"Error: Test case at position {i} must be a non-empty string."
            cleaned.append(f"{i}. {tc.strip()}")

        return "\n".join(cleaned)

    
    def run_ls(self, directory_path: str = ".") -> str:
        """List available files and folders inside a workspace directory."""
        if directory_path in ("", "."):
            target = self.workdir
        else:
            target = self._resolve_safe_path(directory_path)

        if target is None or not target.is_dir():
            return f"Error: Directory not found or outside workspace: '{directory_path}'."

        items = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return "\n".join(items) if items else "(empty directory)"


    def edit_file(self, filename: str, old_code: str, new_code: str) -> str:
        """Replace a specific, unique snippet of code inside an existing file.

        Use this tool to fix bugs or update parts of a file without rewriting
        the entire file. Read the file first with `read_file` to make sure
        `old_code` matches the exact text and indentation.

        Args:
            filename: Relative path of the file inside the workspace.
            old_code: The exact existing code block to replace. Must appear
                exactly once in the file.
            new_code: The replacement code block.

        Returns:
            A success message or a descriptive error if the file is missing,
            `old_code` is not found, or `old_code` matches multiple locations.
        """
        target = self._resolve_safe_path(filename)
        if target is None:
            return f"Error: Invalid or unsafe filename '{filename}'."

        if not target.is_file():
            return f"Error: File not found: '{filename}'."

        if not old_code or not isinstance(old_code, str):
            return "Error: 'old_code' must be a non-empty string."

        if new_code is None or not isinstance(new_code, str):
            return "Error: 'new_code' must be a valid string."

        try:
            content = target.read_text(encoding="utf-8")
        except OSError as e:
            return f"Error: Cannot read file '{filename}': {e}"

        occurrences = content.count(old_code)
        if occurrences == 0:
            return (
                f"Error: 'old_code' was not found in '{filename}'. "
                "Call `read_file` first to verify exact text and indentation."
            )
        if occurrences > 1:
            return (
                f"Error: 'old_code' matched {occurrences} locations in '{filename}'. "
                "Include more surrounding lines so the match is unique."
            )

        updated_content = content.replace(old_code, new_code, 1)
        try:
            target.write_text(updated_content, encoding="utf-8")
            rel_path = target.relative_to(self.workdir).as_posix()
            return f"Success: Edited '{rel_path}'."
        except OSError as e:
            return f"Error: Cannot write changes to '{filename}': {e}"

    def as_tools(self) -> list[StructuredTool]:
        """Expose all file and reporting methods as LangChain tools."""
        return [
            StructuredTool.from_function(self.create_code_file),
            StructuredTool.from_function(self.read_file),
            StructuredTool.from_function(self.display_covered_testing),
            StructuredTool.from_function(self.run_ls),
            StructuredTool.from_function(self.edit_file),
        ]
