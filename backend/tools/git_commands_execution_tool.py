"""Git execution tools allowing agents to inspect and manage a repository.

This module defines `GitExecutionTool`, which exposes a small set of safe git
operations (status, branch listing, branch creation, branch deletion, staging
files, commit, and push) to coding and testing agents. Every command is executed without a
shell using an argument list, inside a fixed working directory, and after
validating all user-supplied values. Pushes are restricted to remotes that the
user has already configured in the repository.

Classes:
    GitRepositoryNotInitializedError: Raised when the target directory is not
        an initialized git repository.
    GitExecutionTool: Runs validated git subcommands and exposes them as
        LangChain `StructuredTool` objects.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from langchain_core.tools import StructuredTool

FEATURE_PREFIX = "feature/"
_BRANCH_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._/-]+$")
_REMOTE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._/-]+$")


class GitRepositoryNotInitializedError(ValueError):
    """Raised when a directory is not an initialized git repository."""


class GitExecutionTool:
    """Executes a restricted set of git commands for agent workflows.

    Attributes:
        workdir: Resolved path to the git repository used as the command cwd.
        timeout_seconds: Maximum time allowed for a single git command.
    """

    def __init__(
        self,
        workdir: str | Path | None = None,
        timeout_seconds: int = 30,
    ) -> None:
        """Initialize the git execution tool bound to a repository directory.

        Args:
            workdir: Directory where git commands are executed. Defaults to
                the current working directory (the folder the user started
                the agent in). Must be an existing directory.

            timeout_seconds: Timeout in seconds for each git subprocess. Must
                be a positive integer.

        Raises:
            TypeError: If `workdir` is not a string, `Path`, or `None`, or if
                `timeout_seconds` is not an integer.
            ValueError: If `workdir` does not exist or is not a directory, or
                if `timeout_seconds` is not positive.
            GitRepositoryNotInitializedError: If `workdir` is not an
                initialized git repository.
        """
        self.workdir = self._resolve_workdir(workdir)
        self.timeout_seconds = self._validate_timeout(timeout_seconds)
        self._ensure_repository_initialized()

    # --- Private validation helpers ---

    def _resolve_workdir(self, workdir: str | Path | None) -> Path:
        """Validate and resolve the working directory argument.

        Args:
            workdir: Candidate repository directory, or `None` to use the
                current working directory.

        Returns:
            The resolved path of an existing directory.

        Raises:
            TypeError: If `workdir` is not a string, `Path`, or `None`.
            ValueError: If the resolved path does not exist or is not a
                directory.
        """
        if workdir is None:
            return Path.cwd().resolve()
        if not isinstance(workdir, (str, Path)):
            raise TypeError("workdir must be a string, Path, or None.")
        if isinstance(workdir, str) and not workdir.strip():
            raise ValueError("workdir must be a non-empty path.")
        resolved = Path(workdir).resolve()
        if not resolved.exists():
            raise ValueError(f"workdir does not exist: '{workdir}'.")
        if not resolved.is_dir():
            raise ValueError(f"workdir is not a directory: '{workdir}'.")
        return resolved

    def _validate_timeout(self, timeout_seconds: int) -> int:
        """Validate the per-command timeout argument.

        Args:
            timeout_seconds: Candidate timeout in seconds.

        Returns:
            The validated timeout value.

        Raises:
            TypeError: If `timeout_seconds` is not an integer.
            ValueError: If `timeout_seconds` is not a positive integer.
        """
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int):
            raise TypeError("timeout_seconds must be an integer.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive integer.")
        return timeout_seconds

    def _ensure_repository_initialized(self) -> None:
        """Verify that `self.workdir` is inside an initialized git repository.

        Raises:
            GitRepositoryNotInitializedError: If git is unavailable, the
                directory is outside any work tree, or no repository has been
                initialized there yet.
        """
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=self.workdir,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self.timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise GitRepositoryNotInitializedError(
                "git executable not found on PATH."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise GitRepositoryNotInitializedError(
                f"timed out while checking whether '{self.workdir}' is a git repository."
            ) from exc

        if result.returncode != 0 or result.stdout.strip() != "true":
            raise GitRepositoryNotInitializedError(
                f"'{self.workdir}' is not an initialized git repository. "
                "Run 'git init' in that directory first."
            )

    # --- Private helpers ---

    def _run_git(self, args: list[str]) -> str:
        """Run a git subcommand inside `self.workdir` and format its output.

        Args:
            args: Git arguments without the leading `git` executable, e.g.
                `["branch"]` or `["commit", "-m", "message"]`.

        Returns:
            A string starting with `exit code <n>` followed by the combined
            stdout and stderr, or an error message when git is unavailable or
            the command times out.
        """
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=self.workdir,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self.timeout_seconds,
            )
        except FileNotFoundError:
            return "Error: git executable not found on PATH."
        except subprocess.TimeoutExpired:
            return f"Error: git {' '.join(args)} timed out after {self.timeout_seconds}s."

        output = (result.stdout + result.stderr).strip()
        return f"exit code {result.returncode}\n{output}"

    def _validate_branch_name(self, branch_name: str) -> str | None:
        """Return an error message if `branch_name` is not a safe git ref.

        Args:
            branch_name: Candidate branch name.

        Returns:
            An error string when invalid, otherwise `None`.
        """
        if not isinstance(branch_name, str) or not branch_name.strip():
            return "Error: branch_name must be a non-empty string."
        name = branch_name.strip()
        if name.startswith("-") or not _BRANCH_NAME_PATTERN.match(name):
            return f"Error: invalid branch name '{branch_name}'."
        if ".." in name or name.endswith("/") or name.endswith(".lock"):
            return f"Error: invalid branch name '{branch_name}'."
        return None

    def _to_feature_branch(self, branch_name: str) -> str:
        """Normalize a branch name to the `feature/<name>` convention.

        Args:
            branch_name: Raw branch name, with or without the `feature/` prefix.

        Returns:
            The branch name prefixed with `feature/` when it is missing.
        """
        name = branch_name.strip()
        if name.startswith(FEATURE_PREFIX):
            return name
        return f"{FEATURE_PREFIX}{name}"

    def _validate_commit_message(self, commit_message: str) -> str | None:
        """Return an error message if `commit_message` is not usable.

        Args:
            commit_message: Candidate commit message.

        Returns:
            An error string when invalid, otherwise `None`.
        """
        if not isinstance(commit_message, str) or not commit_message.strip():
            return "Error: commit_message must be a non-empty string."
        return None

    def _normalize_filepaths(
        self, filepaths: list[str] | str
    ) -> tuple[list[str] | None, str | None]:
        """Validate and normalize file paths supplied for staging.

        Args:
            filepaths: A single path string or a list of paths. Entries may be
                bare filenames, relative paths, or `.` to stage everything.

        Returns:
            A tuple of the cleaned path list and an error message. The cleaned
            list is `None` when validation fails, otherwise the error is
            `None`.
        """
        if isinstance(filepaths, str):
            filepaths = [filepaths]
        if not isinstance(filepaths, list):
            return None, "Error: filepaths must be a string or a list of strings."
        if not filepaths:
            return None, "Error: filepaths must contain at least one path."

        cleaned: list[str] = []
        for entry in filepaths:
            if not isinstance(entry, str) or not entry.strip():
                return None, "Error: every filepath must be a non-empty string."
            path = entry.strip()
            if path.startswith("-"):
                return None, f"Error: invalid filepath '{entry}'."
            candidate = Path(path)
            if (
                candidate.is_absolute()
                or candidate.anchor
                or path.startswith(("/", "\\"))
                or ".." in candidate.parts
            ):
                return None, f"Error: filepath must stay inside the repository: '{entry}'."
            cleaned.append(path)
        return cleaned, None

    def _validate_remote(self, repository: str) -> str | None:
        """Return an error message if `repository` is not a safe remote name.

        Args:
            repository: Remote name (e.g. `origin`) or repository reference.

        Returns:
            An error string when invalid, otherwise `None`.
        """
        if not isinstance(repository, str) or not repository.strip():
            return "Error: repository must be a non-empty string."
        name = repository.strip()
        if name.startswith("-") or not _REMOTE_NAME_PATTERN.match(name):
            return f"Error: invalid repository name '{repository}'."
        return None

    def _get_configured_remotes(self) -> list[str] | None:
        """List remote names configured in the repository.

        Returns:
            The remote names returned by `git remote`, or `None` if git cannot
            be executed or the directory is not a git repository.
        """
        try:
            result = subprocess.run(
                ["git", "remote"],
                cwd=self.workdir,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self.timeout_seconds,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0:
            return None
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    def _validate_remote_is_configured(self, repository: str) -> str | None:
        """Reject a push target that the user has not configured as a remote.

        Args:
            repository: Remote name supplied for the push.

        Returns:
            An error string when the repository is not a configured git remote,
            otherwise `None`.
        """
        remotes = self._get_configured_remotes()
        if remotes is None:
            return (
                "Error: cannot read git remotes. "
                f"'{self.workdir}' must be an initialized git repository."
            )
        if repository.strip() not in remotes:
            available = ", ".join(remotes) if remotes else "(none)"
            return (
                f"Error: '{repository}' is not a git remote configured by the user. "
                f"Available remotes: {available}."
            )
        return None

    # --- Public tool methods ---

    def view_git_branch(self) -> str:
        """List local branches in the repository.

        Executes `git branch`.

        Returns:
            Command output with the exit code, or a validation error.
        """
        return self._run_git(["branch"])

    def view_git_status(self) -> str:
        """Show the working tree status of the repository.

        Executes `git status`.

        Returns:
            Command output with the exit code.
        """
        return self._run_git(["status"])

    def change_branch(self, branch_name: str) -> str:
        """Create and switch to a feature branch.

        Executes `git checkout -b feature/<branch_name>`. If `branch_name`
        already starts with `feature/`, it is used as-is.

        Args:
            branch_name: Name of the new branch without the `feature/` prefix.

        Returns:
            Command output with the exit code, or a validation error.
        """
        error = self._validate_branch_name(branch_name)
        if error is not None:
            return error
        feature_branch = self._to_feature_branch(branch_name)
        return self._run_git(["checkout", "-b", feature_branch])

    def delete_branch(self, branch_name: str) -> str:
        """Delete a feature branch.

        Executes `git branch -d feature/<branch_name>`. If `branch_name`
        already starts with `feature/`, it is used as-is.

        Args:
            branch_name: Name of the branch to delete without the `feature/`
                prefix.

        Returns:
            Command output with the exit code, or a validation error.
        """
        error = self._validate_branch_name(branch_name)
        if error is not None:
            return error
        feature_branch = self._to_feature_branch(branch_name)
        return self._run_git(["branch", "-d", feature_branch])

    def git_add(self, filepaths: list[str] | str) -> str:
        """Stage files for the next commit.

        Executes `git add -- <filepaths>`. Accepts a list of file paths, a
        single file path, bare filenames, or `.` to stage all changes.

        Args:
            filepaths: File path or list of file paths to stage. Use `["."]`
                or `"."` to stage every change in the repository.

        Returns:
            Command output with the exit code, or a validation error.
        """
        cleaned, error = self._normalize_filepaths(filepaths)
        if error is not None:
            return error
        return self._run_git(["add", "--", *cleaned])

    def execute_commit(self, commit_message: str) -> str:
        """Commit staged changes with the given message.

        Executes `git commit -m "<commit_message>"`.

        Args:
            commit_message: Message describing the commit.

        Returns:
            Command output with the exit code, or a validation error.
        """
        error = self._validate_commit_message(commit_message)
        if error is not None:
            return error
        return self._run_git(["commit", "-m", commit_message])

    def push_changes(self, repository: str, branch: str) -> str:
        """Push a branch to a remote repository configured by the user.

        Executes `git push <repository> <branch>`. The `repository` value must
        match a remote name already configured in the repository (see
        `git remote`); arbitrary URLs or unknown remote names are rejected.

        Args:
            repository: Configured remote name such as `origin`.
            branch: Branch name to push.

        Returns:
            Command output with the exit code, or a validation error.
        """
        repo_error = self._validate_remote(repository)
        if repo_error is not None:
            return repo_error
        configured_error = self._validate_remote_is_configured(repository)
        if configured_error is not None:
            return configured_error
        branch_error = self._validate_branch_name(branch)
        if branch_error is not None:
            return branch_error
        return self._run_git(["push", repository.strip(), branch.strip()])

    def as_tools(self) -> list[StructuredTool]:
        """Expose all git methods as LangChain tools.

        Returns:
            A list of `StructuredTool` objects ready to be passed to
            `bind_tools`.
        """
        return [
            StructuredTool.from_function(self.view_git_branch),
            StructuredTool.from_function(self.view_git_status),
            StructuredTool.from_function(self.change_branch),
            StructuredTool.from_function(self.delete_branch),
            StructuredTool.from_function(self.git_add),
            StructuredTool.from_function(self.execute_commit),
            StructuredTool.from_function(self.push_changes),
        ]
