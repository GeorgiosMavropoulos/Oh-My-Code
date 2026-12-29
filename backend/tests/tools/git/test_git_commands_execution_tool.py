"""Unit tests for the git execution tool and its agent integration.

Coverage includes constructor validation, the not-initialized-repository
exception, every git action (happy path, invalid input, git failures), and the
`execute_git_commands` entry point on `CodingAgent` and `TestWriter`.
"""

import asyncio
import importlib
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from backend.tools.git.git_commands_execution_tool import (
    GitExecutionTool,
    GitRepositoryNotInitializedError,
)

GIT_TOOL_NAMES = {
    "view_git_branch",
    "view_git_status",
    "change_branch",
    "delete_branch",
    "git_add",
    "execute_commit",
    "push_changes",
}

AGENTS = [
    ("backend.agents.coding_agent", "CodingAgent"),
    ("backend.agents.test_writer", "TestWriter"),
]


def _git(cwd, *args):
    """Run a raw git command for test setup and assertions."""
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True
    )


def _init_repo(path, branch="main"):
    """Create an empty git repository with a local identity configured."""
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q", "-b", branch)
    _git(path, "config", "user.email", "dev@example.com")
    _git(path, "config", "user.name", "Dev")
    return path


def _commit_file(repo, filename="app.py", content="print('hi')\n", message="initial commit"):
    """Write, stage, and commit a single file inside `repo`."""
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", filename)
    _git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path):
    """Initialized repository with one commit and no remotes."""
    path = _init_repo(tmp_path / "repo")
    _commit_file(path)
    return path


@pytest.fixture
def repo_with_remote(tmp_path):
    """Initialized repository with one commit and a configured `origin` remote."""
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    path = _init_repo(tmp_path / "repo")
    _git(path, "remote", "add", "origin", str(remote))
    _commit_file(path)
    return path


@pytest.fixture
def plain_dir(tmp_path):
    """Existing directory that is not a git repository."""
    path = tmp_path / "plain"
    path.mkdir()
    return path


def _make_agent(module_name, class_name, workdir=None):
    """Instantiate an agent with its LLM client mocked out."""
    with patch(f"{module_name}.LLMClient") as llm_cls:
        llm_cls.return_value = MagicMock()
        cls = getattr(importlib.import_module(module_name), class_name)
        return cls(workdir=workdir)


def _branch_names(repo):
    """Return the set of local branch names in `repo`."""
    result = _git(repo, "branch", "--format=%(refname:short)")
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


class TestGitExecutionToolInit:
    """Constructor validation and repository initialization checks."""

    def test_defaults_to_current_working_directory(self, repo, monkeypatch):
        """Omitting workdir binds the tool to the current directory."""
        monkeypatch.chdir(repo)
        tool = GitExecutionTool()
        assert tool.workdir == repo.resolve()
        assert tool.timeout_seconds == 30

    def test_accepts_string_and_path_workdir_with_custom_timeout(self, repo):
        """Both str and Path workdirs are accepted along with a custom timeout."""
        str_tool = GitExecutionTool(workdir=str(repo), timeout_seconds=5)
        path_tool = GitExecutionTool(workdir=Path(repo), timeout_seconds=60)
        assert str_tool.workdir == repo.resolve()
        assert path_tool.workdir == repo.resolve()
        assert str_tool.timeout_seconds == 5
        assert path_tool.timeout_seconds == 60

    def test_rejects_missing_workdir(self, tmp_path):
        """A non-existent directory raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            GitExecutionTool(workdir=tmp_path / "missing")

    def test_rejects_file_as_workdir(self, tmp_path):
        """A file path raises ValueError because it is not a directory."""
        file_path = tmp_path / "file.txt"
        file_path.write_text("x", encoding="utf-8")
        with pytest.raises(ValueError, match="not a directory"):
            GitExecutionTool(workdir=file_path)

    def test_rejects_blank_string_workdir(self):
        """Whitespace-only workdir strings raise ValueError."""
        with pytest.raises(ValueError, match="non-empty path"):
            GitExecutionTool(workdir="   ")

    @pytest.mark.parametrize("value", [123, 4.5, ["/tmp"]])
    def test_rejects_non_path_workdir_type(self, value):
        """Non-string, non-Path workdir values raise TypeError."""
        with pytest.raises(TypeError, match="workdir"):
            GitExecutionTool(workdir=value)

    @pytest.mark.parametrize("value", [0, -1, -30])
    def test_rejects_non_positive_timeout(self, repo, value):
        """Zero and negative timeouts raise ValueError."""
        with pytest.raises(ValueError, match="positive integer"):
            GitExecutionTool(workdir=repo, timeout_seconds=value)

    @pytest.mark.parametrize("value", [True, False, 1.5, "30", None])
    def test_rejects_non_integer_timeout(self, repo, value):
        """Booleans, floats, strings, and None are rejected as timeouts."""
        with pytest.raises(TypeError, match="integer"):
            GitExecutionTool(workdir=repo, timeout_seconds=value)

    def test_raises_when_repository_not_initialized(self, plain_dir):
        """A directory without git init raises GitRepositoryNotInitializedError."""
        with pytest.raises(GitRepositoryNotInitializedError, match="not an initialized git repository"):
            GitExecutionTool(workdir=plain_dir)

    def test_not_initialized_error_is_value_error_subclass(self, plain_dir):
        """The custom exception can be caught as a ValueError."""
        with pytest.raises(ValueError):
            GitExecutionTool(workdir=plain_dir)

    def test_accepts_subdirectory_of_initialized_repository(self, repo):
        """A nested folder inside a git work tree is accepted."""
        nested = repo / "src"
        nested.mkdir()
        tool = GitExecutionTool(workdir=nested)
        assert tool.workdir == nested.resolve()

    def test_raises_when_git_binary_is_missing(self, repo):
        """A missing git executable surfaces as the not-initialized exception."""
        with patch(
            "backend.tools.git.git_commands_execution_tool.subprocess.run",
            side_effect=FileNotFoundError("git"),
        ):
            with pytest.raises(
                GitRepositoryNotInitializedError,
                match="git executable not found",
            ):
                GitExecutionTool(workdir=repo)

    def test_raises_when_git_check_times_out(self, repo):
        """A timeout while probing the repository surfaces as the custom error."""
        with patch(
            "backend.tools.git.git_commands_execution_tool.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["git"], 30),
        ):
            with pytest.raises(GitRepositoryNotInitializedError, match="timed out"):
                GitExecutionTool(workdir=repo)


class TestGitExecutionToolCommands:
    """Behaviour of the individual git tool methods."""

    def test_view_git_branch_lists_local_branches(self, repo):
        """view_git_branch reports the current branch and feature branches."""
        tool = GitExecutionTool(workdir=repo)
        tool.change_branch("alpha")
        output = tool.view_git_branch()
        assert output.startswith("exit code 0")
        assert "main" in output
        assert "feature/alpha" in output

    def test_view_git_status_reports_clean_and_dirty_states(self, repo):
        """view_git_status reflects untracked files in the working tree."""
        tool = GitExecutionTool(workdir=repo)
        assert "nothing to commit" in tool.view_git_status()
        (repo / "new_file.txt").write_text("x", encoding="utf-8")
        dirty = tool.view_git_status()
        assert "new_file.txt" in dirty

    def test_change_branch_creates_feature_branch(self, repo):
        """change_branch checks out a new branch prefixed with feature/."""
        tool = GitExecutionTool(workdir=repo)
        output = tool.change_branch("login-flow")
        assert output.startswith("exit code 0")
        assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "feature/login-flow"

    def test_change_branch_does_not_double_prefix(self, repo):
        """A branch name already starting with feature/ is used as-is."""
        tool = GitExecutionTool(workdir=repo)
        tool.change_branch("feature/already")
        assert "feature/already" in _branch_names(repo)
        assert "feature/feature/already" not in _branch_names(repo)

    def test_change_branch_existing_branch_returns_git_error(self, repo):
        """Creating a branch that already exists returns a non-zero exit code."""
        tool = GitExecutionTool(workdir=repo)
        tool.change_branch("dup")
        tool._run_git(["checkout", "main"])
        output = tool.change_branch("dup")
        assert output.startswith("exit code 1")
        assert "already exists" in output

    @pytest.mark.parametrize(
        "branch_name",
        ["", "   ", "-x", "--force", "a b", "x..y", "x/", "x.lock", None, 123],
    )
    def test_change_branch_rejects_invalid_names(self, repo, branch_name):
        """Unsafe or malformed branch names are rejected before running git."""
        tool = GitExecutionTool(workdir=repo)
        output = tool.change_branch(branch_name)
        assert output.startswith("Error:")
        assert _branch_names(repo) == {"main"}

    def test_delete_branch_removes_feature_branch(self, repo):
        """delete_branch removes a feature branch that is not checked out."""
        tool = GitExecutionTool(workdir=repo)
        tool.change_branch("temp")
        tool._run_git(["checkout", "main"])
        output = tool.delete_branch("temp")
        assert output.startswith("exit code 0")
        assert "feature/temp" not in _branch_names(repo)

    def test_delete_branch_respects_existing_feature_prefix(self, repo):
        """delete_branch accepts a name that already includes feature/."""
        tool = GitExecutionTool(workdir=repo)
        tool.change_branch("feature/prefixed")
        tool._run_git(["checkout", "main"])
        output = tool.delete_branch("feature/prefixed")
        assert output.startswith("exit code 0")
        assert _branch_names(repo) == {"main"}

    def test_delete_branch_refuses_current_branch(self, repo):
        """git refuses to delete the currently checked out branch."""
        tool = GitExecutionTool(workdir=repo)
        tool.change_branch("current")
        output = tool.delete_branch("current")
        assert output.startswith("exit code 1")

    def test_delete_branch_missing_branch_returns_git_error(self, repo):
        """Deleting a branch that does not exist returns a non-zero exit code."""
        tool = GitExecutionTool(workdir=repo)
        output = tool.delete_branch("ghost")
        assert output.startswith("exit code 1")

    @pytest.mark.parametrize("branch_name", ["", "-y", None])
    def test_delete_branch_rejects_invalid_names(self, repo, branch_name):
        """Invalid branch names are rejected for deletion as well."""
        tool = GitExecutionTool(workdir=repo)
        assert tool.delete_branch(branch_name).startswith("Error:")

    def test_git_add_stages_single_file(self, repo):
        """git_add stages a single file path or bare filename."""
        tool = GitExecutionTool(workdir=repo)
        (repo / "new_file.txt").write_text("x", encoding="utf-8")
        output = tool.git_add(["new_file.txt"])
        assert output.startswith("exit code 0")
        assert _git(repo, "status", "--short").stdout.strip() == "A  new_file.txt"

    def test_git_add_stages_multiple_files(self, repo):
        """git_add stages every filepath in the list."""
        tool = GitExecutionTool(workdir=repo)
        (repo / "a.txt").write_text("a", encoding="utf-8")
        (repo / "sub").mkdir()
        (repo / "sub" / "b.txt").write_text("b", encoding="utf-8")
        output = tool.git_add(["a.txt", "sub/b.txt"])
        assert output.startswith("exit code 0")
        staged = _git(repo, "diff", "--name-only", "--cached").stdout.split()
        assert set(staged) == {"a.txt", "sub/b.txt"}

    def test_git_add_accepts_single_string_and_dot(self, repo):
        """git_add accepts a bare string and '.' to stage all changes."""
        tool = GitExecutionTool(workdir=repo)
        (repo / "app.py").write_text("print('v2')\n", encoding="utf-8")
        (repo / "extra.txt").write_text("x", encoding="utf-8")
        assert tool.git_add("app.py").startswith("exit code 0")
        assert tool.git_add(".").startswith("exit code 0")
        staged = _git(repo, "diff", "--name-only", "--cached").stdout.split()
        assert set(staged) == {"app.py", "extra.txt"}

    @pytest.mark.parametrize(
        "filepaths",
        [[], "", "   ", ["-f"], ["../outside.txt"], ["/etc/passwd"], [None], [123], None],
    )
    def test_git_add_rejects_invalid_filepaths(self, repo, filepaths):
        """Empty, option-like, and out-of-repo filepaths are rejected."""
        tool = GitExecutionTool(workdir=repo)
        output = tool.git_add(filepaths)
        assert output.startswith("Error:")
        assert _git(repo, "diff", "--cached", "--name-only").stdout.strip() == ""

    def test_execute_commit_commits_staged_changes(self, repo):
        """execute_commit records staged changes with the provided message."""
        tool = GitExecutionTool(workdir=repo)
        (repo / "app.py").write_text("print('updated')\n", encoding="utf-8")
        _git(repo, "add", "app.py")
        output = tool.execute_commit("update greeting")
        assert output.startswith("exit code 0")
        assert _git(repo, "log", "-1", "--pretty=%s").stdout.strip() == "update greeting"

    def test_execute_commit_without_staged_changes_fails(self, repo):
        """Commit fails cleanly when nothing is staged."""
        tool = GitExecutionTool(workdir=repo)
        output = tool.execute_commit("nothing here")
        assert output.startswith("exit code 1")

    @pytest.mark.parametrize("message", ["", "   ", None, 42])
    def test_execute_commit_rejects_invalid_messages(self, repo, message):
        """Empty or non-string commit messages are rejected."""
        tool = GitExecutionTool(workdir=repo)
        output = tool.execute_commit(message)
        assert output.startswith("Error:")

    def test_push_changes_pushes_to_configured_remote(self, repo_with_remote):
        """Pushing to a user-configured remote succeeds."""
        tool = GitExecutionTool(workdir=repo_with_remote)
        output = tool.push_changes("origin", "main")
        assert output.startswith("exit code 0")
        remote_refs = _git(repo_with_remote, "ls-remote", "--heads", "origin", "main")
        assert remote_refs.stdout.strip()

    def test_push_changes_rejects_unconfigured_remote(self, repo_with_remote):
        """A remote the user has not configured is refused."""
        tool = GitExecutionTool(workdir=repo_with_remote)
        output = tool.push_changes("upstream", "main")
        assert output == (
            "Error: 'upstream' is not a git remote configured by the user. "
            "Available remotes: origin."
        )

    def test_push_changes_reports_when_no_remotes_exist(self, repo):
        """A repository without remotes lists the empty remote set in the error."""
        tool = GitExecutionTool(workdir=repo)
        output = tool.push_changes("origin", "main")
        assert "not a git remote configured by the user" in output
        assert "Available remotes: (none)" in output

    @pytest.mark.parametrize(
        "repository",
        ["https://github.com/example/repo.git", "git@github.com:example/repo.git", "--force"],
    )
    def test_push_changes_rejects_urls_and_options(self, repo_with_remote, repository):
        """Repository URLs and option-like values are rejected as remote names."""
        tool = GitExecutionTool(workdir=repo_with_remote)
        assert tool.push_changes(repository, "main").startswith("Error:")

    @pytest.mark.parametrize("branch", ["", "-f", "a b", None])
    def test_push_changes_rejects_invalid_branch(self, repo_with_remote, branch):
        """Invalid push branch names are rejected."""
        tool = GitExecutionTool(workdir=repo_with_remote)
        assert tool.push_changes("origin", branch).startswith("Error:")

    def test_push_changes_unknown_branch_returns_git_error(self, repo_with_remote):
        """Pushing a branch that does not exist returns a non-zero exit code."""
        tool = GitExecutionTool(workdir=repo_with_remote)
        output = tool.push_changes("origin", "feature/missing")
        assert output.startswith("exit code 1")

    def test_as_tools_exposes_expected_names(self, repo):
        """as_tools registers all seven git tools with stable names."""
        tool = GitExecutionTool(workdir=repo)
        assert {t.name for t in tool.as_tools()} == GIT_TOOL_NAMES

    def test_run_git_times_out(self, repo):
        """A slow git command returns a timeout error instead of raising."""
        tool = GitExecutionTool(workdir=repo, timeout_seconds=1)
        with patch(
            "backend.tools.git.git_commands_execution_tool.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["git"], 1),
        ):
            output = tool.view_git_status()
        assert output.startswith("Error:")
        assert "timed out" in output

    def test_run_git_reports_missing_binary(self, repo):
        """A missing git binary returns an error string instead of raising."""
        tool = GitExecutionTool(workdir=repo)
        with patch(
            "backend.tools.git.git_commands_execution_tool.subprocess.run",
            side_effect=FileNotFoundError("git"),
        ):
            output = tool.view_git_branch()
        assert output == "Error: git executable not found on PATH."


class TestAgentsGitIntegration:
    """Integration of GitExecutionTool and execute_git_commands into agents."""

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_agent_exposes_git_tools_in_initialized_repo(self, repo, module_name, class_name):
        """Agents register all git tools when the workspace is a git repository."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        assert agent.git_tool is not None
        assert GIT_TOOL_NAMES.issubset({t.name for t in agent.tools})

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_agent_runs_outside_generation_without_calling_llm(
        self, repo, module_name, class_name
    ):
        """execute_git_commands never invokes the LLM streaming loop."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        output = asyncio.run(
            agent.execute_git_commands(git_action="status")
        )
        assert output.startswith("exit code 0")
        agent.llm.client.bind_tools.return_value.astream.assert_not_called()

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_agent_handles_uninitialized_repository(
        self, plain_dir, module_name, class_name
    ):
        """Agents start without a repo, omit git tools, and report the error."""
        agent = _make_agent(module_name, class_name, workdir=plain_dir)
        assert agent.git_tool is None
        assert GIT_TOOL_NAMES.isdisjoint({t.name for t in agent.tools})

        output = asyncio.run(agent.execute_git_commands(git_action="status"))
        assert "is not an initialized git repository" in output
        assert "git init" in output

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_execute_git_commands_happy_paths(self, repo_with_remote, module_name, class_name):
        """status, branch, checkout, push, and delete work through the agent."""
        agent = _make_agent(module_name, class_name, workdir=repo_with_remote)

        status = asyncio.run(agent.execute_git_commands(git_action="status"))
        assert status.startswith("exit code 0")

        checkout = asyncio.run(
            agent.execute_git_commands(branch_name="new-feature", git_action="checkout")
        )
        assert checkout.startswith("exit code 0")

        branches = asyncio.run(agent.execute_git_commands(git_action="branch"))
        assert "feature/new-feature" in branches

        push = asyncio.run(
            agent.execute_git_commands(branch_name="main", git_action="push")
        )
        assert push.startswith("exit code 0")

        _git(repo_with_remote, "checkout", "-q", "main")
        deleted = asyncio.run(
            agent.execute_git_commands(branch_name="new-feature", git_action="delete")
        )
        assert deleted.startswith("exit code 0")
        assert "feature/new-feature" not in _branch_names(repo_with_remote)

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_execute_git_commands_accepts_method_name_aliases(
        self, repo, module_name, class_name
    ):
        """Underlying tool method names are accepted as action aliases."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        assert asyncio.run(
            agent.execute_git_commands(git_action="view_git_status")
        ).startswith("exit code 0")
        assert asyncio.run(
            agent.execute_git_commands(git_action="  branch  ")
        ).startswith("exit code 0")

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_execute_git_commands_uses_default_origin_remote(
        self, repo_with_remote, module_name, class_name
    ):
        """Omitting repository during push falls back to origin."""
        agent = _make_agent(module_name, class_name, workdir=repo_with_remote)
        output = asyncio.run(
            agent.execute_git_commands(branch_name="main", git_action="push")
        )
        assert output.startswith("exit code 0")

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    @pytest.mark.parametrize("action", ["checkout", "delete", "push"])
    def test_execute_git_commands_requires_branch_for_branch_actions(
        self, repo, module_name, class_name, action
    ):
        """checkout, delete, and push fail cleanly without a branch name."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        for missing in (None, "", "   "):
            output = asyncio.run(
                agent.execute_git_commands(branch_name=missing, git_action=action)
            )
            assert output == f"Error: branch_name is required for git_action '{action}'."

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    @pytest.mark.parametrize("action", ["unknown", "", None, 42, "merge"])
    def test_execute_git_commands_rejects_unsupported_actions(
        self, repo, module_name, class_name, action
    ):
        """Unsupported or missing git_action values return a clear error."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        output = asyncio.run(agent.execute_git_commands(git_action=action))
        assert "unsupported git_action" in output
        assert "Supported actions:" in output

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_execute_git_commands_commit_happy_path(self, repo, module_name, class_name):
        """commit and its execute_commit alias record the user's message."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        (repo / "app.py").write_text("print('v2')\n", encoding="utf-8")
        _git(repo, "add", "app.py")

        output = asyncio.run(
            agent.execute_git_commands(
                git_action="commit", commit_message="user provided message"
            )
        )
        assert output.startswith("exit code 0")
        assert _git(repo, "log", "-1", "--pretty=%s").stdout.strip() == "user provided message"

        (repo / "app.py").write_text("print('v3')\n", encoding="utf-8")
        _git(repo, "add", "app.py")
        alias_output = asyncio.run(
            agent.execute_git_commands(
                git_action="execute_commit", commit_message="alias message"
            )
        )
        assert alias_output.startswith("exit code 0")
        assert _git(repo, "log", "-1", "--pretty=%s").stdout.strip() == "alias message"

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    @pytest.mark.parametrize("missing_message", [None, "", "   ", 123])
    def test_execute_git_commands_requires_commit_message(
        self, repo, module_name, class_name, missing_message
    ):
        """Commit actions without a user-provided message fail validation."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        for action in ("commit", "execute_commit"):
            output = asyncio.run(
                agent.execute_git_commands(
                    git_action=action, commit_message=missing_message
                )
            )
            assert output == f"Error: commit_message is required for git_action '{action}'."

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_validate_git_command_parameters_direct(self, repo, module_name, class_name):
        """The validator accepts complete parameters and rejects missing ones."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        assert agent._validate_git_command_parameters("status", "view_git_status", None, None) is None
        assert agent._validate_git_command_parameters("checkout", "change_branch", "b", None) is None
        assert agent._validate_git_command_parameters("commit", "execute_commit", None, "msg") is None
        assert (
            agent._validate_git_command_parameters("push", "push_changes", None, None)
            == "Error: branch_name is required for git_action 'push'."
        )
        assert (
            agent._validate_git_command_parameters("commit", "execute_commit", "b", None)
            == "Error: commit_message is required for git_action 'commit'."
        )

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_execute_git_commands_rejects_push_to_unconfigured_remote(
        self, repo_with_remote, module_name, class_name
    ):
        """Pushing to a remote not set by the user is refused by the agent."""
        agent = _make_agent(module_name, class_name, workdir=repo_with_remote)
        output = asyncio.run(
            agent.execute_git_commands(
                branch_name="main", repository="upstream", git_action="push"
            )
        )
        assert "not a git remote configured by the user" in output

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_execute_git_commands_rejects_invalid_branch_name(
        self, repo, module_name, class_name
    ):
        """Invalid branch names propagate the tool validation error."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        output = asyncio.run(
            agent.execute_git_commands(branch_name="-x", git_action="checkout")
        )
        assert output.startswith("Error: invalid branch name")

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_execute_git_commands_workdir_override(
        self, repo, tmp_path, plain_dir, module_name, class_name
    ):
        """An explicit workdir targets another repository instead of the workspace."""
        other_repo = _init_repo(tmp_path / "other")
        _commit_file(other_repo)
        agent = _make_agent(module_name, class_name, workdir=repo)

        output = asyncio.run(
            agent.execute_git_commands(workdir=other_repo, git_action="checkout", branch_name="override")
        )
        assert output.startswith("exit code 0")
        assert "feature/override" in _branch_names(other_repo)
        assert "feature/override" not in _branch_names(repo)

        not_a_repo = asyncio.run(
            agent.execute_git_commands(workdir=plain_dir, git_action="status")
        )
        assert not_a_repo.startswith("Error:")
        assert "not an initialized git repository" in not_a_repo

        missing_dir = asyncio.run(
            agent.execute_git_commands(workdir=tmp_path / "missing", git_action="status")
        )
        assert missing_dir.startswith("Error:")
        assert "does not exist" in missing_dir

    @pytest.mark.parametrize("module_name,class_name", AGENTS)
    def test_execute_git_commands_returns_git_failure_output(
        self, repo, module_name, class_name
    ):
        """git command failures are returned to the caller instead of raised."""
        agent = _make_agent(module_name, class_name, workdir=repo)
        output = asyncio.run(
            agent.execute_git_commands(branch_name="ghost", git_action="delete")
        )
        assert output.startswith("exit code 1")
