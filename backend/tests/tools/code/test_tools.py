"""Unit tests for the Docker-based language-agnostic CodeExecutionTool."""

from unittest.mock import MagicMock, patch


from backend.tools.code.execute_code import CodeExecutionTool


def test_run_code_python_success(tmp_path):
    """Verify Python files invoke the python image with strict sandbox flags."""
    script = tmp_path / "main.py"
    script.write_text("print('ok')", encoding="utf-8")

    exec_tool = CodeExecutionTool(workdir=tmp_path)
    run_tool = exec_tool.as_tool()

    mock_proc = MagicMock(returncode=0, stdout="ok\n", stderr="")
    with patch("subprocess.run", return_value=mock_proc) as mock_run:
        output = run_tool.invoke({"filename": "main.py"})

    assert output == "exit code 0\nok\n"

    called_cmd = mock_run.call_args[0][0]
    assert called_cmd[:4] == ["docker", "run", "--rm", "--init"]
    assert "--network" in called_cmd and "none" in called_cmd
    assert "--read-only" in called_cmd
    assert "python:3.13-slim" in called_cmd
    assert called_cmd[-4:] == ["timeout", "30", "python", "main.py"]


def test_run_code_compiled_language_sets_writable_tmp_env(tmp_path):
    """Verify compiled languages (e.g., Go) receive HOME=/tmp and GOCACHE env vars."""
    go_file = tmp_path / "app.go"
    go_file.write_text("package main\nfunc main() {}", encoding="utf-8")

    exec_tool = CodeExecutionTool(workdir=tmp_path)
    mock_proc = MagicMock(returncode=0, stdout="done", stderr="")

    with patch("subprocess.run", return_value=mock_proc) as mock_run:
        output = exec_tool.run_code("app.go")

    assert output == "exit code 0\ndone"
    called_cmd = mock_run.call_args[0][0]
    assert "golang:1.24-alpine" in called_cmd
    assert "HOME=/tmp" in called_cmd
    assert "GOCACHE=/tmp/go-cache" in called_cmd
    assert called_cmd[-5:] == ["timeout", "30", "go", "run", "app.go"]


def test_run_code_missing_file(tmp_path):
    """Verify missing files return an error without calling Docker."""
    exec_tool = CodeExecutionTool(workdir=tmp_path)
    mock_proc = MagicMock(returncode=0, stdout="done", stderr="")
    with patch("subprocess.run", return_value=mock_proc) as mock_run:
        output = exec_tool.run_code("does_not_exist.py")

    assert output == "Error: file not found: does_not_exist.py"
    mock_run.assert_not_called()


def test_run_code_blocks_path_traversal(tmp_path):
    """Verify path-traversal attempts outside workdir are blocked."""
    outside_file = tmp_path.parent / "secret.py"
    outside_file.write_text("print('secret')", encoding="utf-8")

    exec_tool = CodeExecutionTool(workdir=tmp_path)
    mock_proc = MagicMock(returncode=0, stdout="done", stderr="")

    with patch("subprocess.run", return_value=mock_proc) as mock_run:
        output = exec_tool.run_code("../secret.py")

    assert "Error: file not found" in output
    mock_run.assert_not_called()


def test_run_code_unsupported_extension(tmp_path):
    """Verify unsupported file extensions return a descriptive error."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    mock_proc = MagicMock(returncode=0, stdout="done", stderr="")
    exec_tool = CodeExecutionTool(workdir=tmp_path)

    with patch("subprocess.run", return_value=mock_proc) as mock_run:
        output = exec_tool.run_code("notes.txt")

    assert "Error: unsupported file type '.txt'" in output
    mock_run.assert_not_called()


def test_run_code_truncates_long_output(tmp_path):
    """Verify combined stdout/stderr is truncated to the last 4000 characters."""
    script = tmp_path / "noisy.py"
    script.write_text("print('x' * 5000)", encoding="utf-8")

    exec_tool = CodeExecutionTool(workdir=tmp_path)
    mock_proc = MagicMock(returncode=1, stdout="A" * 3000, stderr="B" * 3000)

    with patch("subprocess.run", return_value=mock_proc) as mock_run:
        output = exec_tool.run_code("noisy.py")

    lines = output.split("\n", 1)
    assert lines[0] == "exit code 1"
    assert len(lines[1]) == 4000
    assert lines[1].endswith("B" * 3000)


def test_code_tool_defaults_to_current_working_directory(tmp_path, monkeypatch):
    """CodeTool writes inside the folder the agent was started in by default."""
    from backend.tools.code.create_code_file import CodeTool

    monkeypatch.chdir(tmp_path)
    tool = CodeTool()

    assert tool.workdir == tmp_path.resolve()
    result = tool.create_code_file("src/hello.py", "print('hi')")
    assert result.startswith("Success:")
    assert (tmp_path / "src" / "hello.py").read_text(encoding="utf-8") == "print('hi')"
    assert not (tmp_path / "generated").exists()


def test_code_tool_blocks_writes_outside_start_folder(tmp_path, monkeypatch):
    """Agents cannot create, read, or edit files outside the start folder."""
    from backend.tools.code.create_code_file import CodeTool

    start = tmp_path / "my-project"
    start.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("original", encoding="utf-8")
    monkeypatch.chdir(start)
    tool = CodeTool()

    assert "Invalid or unsafe filename" in tool.create_code_file("../outside.py", "hacked")
    assert outside.read_text(encoding="utf-8") == "original"
    assert "Invalid or unsafe filename" in tool.edit_file("../outside.py", "original", "x")
    assert "Invalid or unsafe filename" in tool.read_file(str(outside))
    assert "Directory not found or outside workspace" in tool.run_ls("..")


def test_execution_tool_defaults_to_current_working_directory(tmp_path, monkeypatch):
    """CodeExecutionTool resolves relative files against the start folder."""
    from backend.tools.code.execute_code import CodeExecutionTool

    monkeypatch.chdir(tmp_path)
    assert CodeExecutionTool().workdir == tmp_path.resolve()


def test_workflow_defaults_to_current_working_directory_without_cleanup(
    tmp_path, monkeypatch
):
    """Workflow uses cwd and never deletes existing user folders on startup."""
    import os
    import time

    from workflow.workflow import Workflow

    old_dir = tmp_path / "existing-project"
    old_dir.mkdir()
    stale = time.time() - 7200
    os.utime(old_dir, (stale, stale))
    monkeypatch.chdir(tmp_path)

    workflow = Workflow()

    assert workflow.workdir == str(tmp_path.resolve())
    assert old_dir.exists()


def test_call_agent_tools_delegate_and_expose_names():
    """Routing tools expose the expected names and forward the task."""
    import asyncio

    from backend.tools.agent.call_agent_tools import CallAgentTools

    calls = []

    async def coding_delegate(task):
        calls.append(("coding", task))
        return f"coding:{task}"

    async def testing_delegate(task):
        calls.append(("testing", task))
        return f"testing:{task}"

    tools = CallAgentTools(coding_delegate, testing_delegate).as_tools()
    by_name = {t.name: t for t in tools}

    assert set(by_name) == {"call_coding_agent", "call_testing_agent"}
    assert asyncio.run(by_name["call_coding_agent"].ainvoke({"task": "build"})) == "coding:build"
    assert asyncio.run(by_name["call_testing_agent"].ainvoke({"task": "test"})) == "testing:test"
    assert calls == [("coding", "build"), ("testing", "test")]


def test_call_agent_tools_optional_web_search_and_documentation_delegates():
    """Optional web search and documentation delegates are exposed and forwarded."""
    import asyncio

    from backend.tools.agent.call_agent_tools import CallAgentTools

    calls = []

    async def coding_delegate(task):
        return f"coding:{task}"

    async def testing_delegate(task):
        return f"testing:{task}"

    async def web_search_delegate(task):
        calls.append(("web_search", task))
        return f"web_search:{task}"

    async def documentation_delegate(task):
        calls.append(("documentation", task))
        return f"documentation:{task}"

    tools = CallAgentTools(
        coding_delegate,
        testing_delegate,
        web_search_delegate=web_search_delegate,
        documentation_delegate=documentation_delegate,
    ).as_tools()
    by_name = {t.name: t for t in tools}

    assert set(by_name) == {
        "call_coding_agent",
        "call_testing_agent",
        "call_web_search_agent",
        "call_documentation_agent",
    }
    assert (
        asyncio.run(by_name["call_web_search_agent"].ainvoke({"task": "python"}))
        == "web_search:python"
    )
    assert (
        asyncio.run(by_name["call_documentation_agent"].ainvoke({"task": "docs"}))
        == "documentation:docs"
    )
    assert calls == [("web_search", "python"), ("documentation", "docs")]
