"""Language-agnostic sandboxed code execution tool using Docker containers.

This module defines `CodeExecutionTool`, which detects the programming language
from a file's extension and executes it inside a hardened, isolated Docker
container with strict resource, network, and filesystem restrictions.

Classes:
    LanguageRuntime: Configuration pairing a Docker image with an execution
        command template.
    CodeExecutionTool: Validates workspace paths and runs multi-language code
        files inside ephemeral Docker sandboxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from langchain_core.tools import StructuredTool


@dataclass(frozen=True)
class LanguageRuntime:
    """Runtime configuration for executing a specific language in Docker.

    Attributes:
        image: Official or custom Docker image used to run the code.
        command: Command list passed after `timeout <seconds>`, where `{file}`
            is replaced with the container-relative file path.
        needs_writable_tmp: Whether compilers/runtimes (like Go, Rust, or Java)
            need cache/build directories redirected to `/tmp`.
    """

    image: str
    command: tuple[str, ...]
    needs_writable_tmp: bool = False


DEFAULT_RUNTIMES: dict[str, LanguageRuntime] = {
    ".py": LanguageRuntime(
        image="python:3.13-slim",
        command=("python", "{file}"),
    ),
    ".js": LanguageRuntime(
        image="node:22-slim",
        command=("node", "{file}"),
    ),
    ".ts": LanguageRuntime(
        image="node:22-slim",
        command=("node", "--experimental-strip-types", "{file}"),
    ),
    ".sh": LanguageRuntime(
        image="alpine:3.21",
        command=("sh", "{file}"),
    ),
    ".go": LanguageRuntime(
        image="golang:1.24-alpine",
        command=("go", "run", "{file}"),
        needs_writable_tmp=True,
    ),
    ".rs": LanguageRuntime(
        image="rust:1.85-slim",
        command=(
            "sh",
            "-c",
            'rustc "$1" -o /tmp/app && /tmp/app',
            "--",
            "{file}",
        ),
        needs_writable_tmp=True,
    ),
    ".java": LanguageRuntime(
        image="eclipse-temurin:21-jdk-alpine",
        command=("java", "{file}"),
        needs_writable_tmp=True,
    ),
}


class CodeExecutionTool:
    """Executes generated code files across multiple languages in Docker.

    Attributes:
        workdir: Resolved path to the directory containing generated code files.
        runtimes: Mapping of lowercase file extensions to `LanguageRuntime` configs.
        timeout_seconds: Maximum execution time allowed per run.
    """

    def __init__(
        self,
        workdir: str | Path | None = None,
        runtimes: dict[str, LanguageRuntime] | None = None,
        timeout_seconds: int = 30,
    ) -> None:
        """Initialize the language-agnostic code execution tool.

        Args:
            workdir: Directory path where generated code files are stored.
                Defaults to the current working directory (the folder the user
                started the agent in).
            runtimes: Optional custom extension-to-runtime mapping. Defaults to
                `DEFAULT_RUNTIMES`.
            timeout_seconds: Execution timeout in seconds before killing the
                process inside the container.
        """
        self.workdir = (
            Path(workdir).resolve() if workdir is not None else Path.cwd().resolve()
        )
        self.runtimes = runtimes or DEFAULT_RUNTIMES
        self.timeout_seconds = timeout_seconds

    def run_code(self, filename: str) -> str:
        """Run a generated code file in a language-appropriate Docker sandbox.

        Validates that `filename` resolves inside `self.workdir`, looks up the
        runtime configuration by file extension, and executes the file inside a
        locked-down, network-isolated container.

        Args:
            filename: Relative path of the code file inside the workspace
                (e.g., `"main.py"`, `"app.js"`, `"solver.go"`).

        Returns:
            A string containing the process exit code followed by the last
            4,000 characters of combined stdout and stderr, or an error message
            if the file is missing, outside the workspace, or unsupported.
        """
        path = (self.workdir / filename).resolve()
        if not path.is_relative_to(self.workdir) or not path.is_file():
            return f"Error: file not found: {filename}"

        ext = path.suffix.lower()
        runtime = self.runtimes.get(ext)
        if runtime is None:
            supported = ", ".join(sorted(self.runtimes.keys()))
            return f"Error: unsupported file type '{ext}'. Supported: {supported}"

        rel_file = path.relative_to(self.workdir).as_posix()
        resolved_cmd = [
            part.format(file=rel_file) for part in runtime.command
        ]

        cmd = [
            "docker", "run", "--rm", "--init",
            "--network", "none",
            "--memory", "512m", "--cpus", "1", "--pids-limit", "128",
            "--read-only",
            "--tmpfs", "/tmp:rw,exec,nosuid,size=128m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "-v", f"{self.workdir}:/app:ro", "-w", "/app",
        ]

        if runtime.needs_writable_tmp:
            cmd.extend(["-e", "HOME=/tmp", "-e", "GOCACHE=/tmp/go-cache"])

        cmd.extend([
            runtime.image,
            "timeout", str(self.timeout_seconds),
            *resolved_cmd,
        ])

        result = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace"
        )
        output = (result.stdout + result.stderr)[-4000:]
        return f"exit code {result.returncode}\n{output}"

    def as_tool(self) -> StructuredTool:
        """Expose `run_code` as a LangChain `StructuredTool` bound to this instance.

        Returns:
            A LangChain `StructuredTool` ready to be passed to `bind_tools`.
        """
        return StructuredTool.from_function(self.run_code)
