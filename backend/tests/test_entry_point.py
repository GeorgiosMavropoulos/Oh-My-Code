"""Tests for the CLI menu in inference/entry_point.py."""

import asyncio

import pytest

import inference.entry_point as entry_point
from backend.tools.checklist_tools import ChecklistTool


class FakeGraph:
    def __init__(self, updates):
        self.updates = updates

    async def astream(self, state, config=None, stream_mode=None):
        for update in self.updates:
            yield update


class FakeWorkflow:
    """Records executed menu choices and returns a canned stream."""

    instances = []

    def __init__(self):
        self.calls = []
        FakeWorkflow.instances.append(self)

    def execute_workflow(self, agent_choice):
        self.calls.append(agent_choice)
        return FakeGraph(
            [{"checklist": [{"step": "write code", "done": True}]}]
        )


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Point ENV_PATH at a temp file and clear LLM env vars per test."""
    env_file = tmp_path / ".env"
    monkeypatch.setattr(entry_point, "ENV_PATH", env_file)
    for var in ("API_KEY", "GEMINI_API_KEY", "MODEL"):
        monkeypatch.delenv(var, raising=False)
    FakeWorkflow.instances = []
    monkeypatch.setattr(entry_point, "Workflow", FakeWorkflow)
    monkeypatch.setattr(entry_point, "print_banner", lambda: None)
    return env_file


def feed_inputs(monkeypatch, values):
    """Patch builtins.input to return supplied values in order."""
    iterator = iter(values)

    def fake_input(_prompt=""):
        try:
            return next(iterator)
        except StopIteration:
            raise AssertionError("Program asked for more input than expected")

    monkeypatch.setattr("builtins.input", fake_input)


# ---------------------------------------------------------------------------
# Menu display and config checks
# ---------------------------------------------------------------------------

def test_print_agent_menu_lists_all_five_options(capsys):
    entry_point.print_agent_menu()
    out = capsys.readouterr().out
    for line in (
        "1. Code Generator",
        "2. Documentation Writer",
        "3. Test Writer",
        "4. Full Pipeline",
        "5. SETUP API KEYS AND MODEL",
    ):
        assert line in out


def test_is_config_complete_requires_key_and_model(monkeypatch):
    assert entry_point.is_config_complete() is False

    monkeypatch.setenv("API_KEY", "key")
    assert entry_point.is_config_complete() is False

    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    assert entry_point.is_config_complete() is True


def test_is_config_complete_accepts_legacy_gemini_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "legacy-key")
    monkeypatch.setenv("MODEL", "gemini-2.5-flash")
    assert entry_point.is_config_complete() is True


def test_is_config_complete_rejects_whitespace_only_values(monkeypatch):
    monkeypatch.setenv("API_KEY", "   ")
    monkeypatch.setenv("MODEL", "   ")
    assert entry_point.is_config_complete() is False


# ---------------------------------------------------------------------------
# prompt_setup
# ---------------------------------------------------------------------------

def test_prompt_setup_saves_key_and_model(isolated_env, monkeypatch):
    feed_inputs(monkeypatch, ["deepseek-key", "deepseek:deepseek-chat"])

    assert entry_point.prompt_setup() is True
    assert entry_point.os.getenv("API_KEY") == "deepseek-key"
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"

    content = isolated_env.read_text()
    assert "deepseek-key" in content
    assert "deepseek:deepseek-chat" in content


def test_prompt_setup_can_switch_provider_in_same_env(isolated_env, monkeypatch):
    feed_inputs(monkeypatch, ["gemini-key", "google_genai:gemini-2.5-flash"])
    assert entry_point.prompt_setup() is True
    assert entry_point.os.getenv("MODEL") == "google_genai:gemini-2.5-flash"
    assert entry_point.os.getenv("API_KEY") == "gemini-key"

    feed_inputs(monkeypatch, ["deepseek-key", "deepseek:deepseek-chat"])
    assert entry_point.prompt_setup() is True
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"
    assert entry_point.os.getenv("API_KEY") == "deepseek-key"

    content = isolated_env.read_text()
    assert "API_KEY='deepseek-key'" in content
    assert "MODEL='deepseek:deepseek-chat'" in content


@pytest.mark.parametrize("command", ["back", "b", "BACK"])
def test_prompt_setup_cancels_at_api_key_without_writing(
    isolated_env, monkeypatch, command
):
    monkeypatch.setenv("API_KEY", "existing-key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    feed_inputs(monkeypatch, [command])

    assert entry_point.prompt_setup() is False
    assert not isolated_env.exists()
    assert entry_point.os.getenv("API_KEY") == "existing-key"


@pytest.mark.parametrize("command", ["back", "b"])
def test_prompt_setup_cancels_at_model_without_writing(
    isolated_env, monkeypatch, command
):
    monkeypatch.setenv("API_KEY", "existing-key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    feed_inputs(monkeypatch, ["new-key", command])

    assert entry_point.prompt_setup() is False
    assert not isolated_env.exists()
    assert entry_point.os.getenv("API_KEY") == "existing-key"
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"


def test_prompt_setup_reprompts_on_empty_inputs(isolated_env, monkeypatch):
    feed_inputs(
        monkeypatch,
        ["", "deepseek-key", "   ", "deepseek:deepseek-chat"],
    )

    assert entry_point.prompt_setup() is True
    assert entry_point.os.getenv("API_KEY") == "deepseek-key"
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"


# ---------------------------------------------------------------------------
# main() menu loop
# ---------------------------------------------------------------------------

def test_main_runs_selected_agent_and_exits_on_bye(monkeypatch):
    monkeypatch.setenv("API_KEY", "key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    feed_inputs(monkeypatch, ["build a calculator", "1", "/bye"])

    asyncio.run(entry_point.main())

    workflow = FakeWorkflow.instances[0]
    assert workflow.calls == ["1"]


def test_main_reprompts_until_valid_menu_option(monkeypatch):
    monkeypatch.setenv("API_KEY", "key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    feed_inputs(monkeypatch, ["write docs", "9", "abc", "2", "/bye"])

    asyncio.run(entry_point.main())

    assert FakeWorkflow.instances[0].calls == ["2"]


def test_main_setup_option_switches_model_then_runs_agent(monkeypatch, capsys):
    monkeypatch.setenv("API_KEY", "old-key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    feed_inputs(
        monkeypatch,
        [
            "build a tool",
            "5",
            "new-key",
            "google_genai:gemini-2.5-flash",
            "1",
            "/bye",
        ],
    )

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Active model: google_genai:gemini-2.5-flash" in out
    assert entry_point.os.getenv("MODEL") == "google_genai:gemini-2.5-flash"
    assert entry_point.os.getenv("API_KEY") == "new-key"
    assert FakeWorkflow.instances[0].calls == ["1"]


def test_main_setup_cancel_keeps_config_and_returns_to_agent_choice(
    monkeypatch, isolated_env
):
    monkeypatch.setenv("API_KEY", "old-key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    feed_inputs(monkeypatch, ["build a tool", "5", "back", "3", "/bye"])

    asyncio.run(entry_point.main())

    assert not isolated_env.exists()
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"
    assert FakeWorkflow.instances[0].calls == ["3"]


def test_main_setup_choice_reprompts_invalid_agent_choice(monkeypatch):
    monkeypatch.setenv("API_KEY", "old-key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    feed_inputs(
        monkeypatch,
        ["task", "5", "new-key", "deepseek:deepseek-chat", "7", "4", "/bye"],
    )

    asyncio.run(entry_point.main())

    assert FakeWorkflow.instances[0].calls == ["4"]


def test_main_forces_setup_when_config_missing(monkeypatch):
    feed_inputs(
        monkeypatch,
        ["fresh-key", "deepseek:deepseek-chat", "task", "1", "/bye"],
    )

    asyncio.run(entry_point.main())

    assert entry_point.os.getenv("API_KEY") == "fresh-key"
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"
    assert FakeWorkflow.instances[0].calls == ["1"]


def test_main_exits_when_forced_setup_is_cancelled(monkeypatch, capsys):
    feed_inputs(monkeypatch, ["back"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Exiting." in out
    assert FakeWorkflow.instances == []


def test_main_prints_error_and_checklist(monkeypatch, capsys):
    monkeypatch.setenv("API_KEY", "key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")

    class ErrorWorkflow(FakeWorkflow):
        def execute_workflow(self, agent_choice):
            self.calls.append(agent_choice)
            return FakeGraph([{"error": "boom", "checklist": []}])

    monkeypatch.setattr(entry_point, "Workflow", ErrorWorkflow)
    feed_inputs(monkeypatch, ["task", "1", "/bye"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Error: boom" in out
    assert "Checklist:" in out
    assert ChecklistTool.format_checklist([]) in out


def test_main_saves_setup_and_updates_env_for_real_dotenv_files(
    monkeypatch, isolated_env
):
    """End-to-end: forced setup writes .env, main proceeds to workflow."""
    feed_inputs(
        monkeypatch,
        ["my-key", "google_genai:gemini-2.5-flash", "do it", "4", "/bye"],
    )

    asyncio.run(entry_point.main())

    # Env file is created and contains both values
    text = isolated_env.read_text()
    assert "my-key" in text
    assert "google_genai:gemini-2.5-flash" in text
    assert FakeWorkflow.instances[0].calls == ["4"]


def test_prompt_setup_strips_surrounding_whitespace(monkeypatch):
    feed_inputs(monkeypatch, ["  spaced-key  ", "  deepseek:deepseek-chat  "])

    assert entry_point.prompt_setup() is True
    assert entry_point.os.getenv("API_KEY") == "spaced-key"
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"
