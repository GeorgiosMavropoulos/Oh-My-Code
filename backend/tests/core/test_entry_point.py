"""Tests for the CLI menu and chat loop in inference/entry_point.py."""

import asyncio
from types import SimpleNamespace

import pytest

import inference.entry_point as entry_point
from backend.tools.agent.checklist_tools import ChecklistTool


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
        self.states = []
        self.configs = []
        FakeWorkflow.instances.append(self)

    def execute_workflow(self, agent_choice):
        self.calls.append(agent_choice)
        return FakeGraph(
            [{"checklist": [{"step": "write code", "done": True}]}]
        )


class RecordingWorkflow(FakeWorkflow):
    """Fake workflow that records the state and config passed to astream."""

    def __init__(self, updates):
        super().__init__()
        self.updates = updates

    def execute_workflow(self, agent_choice):
        self.calls.append(agent_choice)
        workflow = self

        class RecordingGraph(FakeGraph):
            async def astream(self, state, config=None, stream_mode=None):
                workflow.states.append(dict(state))
                workflow.configs.append(config)
                async for update in super().astream(
                    state, config=config, stream_mode=stream_mode
                ):
                    yield update

        return RecordingGraph(self.updates)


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


def set_configured(monkeypatch):
    monkeypatch.setenv("API_KEY", "key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")


# ---------------------------------------------------------------------------
# Menu display and config checks
# ---------------------------------------------------------------------------

def test_print_menu_lists_chat_setup_and_exit(monkeypatch, capsys):
    feed_inputs(monkeypatch, ["1"])
    assert entry_point.print_menu() == "1"
    out = capsys.readouterr().out
    for line in (
        "1. Chat with Oh My Code Agent",
        "2. Setup API keys and model",
        "3. Exit",
    ):
        assert line in out


def test_print_menu_reprompts_on_invalid_input(monkeypatch, capsys):
    feed_inputs(monkeypatch, ["abc", "9", "2"])
    assert entry_point.print_menu() == "2"
    out = capsys.readouterr().out
    assert "Please choose between 1-3" in out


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


def test_prompt_setup_strips_surrounding_whitespace(monkeypatch):
    feed_inputs(monkeypatch, ["  spaced-key  ", "  deepseek:deepseek-chat  "])

    assert entry_point.prompt_setup() is True
    assert entry_point.os.getenv("API_KEY") == "spaced-key"
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"


# ---------------------------------------------------------------------------
# Chat helpers
# ---------------------------------------------------------------------------

def test_prompt_request_returns_stripped_message(monkeypatch):
    feed_inputs(monkeypatch, ["  hello agent  "])
    assert entry_point._prompt_request() == "hello agent"


def test_prompt_request_reprompts_until_non_empty(monkeypatch, capsys):
    prompts = []
    values = iter(["", "   ", "hi"])

    def fake_input(prompt=""):
        prompts.append(prompt)
        return next(values)

    monkeypatch.setattr("builtins.input", fake_input)

    assert entry_point._prompt_request() == "hi"
    out = capsys.readouterr().out
    assert out.count("Request cannot be empty.") == 2
    assert len(prompts) == 3
    assert all("You (or type 'back' for menu):" in p for p in prompts)


def test_extract_text_returns_string_content():
    assert entry_point._extract_text("plain text") == "plain text"


def test_extract_text_joins_text_blocks():
    content = [
        {"type": "text", "text": "Hello "},
        {"type": "image_url", "image_url": "ignored"},
        {"type": "text", "text": "world"},
    ]
    assert entry_point._extract_text(content) == "Hello world"


def test_extract_text_ignores_non_dict_blocks():
    content = ["raw", {"type": "text", "text": "kept"}]
    assert entry_point._extract_text(content) == "kept"


# ---------------------------------------------------------------------------
# main() chat loop
# ---------------------------------------------------------------------------

def test_main_chat_runs_orchestrator_returns_to_menu_and_exits(
    monkeypatch, capsys
):
    set_configured(monkeypatch)
    feed_inputs(monkeypatch, ["1", "build a calculator", "back", "3"])

    asyncio.run(entry_point.main())

    workflow = FakeWorkflow.instances[0]
    assert workflow.calls == [entry_point.ORCHESTRATOR_AGENT]
    out = capsys.readouterr().out
    assert "Chat started. Type 'back' to return to the main menu." in out
    assert "Thanks for using Oh My Code" in out


def test_main_chat_stays_in_loop_for_multiple_messages(monkeypatch, capsys):
    set_configured(monkeypatch)
    feed_inputs(monkeypatch, ["1", "first request", "second request", "back", "3"])

    asyncio.run(entry_point.main())

    workflow = FakeWorkflow.instances[0]
    assert workflow.calls == [entry_point.ORCHESTRATOR_AGENT] * 2
    out = capsys.readouterr().out
    assert out.count("Chat started.") == 1


@pytest.mark.parametrize("command", ["back", "BACK", "exit", "quit", "/back"])
def test_main_chat_exit_commands_leave_chat_loop(monkeypatch, command):
    set_configured(monkeypatch)
    feed_inputs(monkeypatch, ["1", "task", command, "3"])

    asyncio.run(entry_point.main())

    # Only the single task ran; the exit command returned to the menu
    # where "3" exited the program.
    assert FakeWorkflow.instances[0].calls == [entry_point.ORCHESTRATOR_AGENT]


def test_main_chat_can_be_reentered_after_back(monkeypatch, capsys):
    set_configured(monkeypatch)
    feed_inputs(
        monkeypatch,
        ["1", "first", "back", "1", "second", "back", "3"],
    )

    asyncio.run(entry_point.main())

    assert len(FakeWorkflow.instances) == 1
    assert FakeWorkflow.instances[0].calls == [entry_point.ORCHESTRATOR_AGENT] * 2
    out = capsys.readouterr().out
    assert out.count("Chat started.") == 2


def test_main_reprompts_until_valid_menu_and_non_empty_message(monkeypatch):
    set_configured(monkeypatch)
    feed_inputs(
        monkeypatch,
        ["x", "9", "1", "", "   ", "write docs", "back", "3"],
    )

    asyncio.run(entry_point.main())

    assert FakeWorkflow.instances[0].calls == [entry_point.ORCHESTRATOR_AGENT]


def test_main_initializes_state_only_on_first_turn_and_reuses_thread(monkeypatch):
    set_configured(monkeypatch)
    monkeypatch.setattr(
        entry_point, "Workflow", lambda: RecordingWorkflow([{"checklist": []}])
    )
    feed_inputs(monkeypatch, ["1", "first", "second", "back", "3"])

    asyncio.run(entry_point.main())

    workflow = FakeWorkflow.instances[0]
    assert len(workflow.states) == 2

    first, second = workflow.states
    assert first["task"] == "first"
    assert first["code"] == ""
    assert first["docs"] == ""
    assert first["checklist"] == []
    assert first["test_checklist"] == []
    assert first["generated_files"] == []

    assert second == {"task": "second"}

    thread_ids = [
        config["configurable"]["thread_id"] for config in workflow.configs
    ]
    assert len(thread_ids) == 2
    assert thread_ids[0] == thread_ids[1]


def test_main_reentering_chat_starts_fresh_session(monkeypatch):
    set_configured(monkeypatch)
    monkeypatch.setattr(
        entry_point, "Workflow", lambda: RecordingWorkflow([{"checklist": []}])
    )
    feed_inputs(monkeypatch, ["1", "first", "back", "1", "second", "back", "3"])

    asyncio.run(entry_point.main())

    workflow = FakeWorkflow.instances[0]
    assert [state["task"] for state in workflow.states] == ["first", "second"]
    # Both entries initialize state from scratch
    for state in workflow.states:
        assert state["code"] == ""
        assert state["docs"] == ""
        assert state["checklist"] == []
        assert state["test_checklist"] == []
        assert state["generated_files"] == []

    thread_ids = [
        config["configurable"]["thread_id"] for config in workflow.configs
    ]
    assert len(thread_ids) == 2
    assert thread_ids[0] != thread_ids[1]


def test_main_displays_agent_text_response(monkeypatch, capsys):
    set_configured(monkeypatch)
    monkeypatch.setattr(
        entry_point,
        "Workflow",
        lambda: RecordingWorkflow(
            [{"messages": [SimpleNamespace(content="Hello! How can I help?")]}]
        ),
    )
    feed_inputs(monkeypatch, ["1", "hi", "back", "3"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Oh My Code:\nHello! How can I help?" in out


def test_main_displays_agent_response_with_block_content(monkeypatch, capsys):
    set_configured(monkeypatch)
    monkeypatch.setattr(
        entry_point,
        "Workflow",
        lambda: RecordingWorkflow(
            [
                {
                    "messages": [
                        SimpleNamespace(
                            content=[
                                {"type": "text", "text": "Part one. "},
                                {"type": "image_url", "image_url": "skip"},
                                {"type": "text", "text": "Part two."},
                            ]
                        )
                    ]
                }
            ]
        ),
    )
    feed_inputs(monkeypatch, ["1", "hi", "back", "3"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Oh My Code:\nPart one. Part two." in out


def test_main_uses_last_message_in_stream(monkeypatch, capsys):
    set_configured(monkeypatch)
    monkeypatch.setattr(
        entry_point,
        "Workflow",
        lambda: RecordingWorkflow(
            [
                {"messages": [SimpleNamespace(content="old")]},
                {"messages": [SimpleNamespace(content="final answer")]},
            ]
        ),
    )
    feed_inputs(monkeypatch, ["1", "hi", "back", "3"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Oh My Code:\nfinal answer" in out
    assert "old" not in out


def test_main_skips_response_output_when_no_messages(monkeypatch, capsys):
    set_configured(monkeypatch)
    feed_inputs(monkeypatch, ["1", "hi", "back", "3"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Oh My Code:" not in out


def test_main_prints_error_and_skips_empty_checklists(monkeypatch, capsys):
    set_configured(monkeypatch)

    class ErrorWorkflow(FakeWorkflow):
        def execute_workflow(self, agent_choice):
            self.calls.append(agent_choice)
            return FakeGraph([{"error": "boom", "checklist": []}])

    monkeypatch.setattr(entry_point, "Workflow", ErrorWorkflow)
    feed_inputs(monkeypatch, ["1", "task", "back", "3"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Error: boom" in out
    assert "Checklist (Coding agent):" not in out
    assert "Checklist (Testing agent):" not in out


def test_main_prints_coding_checklist_when_present(monkeypatch, capsys):
    set_configured(monkeypatch)
    feed_inputs(monkeypatch, ["1", "task", "back", "3"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Checklist (Coding agent):" in out
    assert "[x] write code" in out


def test_main_prints_test_checklist_when_present(monkeypatch, capsys):
    set_configured(monkeypatch)

    class TesterWorkflow(FakeWorkflow):
        def execute_workflow(self, agent_choice):
            self.calls.append(agent_choice)
            return FakeGraph(
                [
                    {
                        "checklist": [{"step": "write code", "done": True}],
                        "test_checklist": [{"step": "write tests", "done": True}],
                    }
                ]
            )

    monkeypatch.setattr(entry_point, "Workflow", TesterWorkflow)
    feed_inputs(monkeypatch, ["1", "test it", "back", "3"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Checklist (Coding agent):" in out
    assert "Checklist (Testing agent):" in out
    assert "[x] write code" in out
    assert "[x] write tests" in out
    assert ChecklistTool.format_checklist([{"step": "write code", "done": True}]) in out


def test_main_setup_option_switches_model_then_returns_to_menu(
    monkeypatch, capsys
):
    monkeypatch.setenv("API_KEY", "old-key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    feed_inputs(
        monkeypatch,
        [
            "2",
            "new-key",
            "google_genai:gemini-2.5-flash",
            "1",
            "build a tool",
            "back",
            "3",
        ],
    )

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Active model: google_genai:gemini-2.5-flash" in out
    assert entry_point.os.getenv("MODEL") == "google_genai:gemini-2.5-flash"
    assert entry_point.os.getenv("API_KEY") == "new-key"
    assert FakeWorkflow.instances[0].calls == [entry_point.ORCHESTRATOR_AGENT]


def test_main_setup_cancel_keeps_config_and_returns_to_menu(
    monkeypatch, isolated_env
):
    monkeypatch.setenv("API_KEY", "old-key")
    monkeypatch.setenv("MODEL", "deepseek:deepseek-chat")
    feed_inputs(monkeypatch, ["2", "back", "1", "build a tool", "back", "3"])

    asyncio.run(entry_point.main())

    assert not isolated_env.exists()
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"
    assert FakeWorkflow.instances[0].calls == [entry_point.ORCHESTRATOR_AGENT]


def test_main_forces_setup_when_config_missing(monkeypatch):
    feed_inputs(
        monkeypatch,
        ["fresh-key", "deepseek:deepseek-chat", "1", "task", "back", "3"],
    )

    asyncio.run(entry_point.main())

    assert entry_point.os.getenv("API_KEY") == "fresh-key"
    assert entry_point.os.getenv("MODEL") == "deepseek:deepseek-chat"
    assert FakeWorkflow.instances[0].calls == [entry_point.ORCHESTRATOR_AGENT]


def test_main_exits_when_forced_setup_is_cancelled(monkeypatch, capsys):
    feed_inputs(monkeypatch, ["back"])

    asyncio.run(entry_point.main())

    out = capsys.readouterr().out
    assert "Exiting." in out
    assert FakeWorkflow.instances == []


def test_main_saves_setup_and_updates_env_for_real_dotenv_files(
    monkeypatch, isolated_env
):
    """End-to-end: forced setup writes .env, main proceeds to workflow."""
    feed_inputs(
        monkeypatch,
        ["my-key", "google_genai:gemini-2.5-flash", "1", "do it", "back", "3"],
    )

    asyncio.run(entry_point.main())

    text = isolated_env.read_text()
    assert "my-key" in text
    assert "google_genai:gemini-2.5-flash" in text
    assert FakeWorkflow.instances[0].calls == [entry_point.ORCHESTRATOR_AGENT]
