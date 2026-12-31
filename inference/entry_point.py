from __future__ import annotations

"""This is the main entry point of the CLI."""



import asyncio
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv, set_key

from backend.llm.llm_client import API_KEY_ENV, MODEL_ENV, get_api_key
from backend.tools.agent.checklist_tools import ChecklistTool
from inference.banner import print_banner
from workflow.workflow import Workflow

import warnings

## SUPRESS WARNINGS
warnings.filterwarnings(
    "ignore",
    message=r".*uses fixed sampling defaults.*",
    category=UserWarning,
    module=r"langchain_google_genai\.chat_models",
)

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

# Workflow option that selects the orchestrator node. The orchestrator's LLM
# then chooses between its two specialist tools at runtime:
#   1 -> coding agent, 2 -> testing agent.
ORCHESTRATOR_AGENT = "5"


def is_config_complete() -> bool:
    """Return True when both the API key and the LLM model are configured."""
    model = (os.getenv(MODEL_ENV) or "").strip()
    return bool(get_api_key() and model)


def _save_env_value(key: str, value: str) -> None:
    """Persist a key/value pair to the dotenv file and the current process env."""
    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), key, value)
    os.environ[key] = value


BACK_COMMANDS = {"back", "b"}
EXIT_CHAT_COMMANDS = {"exit", "quit", "back", "/back"}

def prompt_setup() -> bool:
    """Ask the user for an API key and LLM model and save them to dotenv.

    Returns True when the credentials were saved, False when the user chose
    to go back without changing the current configuration.
    """
    print("\nSetup API key and model (type 'back' to cancel)")

    while True:
        api_key = input("Enter your API key (or 'back' to return): ").strip()
        if api_key.lower() in BACK_COMMANDS:
            print("Setup cancelled. Existing configuration kept.\n")
            return False
        if api_key:
            break
        print("API key cannot be empty.")

    while True:
        model = input(
            "Enter your LLM model as provider:model "
            "(e.g. google_genai:gemini-2.5-flash or deepseek:deepseek-chat) "
            "or 'back' to return: "
        ).strip()
        if model.lower() in BACK_COMMANDS:
            print("Setup cancelled. Existing configuration kept.\n")
            return False
        if model:
            break
        print("Model cannot be empty.")

    _save_env_value(API_KEY_ENV, api_key)
    _save_env_value(MODEL_ENV, model)
    print(f"\nAPI key and model ({model}) saved to .env\n")
    return True


def print_menu() -> str:
    """Display the main menu and return a validated option ('1', '2', or '3')."""
    print("\nChoose an option:")
    print("1. Chat with Oh My Code Agent")
    print("2. Setup API keys and model")
    print("3. Exit")

    while True:
        menu_option = input("Choose an option: ").strip()
        if menu_option in {"1", "2", "3"}:
            return menu_option
        print("Please choose between 1-3")


def _prompt_request() -> str:
    """Ask the user for a non-empty chat message."""
    while True:
        request = input("\nYou (or type 'back' for menu): ").strip()
        if request:
            return request
        print("Request cannot be empty.")

def _extract_text(content: str | list) -> str:
    """Extract plain text from a LangChain message content string or block list."""
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )

async def main() -> None:
    """Run the interactive CLI loop and stream async workflow results."""
    print_banner()
    load_dotenv(ENV_PATH)
    while not is_config_complete():
        print("No API key or LLM model found.")
        if not prompt_setup():
            print("An API key and model are required to use DevBuddy. Exiting.")
            return

    workflow = Workflow()

    while True:
        menu_option = print_menu()

        if menu_option == "1":
            print("\nChat started. Type 'back' to return to the main menu.")
            # Each chat session gets a fresh thread and initialized state.
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            is_first_turn = True
            while True:
                request = _prompt_request()
                if request.lower() in EXIT_CHAT_COMMANDS:
                    break

                state = {"task": request}
                if is_first_turn:
                    state["code"] = ""
                    state["docs"] = ""
                    state["checklist"] = []
                    state["test_checklist"] = []
                    state["generated_files"] = []
                    is_first_turn = False

                graph = workflow.execute_workflow(ORCHESTRATOR_AGENT)
                out = {}
                async for update in graph.astream(
                    state, config=config, stream_mode="values"
                ):
                    out = update

                if out.get("error"):
                    print(f"\nError: {out['error']}")

                #display orchestrator's final responser
                messages = out.get("messages", [])
                if messages:
                    text = _extract_text(messages[-1].content)
                    print(f"\nOh My Code:\n{text}")

                if out.get("checklist"):
                    print("\nChecklist (Coding agent):")
                    print(ChecklistTool.format_checklist(out["checklist"]))

                if out.get("test_checklist"):
                    print("\nChecklist (Testing agent):")
                    print(
                        ChecklistTool.format_checklist(out["test_checklist"]))

        elif menu_option == "2":
            if prompt_setup():
                print(f"Active model: {os.getenv(MODEL_ENV)}\n")
            continue

        elif menu_option == "3":
            print("Thanks for using Oh My Code")
            break



if __name__ == "__main__":
    asyncio.run(main())

"""This is the main entry point of the CLI."""

from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv, set_key

from backend.llm.llm_client import API_KEY_ENV, MODEL_ENV, get_api_key
from backend.tools.agent.checklist_tools import ChecklistTool
from inference.banner import print_banner
from workflow.workflow import Workflow

import warnings

## SUPRESS WARNINGS
warnings.filterwarnings(
    "ignore",
    message=r".*uses fixed sampling defaults.*",
    category=UserWarning,
    module=r"langchain_google_genai\.chat_models",
)

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

# Workflow option that selects the orchestrator node. The orchestrator's LLM
# then chooses between its two specialist tools at runtime:
#   1 -> coding agent, 2 -> testing agent.
ORCHESTRATOR_AGENT = "5"


def is_config_complete() -> bool:
    """Return True when both the API key and the LLM model are configured."""
    model = (os.getenv(MODEL_ENV) or "").strip()
    return bool(get_api_key() and model)


def _save_env_value(key: str, value: str) -> None:
    """Persist a key/value pair to the dotenv file and the current process env."""
    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), key, value)
    os.environ[key] = value


BACK_COMMANDS = {"back", "b"}
EXIT_CHAT_COMMANDS = {"exit", "quit", "back", "/back"}

def prompt_setup() -> bool:
    """Ask the user for an API key and LLM model and save them to dotenv.

    Returns True when the credentials were saved, False when the user chose
    to go back without changing the current configuration.
    """
    print("\nSetup API key and model (type 'back' to cancel)")

    while True:
        api_key = input("Enter your API key (or 'back' to return): ").strip()
        if api_key.lower() in BACK_COMMANDS:
            print("Setup cancelled. Existing configuration kept.\n")
            return False
        if api_key:
            break
        print("API key cannot be empty.")

    while True:
        model = input(
            "Enter your LLM model as provider:model "
            "(e.g. google_genai:gemini-2.5-flash or deepseek:deepseek-chat) "
            "or 'back' to return: "
        ).strip()
        if model.lower() in BACK_COMMANDS:
            print("Setup cancelled. Existing configuration kept.\n")
            return False
        if model:
            break
        print("Model cannot be empty.")

    _save_env_value(API_KEY_ENV, api_key)
    _save_env_value(MODEL_ENV, model)
    print(f"\nAPI key and model ({model}) saved to .env\n")
    return True


def print_menu() -> str:
    """Display the main menu and return a validated option ('1', '2', or '3')."""
    print("\nChoose an option:")
    print("1. Chat with Oh My Code Agent")
    print("2. Setup API keys and model")
    print("3. Exit")

    while True:
        menu_option = input("Choose an option: ").strip()
        if menu_option in {"1", "2", "3"}:
            return menu_option
        print("Please choose between 1-3")


def _prompt_request() -> str:
    """Ask the user for a non-empty chat message."""
    while True:
        request = input("\nYou (or type 'back' for menu): ").strip()
        if request:
            return request
        print("Request cannot be empty.")

def _extract_text(content: str | list) -> str:
    """Extract plain text from a LangChain message content string or block list."""
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )

async def main() -> None:
    """Run the interactive CLI loop and stream async workflow results."""
    print_banner()
    load_dotenv(ENV_PATH)
    while not is_config_complete():
        print("No API key or LLM model found.")
        if not prompt_setup():
            print("An API key and model are required to use DevBuddy. Exiting.")
            return

    workflow = Workflow()

    while True:
        menu_option = print_menu()

        if menu_option == "1":
            print("\nChat started. Type 'back' to return to the main menu.")
            # Each chat session gets a fresh thread and initialized state.
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            is_first_turn = True
            while True:
                request = _prompt_request()
                if request.lower() in EXIT_CHAT_COMMANDS:
                    break

                state = {"task": request}
                if is_first_turn:
                    state["code"] = ""
                    state["docs"] = ""
                    state["checklist"] = []
                    state["test_checklist"] = []
                    state["generated_files"] = []
                    is_first_turn = False

                graph = workflow.execute_workflow(ORCHESTRATOR_AGENT)
                out = {}
                async for update in graph.astream(
                    state, config=config, stream_mode="values"
                ):
                    out = update

                if out.get("error"):
                    print(f"\nError: {out['error']}")

                #display orchestrator's final responser
                messages = out.get("messages", [])
                if messages:
                    text = _extract_text(messages[-1].content)
                    print(f"\nOh My Code:\n{text}")

                if out.get("checklist"):
                    print("\nChecklist (Coding agent):")
                    print(ChecklistTool.format_checklist(out["checklist"]))

                if out.get("test_checklist"):
                    print("\nChecklist (Testing agent):")
                    print(
                        ChecklistTool.format_checklist(out["test_checklist"]))

        elif menu_option == "2":
            if prompt_setup():
                print(f"Active model: {os.getenv(MODEL_ENV)}\n")
            continue

        elif menu_option == "3":
            print("Thanks for using Oh My Code")
            break



if __name__ == "__main__":
    asyncio.run(main())
