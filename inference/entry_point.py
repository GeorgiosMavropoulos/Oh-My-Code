"""This is the main entry point of the CLI"""
import asyncio
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv, set_key

from inference.banner import print_banner
from workflow.workflow import Workflow
from backend.tools.checklist_tools import ChecklistTool
from backend.llm.llm_client import API_KEY_ENV, MODEL_ENV, get_api_key

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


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


def print_agent_menu() -> None:
    """Display the available agent options and setup option."""
    print("\nChoose an agent:")
    print("1. Code Generator - writes Python code for your task")
    print("2. Documentation Writer -explains the code")
    print("3. Test Writer - creates tests for the code")
    print("4. Full Pipeline - does all of the above")
    print("5. SETUP API KEYS AND MODEL\n")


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

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    is_first_turn = True
    while True:
        task = input(" Enter software task or press /bye to exit: ")
        if task.lower() == '/bye':
            break

        print_agent_menu()

        agent_choice = input("Select option (1-5): ").strip()
        while agent_choice not in {"1", "2", "3", "4", "5"}:
            agent_choice = input("Please choose between 1-5: ").strip()

        if agent_choice == "5":
            if prompt_setup():
                print(f"Active model: {os.getenv(MODEL_ENV)}\n")
            agent_choice = input("Select agent option (1-4): ").strip()
            while agent_choice not in {"1", "2", "3", "4"}:
                agent_choice = input("Please choose between 1-4: ").strip()

        state = {"task": task}
        if is_first_turn:
            state["code"] = ""
            state["docs"] = ""
            state["checklist"] = []
            is_first_turn = False

        graph = workflow.execute_workflow(agent_choice)
        out = {}
        async for update in graph.astream(state, config=config, stream_mode="values"):
            out = update

        if out.get("error"):
            print(f"\nError: {out['error']}")

        print("\nChecklist:")
        print(ChecklistTool.format_checklist(out.get("checklist", [])))


if __name__ == "__main__":
    asyncio.run(main())
