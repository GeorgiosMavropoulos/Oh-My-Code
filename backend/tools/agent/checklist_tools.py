"""
This module defines checklist's tools. These tools help the agents to display a checklist and mark completed tasks.
This also enables users to make sure the agent is following concrete steps to achieve its goal.
"""
from langchain_core.tools import tool


class ChecklistTool:
    @staticmethod
    @tool
    def add_step(step: str) -> str:
        """Add a new pending step to the task checklist."""
        if not isinstance(step, str):
            raise ValueError("step must be a string.")
        cleaned = step.strip()
        if not cleaned:
            raise ValueError("step cannot be empty.")
        return cleaned

    @staticmethod
    @tool
    def complete_step(index: int) -> str:
        """Mark a checklist step as done using its 1-based index."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("index must be an integer.")
        if index < 1:
            raise ValueError("index must be >= 1.")
        return f"Completed step {index}"

    @staticmethod
    def format_checklist(checklist: list[dict]) -> str:
        """Format the checklist into readable lines showing done/pending items."""
        if not isinstance(checklist, list):
            raise ValueError("checklist must be a list of dicts.")
        if not checklist:
            return "No steps yet."

        lines = []
        for i, item in enumerate(checklist, start=1):
            #validate against falsed inputs
            if not isinstance(item, dict):
                raise ValueError(f"Item at position {i} must be a dict.")
            if "step" not in item or not isinstance(item["step"], str) or not item["step"].strip():
                raise ValueError(f"Item at position {i} must have a non-empty string 'step'.")
            if "done" not in item or not isinstance(item["done"], bool):
                raise ValueError(f"Item at position {i} must have a boolean 'done'.")
            mark = "x" if item["done"] else " "

            #append items to the list
            lines.append(f"{i}. [{mark}] {item['step'].strip()}")
        return "\n".join(lines)

"""
This module defines checklist's tools. These tools help the agents to display a checklist and mark completed tasks.
This also enables users to make sure the agent is following concrete steps to achieve its goal.
"""
from langchain_core.tools import tool


class ChecklistTool:
    @staticmethod
    @tool
    def add_step(step: str) -> str:
        """Add a new pending step to the task checklist."""
        if not isinstance(step, str):
            raise ValueError("step must be a string.")
        cleaned = step.strip()
        if not cleaned:
            raise ValueError("step cannot be empty.")
        return cleaned

    @staticmethod
    @tool
    def complete_step(index: int) -> str:
        """Mark a checklist step as done using its 1-based index."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("index must be an integer.")
        if index < 1:
            raise ValueError("index must be >= 1.")
        return f"Completed step {index}"

    @staticmethod
    def format_checklist(checklist: list[dict]) -> str:
        """Format the checklist into readable lines showing done/pending items."""
        if not isinstance(checklist, list):
            raise ValueError("checklist must be a list of dicts.")
        if not checklist:
            return "No steps yet."

        lines = []
        for i, item in enumerate(checklist, start=1):
            #validate against falsed inputs
            if not isinstance(item, dict):
                raise ValueError(f"Item at position {i} must be a dict.")
            if "step" not in item or not isinstance(item["step"], str) or not item["step"].strip():
                raise ValueError(f"Item at position {i} must have a non-empty string 'step'.")
            if "done" not in item or not isinstance(item["done"], bool):
                raise ValueError(f"Item at position {i} must have a boolean 'done'.")
            mark = "x" if item["done"] else " "

            #append items to the list
            lines.append(f"{i}. [{mark}] {item['step'].strip()}")
        return "\n".join(lines)
