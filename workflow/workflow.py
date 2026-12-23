"""Workflow orchestration module for code, documentation, and test generation.

This module defines `Workflow`, which builds and compiles LangGraph execution
graphs for running individual agents or the full end-to-end pipeline with
in-memory state checkpointing.
"""

from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph

from backend.agents.coding_agent import CodingAgent
from backend.agents.documentation_write import DocumentationWriter
from backend.agents.orchestrator_agent import OrchestratorAgent
from backend.agents.search_agent import SearchAgent
from backend.agents.test_writer import TestWriter
from backend.state.state import State


class Workflow:
    """Builds and compiles LangGraph workflows for single or chained agents."""

    def __init__(self, workdir: str | Path | None = None) -> None:
        """Initialize the workflow manager with an in-memory checkpointer.

        Args:
            workdir: Shared workspace directory passed to the agents. Defaults
                to the current working directory (the folder the user started
                the agent in). The agents never write outside this folder.
        """
        self.checkpoint = InMemorySaver()
        self.workdir = (
            str(Path(workdir).resolve()) if workdir is not None else str(Path.cwd().resolve())
        )

    def execute_workflow(self, agent_name: str):
        """Build and compile the StateGraph for the selected workflow option.

        Args:
            agent_name: Menu selection (`"1"` for the coding agent, `"2"` for
                the tester, `"3"` for the web search agent, `"4"` for the
                documentation writer, `"5"` for the orchestrator that routes
                to the specialist agents).

        Returns:
            A compiled LangGraph runnable configured with `self.checkpoint`
            and usable with asynchronous streaming APIs such as `astream`.

        Raises:
            ValueError: If `agent_name` is not one of `"1"`, `"2"`, `"3"`, `"4"` or `"5"`.
        """
        g = StateGraph(State)

        if agent_name == "1":
            code_agent = CodingAgent(workdir=self.workdir)
            g.add_node("generate_code", code_agent.generate_code)
            g.set_entry_point("generate_code")

        elif agent_name == "2":
            test_agent = TestWriter(workdir=self.workdir)
            g.add_node("write_tests", test_agent.write_tests)
            g.set_entry_point("write_tests")

        elif agent_name == "3":
            search_agent = SearchAgent()
            g.add_node("search_web", search_agent.search_web)
            g.set_entry_point("search_web")

        elif agent_name == "4":
            doc_agent = DocumentationWriter()
            g.add_node("write_documentation", doc_agent.write_documentation)
            g.set_entry_point("write_documentation")

        elif agent_name == "5":
            orchestrator = OrchestratorAgent(workdir=self.workdir)
            g.add_node("orchestrate", orchestrator.orchestrate)
            g.set_entry_point("orchestrate")

        else:
            raise ValueError(
                f"Invalid agent_name '{agent_name}'. Expected '1', '2', '3', '4' or '5'."
            )

        return g.compile(checkpointer=self.checkpoint)
