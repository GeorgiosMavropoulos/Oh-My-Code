"""Workflow orchestration module for code, documentation, and test generation.

This module defines `Workflow`, which builds and compiles LangGraph execution
graphs for running individual agents or the full end-to-end pipeline with
in-memory state checkpointing.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph

from backend.agents.coding_agent import CodingAgent
from backend.agents.documentation_write import DocumentationWriter
from backend.agents.orchestrator_agent import OrchestratorAgent
from backend.agents.search_agent import SearchAgent
from backend.agents.test_writer import TestWriter
from backend.state.state import State

from backend.clean_old_files.clean_old_files_ttl import cleanup_old_workspaces
class Workflow:
    """Builds and compiles LangGraph workflows for single or chained agents."""

    def __init__(self, workdir: str = "generated") -> None:
        """Initialize the workflow manager with an in-memory checkpointer.

        Args:
            workdir: Shared workspace directory passed to the agents.
        """
        self.checkpoint = InMemorySaver()
        self.workdir = workdir
        #clean working dir
        cleanup_old_workspaces(self.workdir, max_age_seconds=3600)

    def execute_workflow(self, agent_name: str):
        """Build and compile the StateGraph for the selected workflow option.

        Args:
            agent_name: Menu selection (`"1"` for code, `"2"` for docs,
                `"3"` for tests, `"4"` for full pipeline, `"5"` for the
                orchestrator that routes to the specialist agents, `"6"` for
                the web search agent).

        Returns:
            A compiled LangGraph runnable configured with `self.checkpoint`
            and usable with asynchronous streaming APIs such as `astream`.

        Raises:
            ValueError: If `agent_name` is not one of `"1"`, `"2"`, `"3"`, `"4"`, `"5"` or `"6"`.
        """
        g = StateGraph(State)
        
        
        

        if agent_name == "1":
            code_agent = CodingAgent(workdir=self.workdir)
            g.add_node("generate_code", code_agent.generate_code)
            g.set_entry_point("generate_code")

        elif agent_name == "2":
            doc_agent = DocumentationWriter()  # still not in use
            g.add_node("write_documentation", doc_agent.write_documentation)
            g.set_entry_point("write_documentation")

        elif agent_name == "3":
            test_agent = TestWriter(workdir=self.workdir)
            g.add_node("write_tests", test_agent.write_tests)
            g.set_entry_point("write_tests")

            #full-pipeline ->code->test_documentation-writing
            """
            elif agent_name == "4":
            
                g.add_node("generate_code", code_agent.generate_code)
                g.add_node("write_documentation", doc_agent.write_documentation)
                g.add_node("write_tests", test_agent.write_tests)
                g.set_entry_point("generate_code")
                g.add_edge("generate_code", "write_documentation")
                g.add_edge("write_documentation", "write_tests")
            """
        elif agent_name == "5":
            orchestrator = OrchestratorAgent(workdir=self.workdir)
            g.add_node("orchestrate", orchestrator.orchestrate)
            g.set_entry_point("orchestrate")

        elif agent_name == "6":
            search_agent = SearchAgent()
            g.add_node("search_web", search_agent.search_web)
            g.set_entry_point("search_web")

        else:
            raise ValueError(
                f"Invalid agent_name '{agent_name}'. Expected '1', '2', '3','4', '5' or '6'."
            )

        return g.compile(checkpointer=self.checkpoint)
