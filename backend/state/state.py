from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict):
    task: str
    code: str
    docs: str
    checklist: list[dict]
    test_checklist: list[dict]
    generated_files: list[str]
    search_results: str
    messages: Annotated[list[AnyMessage], add_messages]
    error: str
