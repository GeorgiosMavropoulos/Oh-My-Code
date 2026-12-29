from backend.state.state import State
from langchain_core.messages import HumanMessage

def test_state_structure():
    state: State = {
        "task": "Write hello world",
        "code": "print('hello')",
        "docs": "hello docs",
        "checklist": [{"step": "step 1", "done": False}],
        "test_checklist": [{"step": "test step 1", "done": True}],
        "messages": [HumanMessage(content="hi")],
        "error": ""
    }
    assert state["task"] == "Write hello world"
    assert state["code"] == "print('hello')"
    assert state["docs"] == "hello docs"
    assert len(state["checklist"]) == 1
    assert len(state["test_checklist"]) == 1
    assert len(state["messages"]) == 1
    assert state["error"] == ""
