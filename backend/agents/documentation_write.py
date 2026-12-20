
import os
from backend.llm.llm_client import LLMClient, MODEL_ENV, get_api_key
from backend.state.state import State
from typing import Dict
class DocumentationWriter:
    def __init__(self):
      model = os.getenv(MODEL_ENV)
      api_key = get_api_key()
      temp = 0.5
      self.llm = LLMClient(model,temp,api_key)


    def write_documentation(self, state: State) -> Dict:
        response = self.llm.client.invoke(input=f"Write concise documentation for:\n{state['code']}")
        return {"docs": response.content}