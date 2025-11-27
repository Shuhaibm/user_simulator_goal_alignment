import json
from typing import Callable, Optional
from typing_extensions import Self


from .utils import RESULT_TOOL_ARGS_ERROR, RESULT_TOOL_NAME_ERROR


class BaseEnvironment:
    def __init__(self, is_user: bool = False, agent_environment: Optional[Self] = None, **kwargs):
        self.is_user = is_user
        self.tool_handlers = dict()
        self.tool_descriptions = dict()
        self.dialogue_state_description = dict()
        if not is_user:
            self.user_environment = self.__class__(is_user=True, agent_environment=self, **kwargs)
        else:
            self.agent_environment = agent_environment
    
    def get_tool_descriptions(self) -> dict:
        return self.tool_descriptions
    
    def get_dialogue_state_description(self) -> dict:
        return self.dialogue_state_description
    
    def register_tool(self, tool_name: str, tool_description: dict, tool_handler: Callable):
        if tool_name in self.tool_handlers or tool_name in self.tool_descriptions:
            raise Exception(f"Tool {tool_name} is already registered!")
        self.tool_handlers[tool_name] = tool_handler
        self.tool_descriptions[tool_name] = tool_description
    
    def apply_tool(self, tool_name: str, tool_arguments: dict) -> str:
        if tool_name not in self.tool_handlers:
            return json.dumps(RESULT_TOOL_NAME_ERROR)
        try:
            return self.tool_handlers[tool_name](**tool_arguments)
        except Exception as e:
            return json.dumps(RESULT_TOOL_ARGS_ERROR(e))
        
    def get_user_environment(self):
        return self.user_environment