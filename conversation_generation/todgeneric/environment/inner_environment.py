import json
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..agent import BaseAgent

from ..utils import TERMINATE_INDICATOR
from .base_environment import BaseEnvironment

RESPONSE_DESCRIPTION = {
    "type": "function",
    "function": {
        "name": "response",
        "description": "Make response to the other side.",
        "parameters": {
            "type": "object",
            "properties": {
                "output": {
                    "type": "string",
                    "description": "The output of the current agent turn.",
                }
            },
            "additionalProperties": False,
            "required": ["output"]
        }
    }
}

USER_RESPONSE_DESCRIPTION = {
    "type": "function",
    "function": {
        "name": "response",
        "description": "Make response to the other side.",
        "parameters": {
            "type": "object",
            "properties": {
                "output": {
                    "type": "string",
                    "description": f"The output of the current agent turn. Say '{TERMINATE_INDICATOR}' if you want to terminate the whole dialogue.",
                }
            },
            "additionalProperties": False,
            "required": ["output"]
        }
    }
}

IMPORTANCE_DESCRIPTION = {
    "type": "function",
    "function": {
        "name": "importance",
        "description": "Set the importance of the current observation.",
        "parameters": {
            "type": "object",
            "properties": {
                "importance": {
                    "type": "string",
                    "description": "The importance of the current observation. Take an integer from 1 to 10."
                }
            },
            "additionalProperties": False,
            "required": ["importance"]
        }
    }
}

class InnerEnvironment(BaseEnvironment):
    SET_DIALOGUE_STATE = "set_dialogue_state"
    RESPONSE = "response"
    IMPORTANCE = "importance"

    def __init__(self, agent: "BaseAgent", is_user: bool = False, agent_environment: Optional[BaseEnvironment] = None):
        super().__init__(agent=agent, agent_environment=agent_environment, is_user=is_user)
        self.agent = agent
        self.dialogue_state_description = self.agent.dialogue_state_description
        if self.agent.is_user:
            self.register_tool(self.RESPONSE, USER_RESPONSE_DESCRIPTION, self._response)
        else:
            self.register_tool(self.RESPONSE, RESPONSE_DESCRIPTION, self._response)
        if self.agent.record_state and self.dialogue_state_description:
            self.register_tool(self.SET_DIALOGUE_STATE, self.dialogue_state_description, self._set_dialogue_state)
        if not self.agent.response_mode:
            self.register_tool(self.IMPORTANCE, IMPORTANCE_DESCRIPTION, self._importance)

    def _response(self, output: str, **kwargs) -> str:
        return json.dumps({"output": output})
    
    def _importance(self, importance: int, **kwargs) -> str:
        return json.dumps({"importance": importance})
    
    def _set_dialogue_state(self, **dialogue_state) -> str:
        self.agent.set_dialogue_state(dialogue_state)
        return json.dumps({"message": "Dialogue state is set."})