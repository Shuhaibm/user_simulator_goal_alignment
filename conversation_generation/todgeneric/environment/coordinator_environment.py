import json
from typing import Optional

from ..utils import AGENT, USER
from .base_environment import BaseEnvironment

DETECT_DESIGNATION_DESCRIPTION = {
    "type": "function",
    "function": {
        "name": "detect_designation",
        "description": "Detect whether there is a explicity speaker designation in the current dialogue.",
        "parameters": {
            "type": "object",
            "properties": {
                "next_speaker": {
                    "type": "string",
                    "description": f"The next speaker in the dialogue. It can be '{AGENT}', '{USER}', 'none'. If there is no explicit designation, it should be 'none'.",
                    "enum": [AGENT, USER, "none"]
                }
            },
            "additionalProperties": False,
            "required": ["next_speaker"]
        }
    }
}

class CoordinatorEnvironment(BaseEnvironment):
    DETECT_DESIGNATION = "detect_designation"

    def __init__(self, is_user: bool = False, agent_environment: Optional[BaseEnvironment] = None):
        super().__init__(is_user=is_user, agent_environment=agent_environment)
        self.dialogue_state_description = self.agent.dialogue_state_description
        self.register_tool(self.DETECT_DESIGNATION, DETECT_DESIGNATION_DESCRIPTION, self._detect_designation)

    def _detect_designation(self, next_speaker: str) -> str:
        """
        Detect whether there is a explicity speaker designation in the current dialogue.
        """
        if next_speaker == USER:
            return json.dumps({"next_speaker": USER})
        elif next_speaker == AGENT:
            return json.dumps({"next_speaker": AGENT})
        else:
            return json.dumps({"next_speaker": "none"})