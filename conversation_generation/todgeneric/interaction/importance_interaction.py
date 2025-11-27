import json

from ..agent import LiteLLMAgent, LiteLLMCoordinatorAgent
from ..utils import TERMINATE_INDICATOR
from .base_interaction import AGENT, USER, BaseInteraction


class ImportanceInteraction(BaseInteraction):
    def __init__(self, name: str, agent: LiteLLMAgent, user: LiteLLMAgent, coordinator: LiteLLMCoordinatorAgent, log_name: str = "", maximum_turns: int = 10):
        super().__init__(name, agent, user, log_name, maximum_turns)
        self.agent.set_response_mode(False)
        self.user.set_response_mode(False)
        self.coordinator = coordinator
        self.importance_record = {AGENT: 0, USER: 0}

    def coordinate(self) -> str:
        # Detect designation
        if self.interaction_history:
            next_speaker = self.coordinator.act(json.dumps(self.interaction_history))
        else:
            next_speaker = "none"
        # Think
        self.importance_record[AGENT] = int(self.agent.act())
        self.importance_record[USER] = int(self.user.act())
        # Select the most important one
        if next_speaker == "none":
            if self.importance_record[AGENT] > self.importance_record[USER]:
                return AGENT
            elif self.importance_record[AGENT] < self.importance_record[USER]:
                return USER
            else:
                return AGENT
        else:
            return next_speaker

    def run(self):
        for turn in range(self.maximum_turns):
            role = self.coordinate()
            if role == AGENT:
                content = self.agent.act(activate_response=True)
                self.logger.info(f"Agent: {content}")
                self.interaction_history.append({"role": AGENT, "content": content})
                self.user.append_memory(content)
            else:
                content = self.user.act(activate_response=True)
                self.logger.info(f"User: {content}")
                self.interaction_history.append({"role": USER, "content": content})
                self.agent.append_memory(content)
                if TERMINATE_INDICATOR in content:
                    break
        return self.interaction_history