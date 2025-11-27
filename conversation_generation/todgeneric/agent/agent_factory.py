from .base_agent import BaseAgent


class AgentFactory:
    """
    Factory class to create agents.
    """

    def __init__(self, agent_type: str):
        self.agent_type = agent_type

    def create_agent(self, **kwargs) -> BaseAgent:
        if self.agent_type == "LiteLLMAgent":
            from .litellm_agent import LiteLLMAgent
            return LiteLLMAgent(**kwargs)
        elif self.agent_type == "LiteLLMUser":
            from .litellm_user import LiteLLMUser
            return LiteLLMUser(**kwargs)
        else:
            raise ValueError(f"Unknown agent type: {self.agent_type}")