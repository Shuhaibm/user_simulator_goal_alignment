import yaml

from ..agent import AgentFactory, BaseAgent
from ..environment import BaseEnvironment, EnvironmentFactory
from .base_interaction import BaseInteraction


class InteractionFactory:
    """
    Factory class to create interaction objects.
    """

    def __init__(self, config_path=None, config_obj=None):
        """
        Initialize the factory with either a config path or a config object.
        
        Args:
            config_path (str, optional): Path to the configuration file.
            config_obj (dict, optional): Configuration dictionary object.
        """
        if config_path is None and config_obj is None:
            raise ValueError("Either config_path or config_obj must be provided")
        
        self.config_path = config_path
        self.config_obj = config_obj

    def create_interaction(self) -> BaseInteraction:
        if self.config_path is not None:
            with open(self.config_path, "r") as file:
                data = yaml.safe_load(file)
        else:
            data = self.config_obj
        
        environment_config = data.get("environment", dict())
        agent_config = data.get("agent", dict())
        user_congfig = data.get("user", dict())
        interaction_config = data.get("interaction", dict())

        environment = self.create_environment(environment_config)
        agent = self.create_agent(agent_config, environment)
        user_environment = environment.get_user_environment()
        user = self.create_agent(user_congfig, user_environment, is_user=True)

        interaction_type = interaction_config.get("type", "BaseInteraction")
        interaction_kwargs = interaction_config.get("kwargs", dict())
        if interaction_type == "BaseInteraction":
            interaction_kwargs["agent"] = agent
            interaction_kwargs["user"] = user
            interaction = BaseInteraction(**interaction_kwargs)
        else:
            raise ValueError(f"Unknown interaction type: {interaction_type}")
        return interaction

    def create_environment(self, environment_config: dict, is_user: bool = False) -> BaseEnvironment:
        environment_type = environment_config.get("type", "BaseEnvironment")
        environment_kwargs = environment_config.get("kwargs", dict())
        if is_user:
            environment_kwargs["is_user"] = True
        environment_factory = EnvironmentFactory(environment_type)
        environment = environment_factory.create_environment(**environment_kwargs)
        return environment
    
    def create_agent(self, agent_config: dict, environment: BaseEnvironment, is_user: bool = False) -> BaseAgent:
        agent_type = agent_config.get("type", "BaseAgent")
        agent_kwargs = agent_config.get("kwargs", dict())
        if "liteLLM_config" in agent_config:
            from ..agent.litellm_agent import LiteLLMConfig
            agent_kwargs["config"] = LiteLLMConfig(**agent_config["liteLLM_config"])
        agent_kwargs["environment"] = environment
        if is_user:
            agent_kwargs["is_user"] = True
        agent_factory = AgentFactory(agent_type)
        agent = agent_factory.create_agent(**agent_kwargs)
        return agent