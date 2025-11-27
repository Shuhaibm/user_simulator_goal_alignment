from .litellm_model import LiteLLMModel
from .utils import LiteLLMConfig


class ModelFactory:
    """
    Factory class for creating model instances.
    """

    def __init__(self, model_type: str):
        self.model_type = model_type

    def create_model(self, config: LiteLLMConfig) -> LiteLLMModel:
        """
        Create a model instance based on the model name.
        """
        if self.model_type == "LiteLLMModel":
            from .litellm_model import LiteLLMModel
            return LiteLLMModel(config)
        elif self.model_type == "LiteLLMReActModel":
            from .litellm_react_model import LiteLLMReActModel
            return LiteLLMReActModel(config)
        else:
            raise ValueError(f"Model '{self.model_type}' is not supported.")