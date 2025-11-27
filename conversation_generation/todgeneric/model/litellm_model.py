from dataclasses import asdict, dataclass
from typing import List, Optional, Union

from litellm import CustomStreamWrapper, Message, ModelResponse, completion

from .utils import LiteLLMConfig


class LiteLLMModel:
    def __init__(self, config: LiteLLMConfig):
        self.config = config
        
    def completion(self, messages: List[Union[dict, Message]], tools: Optional[list] = None, tool_choice: Optional[str] = None) -> Union[ModelResponse, CustomStreamWrapper]:
        return completion(messages=messages, tools=tools, tool_choice=tool_choice, **asdict(self.config))