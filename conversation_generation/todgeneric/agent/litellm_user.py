import json
from typing import Optional, Union
from json_repair import repair_json

from litellm import CustomStreamWrapper, ModelResponse

from ..environment import BaseEnvironment
from ..model import LiteLLMConfig, ModelFactory
from ..utils import (
    EMPTY_PLACEHOLDER,
    INPUT_NO_INPUT,
    INPUT_WITH_DIALOGUE_STATE,
    INPUT_WITHOUT_DIALOGUE_STATE,
    OUTPUT_NO_ACTION,
    PROMPT_WITH_POLICY,
    PROMPT_WITH_POLICY_AND_STATE,
    PROMPT_WITH_STATE,
    USER_PROMPT_WITH_POLICY,
    USER_PROMPT_WITH_POLICY_AND_STATE,
    USER_PROMPT_WITH_STATE,
)
from .base_agent import BaseAgent
from .user_goal_state_tracker import UserGoalStateTracker

class LiteLLMUser(BaseAgent):
    def __init__(
            self,
            name: str,
            config: LiteLLMConfig,
            prompt: str,
            environment: BaseEnvironment,
            inner_environment: BaseEnvironment = None,
            model_type: str = "LiteLLMModel",
            policy: str = "",
            maximum_loops: int = 10,
            log_name: str = "",
            is_user: bool = True,
            response_mode: bool = True,
            record_state: bool = False,
            accumulative_state: bool = False,
            user_goal_state_tracking: bool = False,
            user_goal = "",
            user_goal_state = None
        ):
        super().__init__(name, prompt, environment, inner_environment, policy, log_name, is_user, response_mode, record_state)
        self.model = ModelFactory(model_type=model_type).create_model(config)
        self.maximum_loops = maximum_loops
        self.user_goal_state_tracking = user_goal_state_tracking
        self.user_goal = user_goal

        if self.user_goal_state_tracking:
            self.user_goal_state = user_goal_state
            self.user_goal_state_tracker = UserGoalStateTracker(user_goal, user_goal_state, self.messages)

    def completion(self, messages: list) -> Union[ModelResponse, CustomStreamWrapper]:
        return self.model.completion(messages)

    def is_ugst(self):
        return self.user_goal_state_tracking
    
    def extract_reasoning_and_response_answer(self, text) -> str:
        reasoning = text.split("<reasoning>")[-1]
        reasoning = reasoning.split("</reasoning>")[0]
        answer = text.split("<response>")[-1]
        answer = answer.split("</response>")[0]
        
        return answer.strip(),reasoning.strip()

    def act(self, input) -> str:
        self.messages.append({"role": "user", "content": input})

        if not self.is_ugst():
            response = self.completion(self.messages).choices[0].message.content
            self.messages.append({"role": "assistant", "content": response})

            return response

    def init_message(self):
        self.messages = [{"role": "system", "content": self.prompt}]