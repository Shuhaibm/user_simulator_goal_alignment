import json

from ..environment import BaseEnvironment, CoordinatorEnvironment
from ..utils import COORDINATOR_HISTORY_PROMPT, COORDINATOR_SYSTEM_PROMPT
from .litellm_agent import LiteLLMAgent


class LiteLLMCoordinatorAgent(LiteLLMAgent):
    def __init__(self, name, config, prompt="", environment=None, inner_environment = None, model_type: str = "LiteLLMModel", policy = "", maximum_loops = 10, log_name = "", response_mode = True):
        prompt = COORDINATOR_SYSTEM_PROMPT if prompt == "" else prompt
        super().__init__(name, config, prompt, BaseEnvironment(), CoordinatorEnvironment(), model_type, policy, maximum_loops, log_name, response_mode)

    def act(self, input: str) -> str:
        self.init_message()
        input = COORDINATOR_HISTORY_PROMPT.format(
            message_history = input,
        )
        self.messages.append({"role": "user", "content": input})
        self.logger.debug(f"Message history: {self.messages}")
        output_message = self.completion(self.messages, self.tools).choices[0].message
        self.logger.debug(f"New message: {output_message.json()}")
        self.messages.append(output_message.json())
        if output_message.tool_calls:
            tool_call = output_message.tool_calls[0]
            tool_call_id = tool_call.id
            tool_name = tool_call.function.name
            tool_arguments = json.loads(tool_call.function.arguments)
            assert tool_name == self.inner_environment.DETECT_DESIGNATION
            tool_result = self.inner_environment.apply_tool(tool_name, tool_arguments)
            output = json.loads(tool_result)["next_speaker"]
            self.messages.append({
                "role":"tool",
                "tool_call_id":tool_call_id,
                "name": tool_name,
                "content":tool_result
            })
            self.logger.debug(f"Tool: {tool_name} {tool_arguments}")
            self.logger.debug(f"Tool result: {tool_result}")
        else:
            output = "none"
        self.logger.debug(f"Output: {output}")
        return output