import json
from typing import Optional, Union

from litellm import CustomStreamWrapper, ModelResponse

from ..environment import BaseEnvironment
from ..model import LiteLLMConfig, ModelFactory
from ..utils import (
    EMPTY_PLACEHOLDER,
    INPUT_NO_INPUT,
    INPUT_WITH_DIALOGUE_STATE,
    INPUT_WITHOUT_DIALOGUE_STATE,
    OUTPUT_NO_ACTION,
    PROMPT,
    PROMPT_WITH_POLICY,
    PROMPT_WITH_POLICY_AND_STATE,
    PROMPT_WITH_STATE,
    USER_PROMPT,
    USER_PROMPT_WITH_POLICY,
    USER_PROMPT_WITH_POLICY_AND_STATE,
    USER_PROMPT_WITH_STATE,
)
from .base_agent import BaseAgent


class LiteLLMAgent(BaseAgent):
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
            is_user: bool = False,
            response_mode: bool = True,
            record_state: bool = False,
            accumulative_state: bool = False
        ):
        super().__init__(name, prompt, environment, inner_environment, policy, log_name, is_user, response_mode, record_state)
        self.model = ModelFactory(model_type=model_type).create_model(config)
        self.maximum_loops = maximum_loops
        self.record_state = record_state
        self.accumulative_state = accumulative_state
        self.logger.debug(f"Available tools: {self.tools}")

    def set_response_mode(self, response_mode: bool):
        self.response_mode = response_mode
        self.tools = list(self.environment.get_tool_descriptions().values())
        self.inner_environment = self.inner_environment.__class__(agent=self)
        self.concat_inner_tools()

    def set_dialogue_state(self, dialogue_state: dict):
        if self.accumulative_state:
            self.dialogue_state.update(dialogue_state)
        else:
            self.dialogue_state = dialogue_state

    def completion(self, messages: list, tools: Optional[list] = None, tool_choice: Optional[str] = None) -> Union[ModelResponse, CustomStreamWrapper]:
        return self.model.completion(messages, tools=tools, tool_choice=tool_choice)
    
    def append_memory(self, input: str):
        if self.record_state:
            input = INPUT_WITH_DIALOGUE_STATE.format(
                input = input or INPUT_NO_INPUT,
                dialogue_state = json.dumps(self.get_dialogue_state(), indent=4),
                dialogue_state_description = json.dumps(self.extract_dialogue_state_descriptions(self.dialogue_state_description, self.get_dialogue_state()))
            )

        self.messages.append({"role": "user", "content": input})

    def act(self, input: str = "", activate_response: bool = False) -> str:
        if self.response_mode:
            if self.record_state:
                input = INPUT_WITH_DIALOGUE_STATE.format(
                    input = input or INPUT_NO_INPUT,
                    dialogue_state = json.dumps(self.get_dialogue_state(), indent=4),
                    dialogue_state_description = json.dumps(self.extract_dialogue_state_descriptions(self.dialogue_state_description, self.get_dialogue_state()))
                )
            else:
                input = INPUT_WITHOUT_DIALOGUE_STATE.format(
                    input = input or INPUT_NO_INPUT
                )
            self.messages.append({"role": "user", "content": input})
            output = self._act_until_response()
        else:
            output = self._act_once(activate_response)
        return output

    def _act_until_response(self) -> str:
        output = ""
        response = False
        loop_count = 0
        while not response and loop_count < self.maximum_loops:
            self.logger.debug(f"Message history: {self.messages}")
            output_message = self.completion(self.messages, self.tools).choices[0].message
            self.logger.debug(f"New message: {output_message.json()}")
            self.messages.append(output_message.json())
            if output_message.tool_calls:
                for tool_call in output_message.tool_calls:
                    tool_call_id = tool_call.id
                    tool_name = tool_call.function.name
                    tool_arguments = json.loads(tool_call.function.arguments)
                    if tool_name == self.inner_environment.RESPONSE:
                        tool_result = self.inner_environment.apply_tool(tool_name, tool_arguments)
                        output = json.loads(tool_result)["output"]
                        response = True
                    elif tool_name == self.inner_environment.SET_DIALOGUE_STATE and self.record_state:
                        tool_result = self.inner_environment.apply_tool(tool_name, tool_arguments)
                    else:
                        tool_result = self.environment.apply_tool(tool_name, tool_arguments)
                    self.messages.append({
                        "role":"tool",
                        "tool_call_id":tool_call_id,
                        "name": tool_name,
                        "content":tool_result
                    })
                    self.actions.append({
                        "tool_name": tool_name,
                        "tool_arguments": tool_arguments,
                        "tool_result": tool_result
                    })
                    try:
                        if output_message.reasoning_content:
                            self.logger.debug(f"Reasoning: {output_message.reasoning_content}")
                    except AttributeError:
                        pass
                    self.logger.debug(f"Tool: {tool_name} {tool_arguments}")
                    self.logger.debug(f"Tool result: {tool_result}")
            else:
                output = OUTPUT_NO_ACTION.format(
                    output = output_message.content or EMPTY_PLACEHOLDER
                )
                response = True
            loop_count += 1
        self.logger.debug(f"Output: {output}")
        return output
    
    def _act_once(self, activate_response: bool) -> str:
        self.logger.debug(f"Message history: {self.messages}")
        if activate_response:
            output_message = self.completion(self.messages, self.tools, self.inner_environment.RESPONSE).choices[0].message
        else:
            tools_without_response = [tool for tool in self.tools if tool["function"]["name"] != self.inner_environment.RESPONSE and tool["function"]["name"] != self.inner_environment.IMPORTANCE]
            output_message = self.completion(self.messages, tools_without_response).choices[0].message
        self.logger.debug(f"New message: {output_message.json()}")
        self.messages.append(output_message.json())
        if output_message.tool_calls:
            for tool_call in output_message.tool_calls:
                tool_call_id = tool_call.id
                tool_name = tool_call.function.name
                tool_arguments = json.loads(tool_call.function.arguments)
                if tool_name == self.inner_environment.RESPONSE:
                    tool_result = self.inner_environment.apply_tool(tool_name, tool_arguments)
                    output = json.loads(tool_result)["output"]
                elif tool_name == self.inner_environment.SET_DIALOGUE_STATE and self.record_state:
                    tool_result = self.inner_environment.apply_tool(tool_name, tool_arguments)
                else:
                    tool_result = self.environment.apply_tool(tool_name, tool_arguments)
                self.messages.append({
                    "role":"tool",
                    "tool_call_id":tool_call_id,
                    "name": tool_name,
                    "content":tool_result
                })
                self.actions.append({
                    "tool_name": tool_name,
                    "tool_arguments": tool_arguments,
                    "tool_result": tool_result
                })
                self.logger.debug(f"Tool: {tool_name} {tool_arguments}")
                self.logger.debug(f"Tool result: {tool_result}")
            if not activate_response:
                importance_message = self.completion(self.messages, tools=self.tools, tool_choice=self.inner_environment.IMPORTANCE).choices[0].message
                self.logger.debug(f"New message: {importance_message.json()}")
                tool_call = output_message.tool_calls[0]
                assert tool_call.function.name == self.inner_environment.RESPONSE
                tool_name = tool_call.function.name
                tool_arguments = json.loads(tool_call.function.arguments)
                tool_result = self.inner_environment.apply_tool(tool_name, tool_arguments)
                output = json.loads(tool_result)["importance"]
        else:
            if activate_response:
                output = OUTPUT_NO_ACTION.format(
                    output = output_message.content or EMPTY_PLACEHOLDER
                )
            else:
                output = "0"
        return output
    
    def extract_dialogue_state_descriptions(self, dialogue_state_description: dict, dialogue_state: dict) -> dict:
        dialogue_state_parameters = dict()
        for parameter_name, parameter_description in dialogue_state_description["function"]["parameters"]["properties"].items():
            if parameter_name in dialogue_state:
                dialogue_state_parameters[parameter_name] = parameter_description["description"]
        return dialogue_state_parameters

    def init_message(self):
        if self.record_state:
            if self.policy:
                if self.is_user:
                    self.messages = [{"role": "system", "content": USER_PROMPT_WITH_POLICY_AND_STATE.format(prompt=self.prompt, policy=self.policy)}]
                else:   
                    self.messages = [{"role": "system", "content": PROMPT_WITH_POLICY_AND_STATE.format(prompt=self.prompt, policy=self.policy)}]
            else:
                if self.is_user:
                    self.messages = [{"role": "system", "content": USER_PROMPT_WITH_STATE.format(prompt=self.prompt)}]
                else:
                    self.messages = [{"role": "system", "content": PROMPT_WITH_STATE.format(prompt=self.prompt)}]
        else:
            if self.policy:
                if self.is_user:
                    self.messages = [{"role": "system", "content": USER_PROMPT_WITH_POLICY.format(prompt=self.prompt, policy=self.policy)}] 
                else:
                    self.messages = [{"role": "system", "content": PROMPT_WITH_POLICY.format(prompt=self.prompt, policy=self.policy)}]
            else:
                if self.is_user:
                    self.messages = [{"role": "system", "content": USER_PROMPT.format(prompt=self.prompt)}]
                else:
                    self.messages = [{"role": "system", "content": PROMPT.format(prompt=self.prompt)}]