from ..environment import BaseEnvironment, InnerEnvironment
from ..utils import Logger


class BaseAgent:
    def __init__(
            self,
            name: str,
            prompt: str,
            environment: BaseEnvironment,
            inner_environment: BaseEnvironment = None,
            policy: str = "",
            log_name: str = "",
            is_user: bool = False,
            response_mode: bool = True,
            record_state: bool = False
        ):
        self.is_user = is_user
        self.response_mode = response_mode
        self.record_state = record_state
        self.logger = Logger(name, log_name)
        self.prompt = prompt
        self.policy = policy
        self.environment = environment
        self.dialogue_state_description = self.environment.get_dialogue_state_description()
        self.tools = list(self.environment.get_tool_descriptions().values())
        self.inner_environment = InnerEnvironment(agent=self) if inner_environment is None else inner_environment
        self.messages = list()
        self.actions = list()
        self.dialogue_state = dict()
        self.concat_inner_tools()
        self.init_message()

    def set_debug_level(self, debug: bool):
        self.logger.set_debug_level(debug)

    def set_tools(self, tools: list):
        self.tools = tools
        self.concat_inner_tools()

    def concat_inner_tools(self):
        self.tools.extend(list(self.inner_environment.get_tool_descriptions().values()))

    def get_dialogue_state(self) -> dict:
        return self.dialogue_state
    
    def set_dialogue_state(self, dialogue_state: dict):
        self.dialogue_state = dialogue_state

    def init_message(self):
        self.messages = [{"role": "system", "content": self.prompt}]

    def append_memory(self, input: str):
        self.messages.append({"role": "user", "content": input})

    def act(self, input: str) -> str:
        pass

    def get_actions(self) -> list:
        return self.actions