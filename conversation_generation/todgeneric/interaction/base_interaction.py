from ..agent import BaseAgent
from ..utils import AGENT, TERMINATE_INDICATOR, USER, Logger
from copy import deepcopy


class BaseInteraction:
    def __init__(self, name: str, agent: BaseAgent, user: BaseAgent, log_name: str = "", maximum_turns: int = 20):
        self.agent = agent
        self.user = user
        self.logger = Logger(name, log_name)
        self.maximum_turns = maximum_turns
        self.interaction_history = list()
        self.user_goal_state_history = list()

    def coordinate(self) -> str:
        if self.interaction_history:
            last_interaction = self.interaction_history[-1]
            if last_interaction["role"] == AGENT:
                return USER
            else:
                return AGENT
        else:
            return USER
        
    def run(self):
        if self.user.is_ugst():
            for turn in range(self.maximum_turns):
                role = self.coordinate()
                if turn == 0:
                    if role == AGENT:
                        content = self.agent.act()
                        self.logger.info(f"Agent: {content}")
                        self.interaction_history.append({"role": AGENT, "state": self.agent.get_dialogue_state(), "content": content})
                    else:
                        response,user_goal_state,user_goal_state_score = self.user.act("Hi! How can I help you?")
                        self.user_goal_state_history.append(deepcopy(user_goal_state))
                        self.logger.info(f"User: {response}")
                        self.interaction_history.append({"role": USER, "state": self.user.get_dialogue_state(), "content": response})
                        if TERMINATE_INDICATOR in response:
                            break
                else:
                    if role == AGENT:
                        content = self.agent.act(self.interaction_history[-1]["content"])
                        self.logger.info(f"Agent: {content}")
                        self.interaction_history.append({"role": AGENT, "state": self.agent.get_dialogue_state(), "content": content})
                    else:
                        response,user_goal_state,user_goal_state_score = self.user.act(self.interaction_history[-1]["content"])
                        self.user_goal_state_history.append(deepcopy(user_goal_state))
                        self.logger.info(f"User: {response}")
                        self.interaction_history.append({"role": USER, "state": self.user.get_dialogue_state(), "content": response})
                        if TERMINATE_INDICATOR in response:
                            break
                print(f"Here is the interaction history for turn {turn}: {self.interaction_history}")

            return self.interaction_history,self.user_goal_state_history,user_goal_state_score
        else:
            for turn in range(self.maximum_turns):
                role = self.coordinate()
                if turn == 0:
                    if role == AGENT:
                        content = self.agent.act()
                        self.logger.info(f"Agent: {content}")
                        self.interaction_history.append({"role": AGENT, "state": self.agent.get_dialogue_state(), "content": content})
                    else:
                        content = self.user.act("Hi! How can I help you?")
                        self.logger.info(f"User: {content}")
                        self.interaction_history.append({"role": USER, "state": self.user.get_dialogue_state(), "content": content})
                        if TERMINATE_INDICATOR in content:
                            break
                else:
                    if role == AGENT:
                        content = self.agent.act(self.interaction_history[-1]["content"])
                        self.logger.info(f"Agent: {content}")
                        self.interaction_history.append({"role": AGENT, "state": self.agent.get_dialogue_state(), "content": content})
                    else:
                        content = self.user.act(self.interaction_history[-1]["content"])
                        self.logger.info(f"User: {content}")
                        self.interaction_history.append({"role": USER, "state": self.user.get_dialogue_state(), "content": content})
                        if TERMINATE_INDICATOR in content:
                            break
            return self.interaction_history