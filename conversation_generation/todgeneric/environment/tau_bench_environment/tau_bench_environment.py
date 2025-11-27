import copy
from typing import Literal, Optional

from tau_bench.envs.airline.data import load_data as load_airline_data
from tau_bench.envs.airline.tools import ALL_TOOLS as AIRLINE_TOOLS
from tau_bench.envs.base import consistent_hash, to_hashable
from tau_bench.envs.retail.data import load_data as load_retail_data
from tau_bench.envs.retail.tools import ALL_TOOLS as RETAIL_TOOLS
from tau_bench.types import RewardActionInfo

from ..base_environment import BaseEnvironment
from .utils import RESPOND_ACTION_NAME, TERMINATE_ACTION_NAME

# Load the database
database = dict()
database["airline"] = load_airline_data()
database["retail"] = load_retail_data()


class TauBenchEnvironment(BaseEnvironment):
    def __init__(
            self,
            domain: Literal["airline", "retail"],
            is_user: bool = False,
            agent_environment: Optional[BaseEnvironment] = None
        ):
        super().__init__(is_user=is_user, agent_environment=agent_environment, domain=domain)
        self.domain = domain
        if self.domain == "airline":
            self.data = copy.deepcopy(database["airline"])
            # self.dialogue_state_description = DIALOGUE_STATE_DESCRIPTION
            if not self.is_user:
                for tool_idx, tool in enumerate(AIRLINE_TOOLS):
                    tool_description = tool.get_info()
                    function_name = tool_description["function"]["name"]
                    if function_name != "think":
                        self.register_tool(function_name, tool_description, lambda tool_idx=tool_idx, **kwargs: AIRLINE_TOOLS[tool_idx].invoke(self.data, **kwargs))
        if self.domain == "retail":
            self.data = copy.deepcopy(database["retail"])
            # self.dialogue_state_description = DIALOGUE_STATE_DESCRIPTION
            if not self.is_user:
                for tool_idx, tool in enumerate(RETAIL_TOOLS):
                    tool_description = tool.get_info()
                    function_name = tool_description["function"]["name"]
                    if function_name != "think":
                        self.register_tool(function_name, tool_description, lambda tool_idx=tool_idx, **kwargs: RETAIL_TOOLS[tool_idx].invoke(self.data, **kwargs))

    def get_database_state(self) -> dict:
        """
        Get the current state of the database.
        """
        return self.data

    @classmethod
    def evaluate(
            cls,
            database_state: dict,
            actions: list,
            domain: Literal["airline", "retail"],
            ground_truth_state: Optional[dict] = None,
            ground_truth_actions: Optional[list] = None,
            ground_truth_outputs: Optional[list] = None,
        ) -> float:
        """
        Evaluate the database state against the ground truth state.
        """
        reward = 1.0
        if ground_truth_state is None and ground_truth_actions is None:
            raise ValueError("Either ground_truth_state or ground_truth_actions must be provided.")
        if ground_truth_state is None and ground_truth_actions is not None:
            ground_truth_environment = cls(domain=domain)
            for action in ground_truth_actions:
                if action["tool_name"] != TERMINATE_ACTION_NAME:
                    ground_truth_environment.apply_tool(
                        tool_name=action["tool_name"],
                        tool_arguments=action["tool_arguments"],
                    )
            ground_truth_state = ground_truth_environment.get_database_state()
        data_hash = consistent_hash(to_hashable(database_state))
        ground_truth_hash = consistent_hash(to_hashable(ground_truth_state))
        info = RewardActionInfo(
            r_actions=data_hash == ground_truth_hash,
            gt_data_hash=ground_truth_hash,
        )
        if not info.r_actions:
            reward = 0.0
        if ground_truth_outputs is not None and len(ground_truth_outputs) > 0:
            # check outputs
            for output in ground_truth_outputs:
                found = False
                for action in actions:
                    if (
                        action["tool_name"] == RESPOND_ACTION_NAME
                        and output.lower() in action["tool_arguments"]["output"].lower().replace(",", "")
                    ):
                        found = True
                        break
                if not found:
                    reward = 0.0
        return reward