from .base_environment import BaseEnvironment


class EnvironmentFactory:
    """
    Factory class for creating environments.
    """

    def __init__(self, env_name: str):
        self.env_name = env_name

    def create_environment(self, **kwargs) -> BaseEnvironment:
        """
        Create an environment based on the environment name.
        """
        if self.env_name == "Multiwoz24Environment":
            from .multiwoz_24_environment import Multiwoz24Environment
            return Multiwoz24Environment(**kwargs)
        if self.env_name == "TauBenchEnvironment":
            from .tau_bench_environment import TauBenchEnvironment
            return TauBenchEnvironment(**kwargs)
        else:
            raise ValueError(f"Environment {self.env_name} not supported.")