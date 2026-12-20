"""Algorithm registry for Onyx RL.

Each teammate adds their own subpackage under `rl/algorithms/<algo_name>/`
and registers it here so train.py and eval_node.py stay shared and clean.
"""

from rl.common.base_agent import BaseAgent


def create_agent(algo_name: str, state_dim: int, action_dim: int, config: dict) -> BaseAgent:
    """Instantiate an RL agent by name."""
    name = algo_name.lower().strip()
    if name == 'acr_td3':
        from .acr_td3 import ACRTD3Agent

        return ACRTD3Agent(state_dim=state_dim, action_dim=action_dim, config=config)

    raise ValueError(
        f"Unknown algorithm '{algo_name}'. Registered algorithms: ['acr_td3']."
    )
