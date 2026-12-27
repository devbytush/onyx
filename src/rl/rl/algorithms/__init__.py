"""Extensible algorithm registry for Onyx RL.

To introduce any new algorithm (e.g., SAC, TQC, PPO):
  1. Create `src/rl/rl/algorithms/<algo_name>/agent.py` subclassing `BaseAgent`.
  2. Add a loader entry to `_REGISTRY` below (or call `register_agent()`).
  3. Add `src/rl/configs/<algo_name>.yaml`.
No edits are needed to `train.py`, `eval_node.py`, or `web_viz.py`.
"""

from typing import Callable, Dict, Tuple, Type

from rl.common.base_agent import BaseAgent

_AgentLoader = Callable[[], Type[BaseAgent]]


def _load_acr_td3() -> Type[BaseAgent]:
    from .acr_td3 import ACRTD3Agent

    return ACRTD3Agent


_REGISTRY: Dict[str, _AgentLoader] = {
    'acr_td3': _load_acr_td3,
}


def register_agent(name: str, loader: _AgentLoader) -> None:
    """Register a new algorithm loader at runtime."""
    key = name.lower().strip()
    if not key:
        raise ValueError('Algorithm name cannot be empty.')
    _REGISTRY[key] = loader


def list_algorithms() -> Tuple[str, ...]:
    """Return all registered algorithm names."""
    return tuple(sorted(_REGISTRY.keys()))


def create_agent(algo_name: str, state_dim: int, action_dim: int, config: dict) -> BaseAgent:
    """Instantiate a registered RL agent by name."""
    key = algo_name.lower().strip()
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown algorithm '{algo_name}'. Registered algorithms: {list(list_algorithms())}."
        )
    agent_cls = _REGISTRY[key]()
    return agent_cls(state_dim=state_dim, action_dim=action_dim, config=config)
