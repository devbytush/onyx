"""Common agent interface so all team algorithms plug into train/eval."""

from abc import ABC, abstractmethod
from typing import Dict, Optional

import numpy as np


class BaseAgent(ABC):
    """Minimal contract shared across all RL algorithms in Onyx."""

    def __init__(self, state_dim: int, action_dim: int, config: Optional[dict] = None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or {}

    @abstractmethod
    def select_action(
        self,
        state: np.ndarray,
        prev_action: np.ndarray,
        explore: bool = False,
    ) -> np.ndarray:
        """Return a continuous action vector [v, w] in physical units."""

    @abstractmethod
    def update(self, replay_buffer) -> Optional[Dict[str, float]]:
        """Perform one gradient update step and return logging metrics."""

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist model weights and agent metadata to disk."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Restore model weights and agent metadata from disk."""

    def reset_episode(self) -> None:
        """Optional hook called at the start of each episode."""
