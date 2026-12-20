"""Replay buffer storing prev_action for smoothness-aware RL algorithms."""

from typing import Dict

import numpy as np


class ReplayBuffer:
    """Fixed-size ring buffer storing (s, a, a_prev, r, s', done) transitions."""

    def __init__(self, state_dim: int, action_dim: int, max_size: int = 200_000):
        self.max_size = int(max_size)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((self.max_size, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.max_size, self.action_dim), dtype=np.float32)
        self.prev_actions = np.zeros((self.max_size, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.max_size, 1), dtype=np.float32)
        self.next_states = np.zeros((self.max_size, self.state_dim), dtype=np.float32)
        self.dones = np.zeros((self.max_size, 1), dtype=np.float32)

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        prev_action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.prev_actions[self.ptr] = prev_action
        self.rewards[self.ptr] = float(reward)
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int, rng: np.random.Generator | None = None) -> Dict[str, np.ndarray]:
        if self.size == 0:
            raise ValueError('Cannot sample from an empty ReplayBuffer.')
        if rng is None:
            ind = np.random.randint(0, self.size, size=batch_size)
        else:
            ind = rng.integers(0, self.size, size=batch_size)

        return {
            'state': self.states[ind],
            'action': self.actions[ind],
            'prev_action': self.prev_actions[ind],
            'reward': self.rewards[ind],
            'next_state': self.next_states[ind],
            'done': self.dones[ind],
        }

    def __len__(self) -> int:
        return self.size
