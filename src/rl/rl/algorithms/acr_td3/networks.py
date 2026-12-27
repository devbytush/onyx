"""Neural network architectures for ACR-TD3."""

import torch
import torch.nn as nn


def _init_weights(layer: nn.Module, gain: float = 1.0) -> None:
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class Actor(nn.Module):
    """Deterministic policy network outputting normalized actions in [-1, 1]."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )
        for m in self.net[:-2]:
            _init_weights(m, gain=nn.init.calculate_gain('relu'))
        # Small final layer init keeps initial commands gentle and centered.
        _init_weights(self.net[-2], gain=0.01)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class TwinCritic(nn.Module):
    """Clipped double Q-network (Q1, Q2) for TD3 overestimation control."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        in_dim = state_dim + action_dim

        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        for net in (self.q1, self.q2):
            for m in net[:-1]:
                _init_weights(m, gain=nn.init.calculate_gain('relu'))
            _init_weights(net[-1], gain=1.0)

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)

    def q1_forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa)
