"""Action-Constrained / Smooth-Control TD3 (ACR-TD3) agent."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from rl.common.base_agent import BaseAgent
from .constraints import ActionConstraints

try:
    import torch
    import torch.nn.functional as F
    from .networks import Actor, TwinCritic
except ImportError:  # pragma: no cover - allows non-torch tests/imports
    torch = None
    F = None
    Actor = None
    TwinCritic = None


class ACRTD3Agent(BaseAgent):
    """TD3 with physical action constraints and actor smoothness regularization.

    Key differences from vanilla TD3:
      1. Hard action constraints (velocity bounds, slew-rate limit, EMA smoothing)
         via `ActionConstraints` at execution time.
      2. Actor smoothness regularization loss:
             L_actor = -E[Q1(s, pi(s))] + lambda_smooth * E[||pi(s) - a_prev_norm||^2]
         plus an optional bound-margin penalty when commands saturate near +/-1.
    """

    def __init__(self, state_dim: int, action_dim: int, config: Optional[dict] = None):
        super().__init__(state_dim, action_dim, config)
        if torch is None:
            raise ImportError(
                'PyTorch is required for ACRTD3Agent. Install it with: pip install torch'
            )

        algo_cfg = self.config.get('algo', {})
        action_cfg = self.config.get('action', {})

        self.device = torch.device(
            algo_cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.constraints = ActionConstraints.from_config(action_cfg)

        hidden_dim = int(algo_cfg.get('hidden_dim', 256))
        self.gamma = float(algo_cfg.get('gamma', 0.99))
        self.tau = float(algo_cfg.get('tau', 0.005))
        self.batch_size = int(algo_cfg.get('batch_size', 256))
        self.policy_noise = float(algo_cfg.get('policy_noise', 0.15))
        self.noise_clip = float(algo_cfg.get('noise_clip', 0.35))
        self.policy_delay = int(algo_cfg.get('policy_delay', 2))
        self.exploration_noise = float(algo_cfg.get('exploration_noise', 0.15))
        self.exploration_noise_min = float(algo_cfg.get('exploration_noise_min', 0.05))
        self.max_grad_norm = float(algo_cfg.get('max_grad_norm', 1.0))
        self.smooth_coef = float(algo_cfg.get('smooth_coef', 0.25))
        self.rate_violation_coef = float(algo_cfg.get('rate_violation_coef', 0.10))

        self.actor = Actor(state_dim, action_dim, hidden_dim).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=float(algo_cfg.get('actor_lr', 3e-4))
        )

        self.critic = TwinCritic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=float(algo_cfg.get('critic_lr', 3e-4))
        )

        # Normalized max delta per step for soft slew-rate penalty inside actor loss.
        span = np.maximum(self.constraints.high - self.constraints.low, 1e-6)
        max_delta_norm = 2.0 * self.constraints.max_delta / span
        self._max_delta_norm = torch.as_tensor(
            max_delta_norm, dtype=torch.float32, device=self.device
        )

        self.total_it = 0

    def select_action(
        self,
        state: np.ndarray,
        prev_action: np.ndarray,
        explore: bool = False,
    ) -> np.ndarray:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            norm_action = self.actor(state_t).cpu().numpy()[0]

        if explore:
            noise = np.random.normal(0.0, self.exploration_noise, size=self.action_dim).astype(
                np.float32
            )
            norm_action = np.clip(norm_action + noise, -1.0, 1.0)

        physical_raw = self.constraints.scale_from_tanh(norm_action)
        return self.constraints.apply(physical_raw, prev_action)

    def _phys_to_norm_tensor(self, actions_phys: np.ndarray) -> torch.Tensor:
        arr = np.asarray(actions_phys, dtype=np.float32)
        span = np.maximum(self.constraints.high - self.constraints.low, 1e-6)
        norm = np.clip(2.0 * (arr - self.constraints.low) / span - 1.0, -1.0, 1.0)
        return torch.as_tensor(norm, dtype=torch.float32, device=self.device)

    def set_exploration_noise(self, noise: float) -> None:
        self.exploration_noise = float(max(noise, self.exploration_noise_min))

    def update(self, replay_buffer) -> Optional[Dict[str, float]]:
        if len(replay_buffer) < self.batch_size:
            return None

        self.total_it += 1
        batch = replay_buffer.sample(self.batch_size)

        state = torch.as_tensor(batch['state'], dtype=torch.float32, device=self.device)
        next_state = torch.as_tensor(batch['next_state'], dtype=torch.float32, device=self.device)
        reward = torch.as_tensor(batch['reward'], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(batch['done'], dtype=torch.float32, device=self.device)

        action = self._phys_to_norm_tensor(batch['action'])
        prev_action = self._phys_to_norm_tensor(batch['prev_action'])

        # 1. Twin Critic update with target policy smoothing.
        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_action = (self.actor_target(next_state) + noise).clamp(-1.0, 1.0)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = reward + (1.0 - done) * self.gamma * torch.min(target_q1, target_q2)

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        if self.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_opt.step()

        metrics: Dict[str, float] = {
            'critic_loss': float(critic_loss.item()),
            'q_mean': float(current_q1.mean().item()),
        }

        # 2. Delayed Actor update with ACR smoothness & slew-rate regularization.
        if self.total_it % self.policy_delay == 0:
            pi_action = self.actor(state)
            q_value = self.critic.q1_forward(state, pi_action)

            delta = pi_action - prev_action
            smooth_loss = (delta ** 2).mean()
            rate_excess = F.relu(torch.abs(delta) - self._max_delta_norm)
            rate_loss = (rate_excess ** 2).mean()

            actor_loss = (
                -q_value.mean()
                + self.smooth_coef * smooth_loss
                + self.rate_violation_coef * rate_loss
            )

            self.actor_opt.zero_grad()
            actor_loss.backward()
            if self.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.actor_opt.step()

            # Soft update target networks.
            with torch.no_grad():
                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

            metrics['actor_loss'] = float(actor_loss.item())
            metrics['smooth_loss'] = float(smooth_loss.item())
            metrics['rate_loss'] = float(rate_loss.item())

        return metrics

    def save(self, path: str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                'algo': 'acr_td3',
                'state_dim': self.state_dim,
                'action_dim': self.action_dim,
                'total_it': self.total_it,
                'config': self.config,
                'actor': self.actor.state_dict(),
                'actor_target': self.actor_target.state_dict(),
                'critic': self.critic.state_dict(),
                'critic_target': self.critic_target.state_dict(),
                'actor_opt': self.actor_opt.state_dict(),
                'critic_opt': self.critic_opt.state_dict(),
            },
            out,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint['actor'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        if 'actor_opt' in checkpoint:
            self.actor_opt.load_state_dict(checkpoint['actor_opt'])
        if 'critic_opt' in checkpoint:
            self.critic_opt.load_state_dict(checkpoint['critic_opt'])
        self.total_it = int(checkpoint.get('total_it', 0))
