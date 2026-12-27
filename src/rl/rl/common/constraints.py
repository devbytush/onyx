"""Shared action constraint and smoothing layer for all Onyx RL algorithms.

Used by ACR-TD3, SAC, and TQC so all three algorithms operate under the exact
same physical velocity limits, slew-rate limits, and smoothing contract.
"""

import numpy as np


class ActionConstraints:
    """Enforces physical velocity bounds, slew-rate limits, and EMA smoothing.

    Operates on 2D differential-drive actions [v, w]:
      - v in [v_min, v_max] (m/s)
      - w in [w_min, w_max] (rad/s)
      - |v_t - v_{t-1}| <= max_dv
      - |w_t - w_{t-1}| <= max_dw
      - optional EMA smoothing: a_smooth = alpha * a_limited + (1 - alpha) * a_{t-1}
    """

    def __init__(
        self,
        v_min: float = -0.1,
        v_max: float = 0.8,
        w_min: float = -1.0,
        w_max: float = 1.0,
        max_dv: float = 0.15,
        max_dw: float = 0.30,
        ema_alpha: float = 0.7,
    ):
        self.low = np.array([v_min, w_min], dtype=np.float32)
        self.high = np.array([v_max, w_max], dtype=np.float32)
        self.max_delta = np.array([max_dv, max_dw], dtype=np.float32)
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))

    @classmethod
    def from_config(cls, cfg: dict) -> 'ActionConstraints':
        return cls(
            v_min=float(cfg.get('v_min', -0.1)),
            v_max=float(cfg.get('v_max', 0.8)),
            w_min=float(cfg.get('w_min', -1.0)),
            w_max=float(cfg.get('w_max', 1.0)),
            max_dv=float(cfg.get('max_dv', 0.15)),
            max_dw=float(cfg.get('max_dw', 0.30)),
            ema_alpha=float(cfg.get('ema_alpha', 0.7)),
        )

    def scale_from_tanh(self, normalized_action: np.ndarray) -> np.ndarray:
        """Map tanh output in [-1, 1] to physical [v, w] bounds."""
        a = np.clip(np.asarray(normalized_action, dtype=np.float32), -1.0, 1.0)
        return self.low + 0.5 * (a + 1.0) * (self.high - self.low)

    def normalize_to_tanh(self, physical_action: np.ndarray) -> np.ndarray:
        """Map physical [v, w] back to [-1, 1]."""
        span = np.maximum(self.high - self.low, 1e-6)
        a = 2.0 * (np.asarray(physical_action, dtype=np.float32) - self.low) / span - 1.0
        return np.clip(a, -1.0, 1.0)

    def apply(self, raw_action: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
        """Apply box bounds, slew-rate limit, and EMA smoothing."""
        raw = np.clip(np.asarray(raw_action, dtype=np.float32), self.low, self.high)
        prev = np.clip(np.asarray(prev_action, dtype=np.float32), self.low, self.high)

        delta = np.clip(raw - prev, -self.max_delta, self.max_delta)
        rate_limited = prev + delta

        smoothed = self.ema_alpha * rate_limited + (1.0 - self.ema_alpha) * prev
        return np.clip(smoothed, self.low, self.high).astype(np.float32)
