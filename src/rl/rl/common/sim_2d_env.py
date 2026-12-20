"""Fast pure-NumPy 2D kinematic mirror of Onyx's Gazebo arena_env.

Matches the exact arena geometry from `simulation/arena_env.py`:
  - Walled square arena: [-12.0, +12.0] m
  - Traffic cones: 0.4 m x 0.4 m square boxes (BOX_HALF = 0.2)
  - Robot enclosing circle: ROBOT_RADIUS = 1.05 m
  - Goal tolerance: 0.5 m
  - 2D LiDAR: configurable sectors over 360 deg, range [0.10, 12.0] m

Allows training ACR-TD3 (and teammates' algorithms) 50-100x faster without
Gazebo spawn timeouts, then loading the exact same `.pt` checkpoint into
`eval_node` for Gazebo evaluation.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

WALL_HALF = 12.0
BOX_HALF = 0.2
ROBOT_RADIUS = 1.05
CLEARANCE = 0.15
SPAWN_LIMIT = 10.5
OBSTACLE_COORD_LIMIT = 11.2
GOAL_TOLERANCE = 0.5


def _normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _ray_aabb_intersect(
    ox: float,
    oy: float,
    dx: np.ndarray,
    dy: np.ndarray,
    cx: float,
    cy: float,
    half: float,
    max_range: float,
) -> np.ndarray:
    """Vectorized 2D ray vs axis-aligned square intersection distances."""
    eps = 1e-9
    inv_dx = np.where(np.abs(dx) > eps, 1.0 / np.where(np.abs(dx) > eps, dx, 1.0), np.inf)
    inv_dy = np.where(np.abs(dy) > eps, 1.0 / np.where(np.abs(dy) > eps, dy, 1.0), np.inf)

    tx1 = ((cx - half) - ox) * inv_dx
    tx2 = ((cx + half) - ox) * inv_dx
    tmin_x = np.minimum(tx1, tx2)
    tmax_x = np.maximum(tx1, tx2)

    ty1 = ((cy - half) - oy) * inv_dy
    ty2 = ((cy + half) - oy) * inv_dy
    tmin_y = np.minimum(ty1, ty2)
    tmax_y = np.maximum(ty1, ty2)

    tmin = np.maximum(tmin_x, tmin_y)
    tmax = np.minimum(tmax_x, tmax_y)

    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin <= max_range)
    t = np.where(tmin >= 0.0, tmin, tmax)
    return np.where(hit & (t >= 0.0), t, max_range)


class Sim2DArenaEnv:
    """Zero-dependency 2D kinematic RL environment matching OnyxArenaEnv."""

    def __init__(
        self,
        env_config: dict,
        reward_config: dict,
        min_obstacles: int = 3,
        max_obstacles: int = 10,
        seed: int = 42,
    ):
        self.env_cfg = env_config
        self.rew_cfg = reward_config
        self.min_obstacles = int(min_obstacles)
        self.max_obstacles = int(max_obstacles)
        self.rng = np.random.default_rng(seed)

        self.num_sectors = int(env_config.get('lidar_sectors', 36))
        self.lidar_min = float(env_config.get('lidar_min_range', 0.10))
        self.lidar_max = float(env_config.get('lidar_max_range', 12.0))
        self.max_goal_dist = float(env_config.get('max_goal_dist', 30.0))
        self.step_dt = float(env_config.get('step_dt', 0.10))
        self.max_steps = int(env_config.get('max_steps_per_episode', 300))
        self.goal_tolerance = float(env_config.get('goal_tolerance', GOAL_TOLERANCE))

        # Cast 4 rays per sector and take min per sector (fast + accurate for thin cones).
        self.rays_per_sector = 4
        self.num_rays = self.num_sectors * self.rays_per_sector
        self._ray_angles = np.linspace(
            -math.pi, math.pi, self.num_rays, endpoint=False, dtype=np.float32
        )

        # Match OnyxArenaEnv exact state/action dimensions.
        self.state_dim = self.num_sectors + 5
        self.action_dim = 2

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.goal = (4.0, -4.0)
        self.obstacles: List[Tuple[float, float]] = []
        self._prev_dist: Optional[float] = None
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._step_count = 0

    def _point_is_free(self, x: float, y: float, obstacles: List[Tuple[float, float]]) -> bool:
        if abs(x) > SPAWN_LIMIT or abs(y) > SPAWN_LIMIT:
            return False
        margin = ROBOT_RADIUS + CLEARANCE
        for ox, oy in obstacles:
            dx = max(abs(x - ox) - BOX_HALF, 0.0)
            dy = max(abs(y - oy) - BOX_HALF, 0.0)
            if math.hypot(dx, dy) <= margin:
                return False
        return True

    def _check_collision(self) -> bool:
        # Arena walls at +/-12m
        if abs(self.x) + ROBOT_RADIUS >= WALL_HALF or abs(self.y) + ROBOT_RADIUS >= WALL_HALF:
            return True
        # Cone boxes
        for ox, oy in self.obstacles:
            dx = max(abs(self.x - ox) - BOX_HALF, 0.0)
            dy = max(abs(self.y - oy) - BOX_HALF, 0.0)
            if math.hypot(dx, dy) <= ROBOT_RADIUS:
                return True
        return False

    def _sample_scenario(self) -> None:
        count = int(self.rng.integers(self.min_obstacles, self.max_obstacles + 1))
        obstacles: List[Tuple[float, float]] = []
        for _ in range(300):
            if len(obstacles) == count:
                break
            cx = float(self.rng.uniform(-OBSTACLE_COORD_LIMIT, OBSTACLE_COORD_LIMIT))
            cy = float(self.rng.uniform(-OBSTACLE_COORD_LIMIT, OBSTACLE_COORD_LIMIT))
            if any(abs(cx - ox) < 1.4 and abs(cy - oy) < 1.4 for ox, oy in obstacles):
                continue
            obstacles.append((cx, cy))
        self.obstacles = obstacles

        # Sample collision-free start
        for _ in range(200):
            sx = float(self.rng.uniform(-SPAWN_LIMIT, SPAWN_LIMIT))
            sy = float(self.rng.uniform(-SPAWN_LIMIT, SPAWN_LIMIT))
            if self._point_is_free(sx, sy, obstacles):
                self.x, self.y = sx, sy
                self.yaw = float(self.rng.uniform(-math.pi, math.pi))
                break
        else:
            self.x, self.y, self.yaw = 0.0, 0.0, 0.0

        # Sample collision-free goal at least 2.0 m from start
        for _ in range(200):
            gx = float(self.rng.uniform(-SPAWN_LIMIT, SPAWN_LIMIT))
            gy = float(self.rng.uniform(-SPAWN_LIMIT, SPAWN_LIMIT))
            if self._point_is_free(gx, gy, obstacles) and math.hypot(gx - self.x, gy - self.y) >= 2.0:
                self.goal = (gx, gy)
                break
        else:
            self.goal = (4.0, -4.0)

    def _raycast_lidar(self) -> Tuple[np.ndarray, float]:
        angles = self._ray_angles + self.yaw
        dx = np.cos(angles)
        dy = np.sin(angles)

        # Intersections with the 4 arena walls at +/- WALL_HALF
        eps = 1e-9
        inv_dx = np.where(np.abs(dx) > eps, 1.0 / np.where(np.abs(dx) > eps, dx, 1.0), np.inf)
        inv_dy = np.where(np.abs(dy) > eps, 1.0 / np.where(np.abs(dy) > eps, dy, 1.0), np.inf)

        tx_wall = np.where(dx > 0, (WALL_HALF - self.x) * inv_dx, (-WALL_HALF - self.x) * inv_dx)
        ty_wall = np.where(dy > 0, (WALL_HALF - self.y) * inv_dy, (-WALL_HALF - self.y) * inv_dy)
        ranges = np.minimum(np.minimum(tx_wall, ty_wall), self.lidar_max)
        ranges = np.where(ranges >= 0.0, ranges, self.lidar_max)

        # Intersections with cone boxes
        for ox, oy in self.obstacles:
            t = _ray_aabb_intersect(self.x, self.y, dx, dy, ox, oy, BOX_HALF, self.lidar_max)
            ranges = np.minimum(ranges, t)

        # Subtract distance to rover rim so values roughly match front-mounted LiDAR clearance
        ranges = np.clip(ranges - 0.65, self.lidar_min, self.lidar_max)

        sector_mins = ranges.reshape(self.num_sectors, self.rays_per_sector).min(axis=1).astype(np.float32)
        raw_min = float(sector_mins.min())
        normalized = (sector_mins - self.lidar_min) / max(self.lidar_max - self.lidar_min, 1e-6)
        return np.clip(normalized, 0.0, 1.0), raw_min

    def _compute_obs_and_metrics(self) -> Tuple[np.ndarray, float, float, float, bool, bool]:
        sectors, min_lidar = self._raycast_lidar()
        dx = self.goal[0] - self.x
        dy = self.goal[1] - self.y
        dist = math.hypot(dx, dy)
        heading_err = _normalize_angle(math.atan2(dy, dx) - self.yaw)

        dist_norm = float(np.clip(dist / max(self.max_goal_dist, 1e-6), 0.0, 1.0))
        obs = np.concatenate([
            sectors,
            np.array(
                [
                    dist_norm,
                    math.sin(heading_err),
                    math.cos(heading_err),
                    float(self._prev_action[0]),
                    float(self._prev_action[1]),
                ],
                dtype=np.float32,
            ),
        ])

        goal_reached = dist <= self.goal_tolerance
        collision = self._check_collision()
        return obs, dist, heading_err, min_lidar, goal_reached, collision

    def _compute_reward(
        self,
        dist: float,
        heading_err: float,
        min_lidar: float,
        action: np.ndarray,
        prev_action: np.ndarray,
        goal_reached: bool,
        collision: bool,
    ) -> float:
        r_cfg = self.rew_cfg
        progress = (self._prev_dist - dist) if self._prev_dist is not None else 0.0
        reward = float(r_cfg.get('progress_scale', 12.0)) * progress
        reward += float(r_cfg.get('heading_scale', 0.1)) * math.cos(heading_err)
        reward += float(r_cfg.get('step_penalty', -0.05))

        delta = action - prev_action
        reward -= float(r_cfg.get('smooth_dv_penalty', 0.25)) * float(delta[0] ** 2)
        reward -= float(r_cfg.get('smooth_dw_penalty', 0.25)) * float(delta[1] ** 2)

        safety_margin = float(r_cfg.get('safety_margin', 0.90))
        if min_lidar < safety_margin:
            reward -= float(r_cfg.get('proximity_penalty', 1.0)) * (safety_margin - min_lidar)

        if goal_reached:
            reward += float(r_cfg.get('goal_bonus', 100.0))
        elif collision:
            reward += float(r_cfg.get('collision_penalty', -100.0))
        return float(reward)

    def reset(self) -> Tuple[np.ndarray, Dict]:
        self._sample_scenario()
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._step_count = 0
        obs, dist, _, min_lidar, _, _ = self._compute_obs_and_metrics()
        self._prev_dist = dist
        return obs, {'distance_to_goal': dist, 'min_lidar': min_lidar}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        action = np.asarray(action, dtype=np.float32)
        prev_action = self._prev_action.copy()

        v, w = float(action[0]), float(action[1])
        self.yaw = _normalize_angle(self.yaw + w * self.step_dt)
        self.x += v * math.cos(self.yaw) * self.step_dt
        self.y += v * math.sin(self.yaw) * self.step_dt
        self._step_count += 1

        obs, dist, heading_err, min_lidar, goal_reached, collision = self._compute_obs_and_metrics()
        truncated = self._step_count >= self.max_steps
        done = bool(goal_reached or collision or truncated)

        reward = self._compute_reward(
            dist=dist,
            heading_err=heading_err,
            min_lidar=min_lidar,
            action=action,
            prev_action=prev_action,
            goal_reached=goal_reached,
            collision=collision,
        )

        self._prev_dist = dist
        self._prev_action = action.copy()

        info = {
            'distance_to_goal': dist,
            'min_lidar': min_lidar,
            'goal_reached': goal_reached,
            'collision': collision,
            'truncated': truncated,
            'step': self._step_count,
            'delta_action': (action - prev_action).tolist(),
        }
        return obs, reward, done, info

    def stop_robot(self) -> None:
        return
