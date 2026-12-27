"""ROS 2 environment wrapper over Onyx's arena_env manager.

Shared by all RL algorithms so everyone trains and evaluates on the exact
same observation, action, reward, and reset contract.
"""

import json
import math
import threading
import time
from typing import Dict, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .lidar_utils import downsample_lidar


def _normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _yaw_from_quaternion(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class OnyxArenaEnv(Node):
    """Gym-style ROS 2 interface for the Onyx Gazebo navigation arena."""

    def __init__(self, env_config: dict, reward_config: dict, node_name: str = 'onyx_rl_env'):
        super().__init__(node_name)
        self.env_cfg = env_config
        self.rew_cfg = reward_config

        self.num_sectors = int(env_config.get('lidar_sectors', 36))
        self.lidar_min = float(env_config.get('lidar_min_range', 0.10))
        self.lidar_max = float(env_config.get('lidar_max_range', 12.0))
        self.lidar_self_filter = float(env_config.get('lidar_self_filter_range', 0.0))
        self.max_goal_dist = float(env_config.get('max_goal_dist', 30.0))
        self.step_dt = float(env_config.get('step_dt', 0.1))
        self.max_steps = int(env_config.get('max_steps_per_episode', 300))
        self.reset_timeout = float(env_config.get('reset_timeout_sec', 30.0))
        self.lidar_collision_dist = float(env_config.get('lidar_collision_dist', 0.30))
        self.use_lidar_collision = bool(env_config.get('use_lidar_collision', False))

        # Observation: [lidar_sectors, dist_norm, sin(heading), cos(heading), prev_v, prev_w]
        self.state_dim = self.num_sectors + 5
        self.action_dim = 2  # [linear_x (v), angular_z (w)]

        self._lock = threading.Lock()
        self._scan_ranges: Optional[np.ndarray] = None
        self._scan_stamp: float = 0.0
        self._odom_vel: Tuple[float, float] = (0.0, 0.0)
        self._odom_pose: Optional[Tuple[float, float, float]] = None
        self._arena_state: Optional[dict] = None
        self._arena_stamp: float = 0.0

        self._prev_dist: Optional[float] = None
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._step_count = 0

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._reset_client = self.create_client(Trigger, '/arena/reset')

        self.create_subscription(LaserScan, '/lidar/scan', self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self._odom_cb, qos_profile_sensor_data)
        self.create_subscription(String, '/arena/state', self._state_cb, 10)

    # ------------------------------------------------------------------
    # ROS 2 callbacks
    # ------------------------------------------------------------------
    def _scan_cb(self, msg: LaserScan) -> None:
        with self._lock:
            self._scan_ranges = np.asarray(msg.ranges, dtype=np.float32)
            self._scan_stamp = time.monotonic()

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist
        yaw = _yaw_from_quaternion(q)
        with self._lock:
            self._odom_pose = (float(p.x), float(p.y), yaw)
            self._odom_vel = (float(v.linear.x), float(v.angular.z))

    def _state_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        with self._lock:
            self._arena_state = data
            self._arena_stamp = time.monotonic()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def stop_robot(self) -> None:
        self._cmd_pub.publish(Twist())

    def _publish_action(self, action: np.ndarray) -> None:
        msg = Twist()
        msg.linear.x = float(action[0])
        msg.angular.z = float(action[1])
        self._cmd_pub.publish(msg)

    def _wait_for_data(self, after_time: float, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and rclpy.ok():
            with self._lock:
                scan_ok = self._scan_ranges is not None and self._scan_stamp >= after_time
                state_ok = (
                    self._arena_state is not None
                    and self._arena_stamp >= after_time
                    and self._arena_state.get('phase') == 'ready'
                    and self._arena_state.get('robot_world') is not None
                    and self._arena_state.get('distance_to_goal') is not None
                )
            if scan_ok and state_ok:
                return
            time.sleep(0.05)
        raise TimeoutError('Timed out waiting for fresh /lidar/scan and /arena/state data.')

    def _compute_obs_and_metrics(self) -> Tuple[np.ndarray, float, float, float, bool, bool]:
        with self._lock:
            ranges = self._scan_ranges
            state = self._arena_state

        if ranges is None or state is None or state.get('robot_world') is None:
            raise RuntimeError('Sensor or arena state not yet available.')

        sectors, min_lidar = downsample_lidar(
            ranges,
            num_sectors=self.num_sectors,
            min_range=self.lidar_min,
            max_range=self.lidar_max,
            self_filter_range=self.lidar_self_filter,
        )

        robot = state['robot_world']
        goal = state['scenario']['goal']
        dx = float(goal['x']) - float(robot['x'])
        dy = float(goal['y']) - float(robot['y'])
        dist = math.hypot(dx, dy)
        goal_angle = math.atan2(dy, dx)
        heading_err = _normalize_angle(goal_angle - float(robot['yaw']))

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

        goal_reached = bool(state.get('goal_reached'))
        contact_collision = bool(state.get('collision')) if state.get('collision') is not None else False
        lidar_collision = self.use_lidar_collision and (min_lidar <= self.lidar_collision_dist)
        collision = contact_collision or lidar_collision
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
        reward = float(r_cfg.get('progress_scale', 10.0)) * progress
        reward += float(r_cfg.get('heading_scale', 0.1)) * math.cos(heading_err)
        reward += float(r_cfg.get('step_penalty', -0.05))

        # Action-smoothness penalty (encourages smooth v, w commands).
        delta = action - prev_action
        reward -= float(r_cfg.get('smooth_dv_penalty', 0.2)) * float(delta[0] ** 2)
        reward -= float(r_cfg.get('smooth_dw_penalty', 0.2)) * float(delta[1] ** 2)

        # Soft obstacle proximity penalty before hard collision.
        safety_margin = float(r_cfg.get('safety_margin', 1.6))
        if min_lidar < safety_margin:
            reward -= float(r_cfg.get('proximity_penalty', 1.0)) * (safety_margin - min_lidar)

        if goal_reached:
            reward += float(r_cfg.get('goal_bonus', 100.0))
        elif collision:
            reward += float(r_cfg.get('collision_penalty', -100.0))

        return float(reward)

    # ------------------------------------------------------------------
    # Gym-like API
    # ------------------------------------------------------------------
    def reset(self, max_retries: int = 3) -> Tuple[np.ndarray, Dict]:
        """Call /arena/reset (with retries for flaky Gazebo spawns) and return (initial_obs, info)."""
        last_err: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                self.stop_robot()
                if not self._reset_client.wait_for_service(timeout_sec=10.0):
                    raise RuntimeError(
                        '/arena/reset service is unavailable. Is simulation running with world:=arena?'
                    )

                call_time = time.monotonic()
                future = self._reset_client.call_async(Trigger.Request())
                deadline = time.monotonic() + self.reset_timeout
                while not future.done() and time.monotonic() < deadline and rclpy.ok():
                    time.sleep(0.05)

                if not future.done():
                    raise TimeoutError('/arena/reset service call timed out.')
                resp = future.result()
                if not resp.success:
                    raise RuntimeError(f'/arena/reset failed: {resp.message}')

                self._wait_for_data(after_time=call_time, timeout=15.0)
                self._prev_action = np.zeros(2, dtype=np.float32)
                self._step_count = 0

                obs, dist, _, min_lidar, _, _ = self._compute_obs_and_metrics()
                self._prev_dist = dist
                info = {
                    'distance_to_goal': dist,
                    'min_lidar': min_lidar,
                    'scenario': json.loads(resp.message) if resp.message else {},
                }
                return obs, info
            except (RuntimeError, TimeoutError) as exc:
                last_err = exc
                wait_sec = 6.0 if 'already in progress' in str(exc).lower() else 2.0
                self.get_logger().warning(
                    f'Reset attempt {attempt}/{max_retries} failed ({exc}); retrying in {wait_sec:.0f}s...'
                )
                time.sleep(wait_sec)

        raise RuntimeError(f'All {max_retries} /arena/reset attempts failed: {last_err}')

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Apply constrained action [v, w], wait step_dt, return (obs, reward, done, info)."""
        action = np.asarray(action, dtype=np.float32)
        prev_action = self._prev_action.copy()

        self._publish_action(action)
        time.sleep(self.step_dt)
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

        if done:
            self.stop_robot()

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
