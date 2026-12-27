"""Shared evaluation / inference ROS 2 node for Onyx RL algorithms.

Example:
    ros2 run rl eval_node --algo acr_td3 --config src/rl/configs/acr_td3.yaml --policy checkpoints/acr_td3/best.pt
"""

import argparse
import threading
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.executors import SingleThreadedExecutor

from rl.algorithms import create_agent
from rl.common.onyx_env import OnyxArenaEnv


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate a trained Onyx RL policy.')
    parser.add_argument('--algo', type=str, default='acr_td3', help='Algorithm name.')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file.')
    parser.add_argument('--policy', type=str, required=True, help='Path to trained checkpoint (.pt).')
    parser.add_argument('--episodes', type=int, default=10, help='Number of evaluation episodes.')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not Path(args.policy).is_file():
        raise FileNotFoundError(f'Policy checkpoint not found: {args.policy}')
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    rclpy.init()
    env = OnyxArenaEnv(
        env_config=cfg.get('env', {}),
        reward_config=cfg.get('reward', {}),
        node_name=f'onyx_eval_{args.algo}',
    )
    executor = SingleThreadedExecutor()
    executor.add_node(env)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    agent = create_agent(args.algo, state_dim=env.state_dim, action_dim=env.action_dim, config=cfg)
    agent.load(args.policy)
    env.get_logger().info(f'Loaded {args.algo} policy from {args.policy}')

    successes = 0
    collisions = 0
    total_rewards = []
    mean_jerks = []

    try:
        for ep in range(1, args.episodes + 1):
            state, _ = env.reset()
            agent.reset_episode()
            prev_action = np.zeros(env.action_dim, dtype=np.float32)
            ep_reward = 0.0
            jerks = []
            done = False
            info = {}

            while not done and rclpy.ok():
                action = agent.select_action(state, prev_action, explore=False)
                next_state, reward, done, info = env.step(action)
                jerks.append(float(np.linalg.norm(action - prev_action)))
                state = next_state
                prev_action = action
                ep_reward += reward

            if info.get('goal_reached'):
                successes += 1
            if info.get('collision'):
                collisions += 1
            total_rewards.append(ep_reward)
            mean_jerk = float(np.mean(jerks)) if jerks else 0.0
            mean_jerks.append(mean_jerk)

            env.get_logger().info(
                f'[EVAL {args.algo}] ep={ep}/{args.episodes} reward={ep_reward:.2f} '
                f'goal={info.get("goal_reached")} col={info.get("collision")} jerk={mean_jerk:.3f}'
            )

        if total_rewards:
            env.get_logger().info(
                f'Summary ({len(total_rewards)}/{args.episodes} eps): '
                f'success={successes}/{len(total_rewards)} '
                f'({100.0 * successes / max(len(total_rewards), 1):.1f}%), '
                f'collisions={collisions}, '
                f'avg_reward={np.mean(total_rewards):.2f}, '
                f'avg_jerk={np.mean(mean_jerks):.4f}'
            )
    except KeyboardInterrupt:
        pass
    finally:
        env.stop_robot()
        executor.shutdown()
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
