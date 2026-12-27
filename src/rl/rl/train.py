"""Shared training entrypoint for Onyx RL algorithms.

Gazebo training:
    ros2 run rl train --algo acr_td3 --config src/rl/configs/acr_td3.yaml

Fast 2D pre-training (no Gazebo needed, 50-100x faster):
    ros2 run rl train --algo acr_td3 --config src/rl/configs/acr_td3.yaml --sim 2d
"""

import argparse
import csv
import threading
from pathlib import Path

import numpy as np
import yaml

from rl.algorithms import create_agent
from rl.common.replay_buffer import ReplayBuffer
from rl.common.sim_2d_env import Sim2DArenaEnv


def _sample_random_action(constraints, prev_action: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    norm = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
    raw = constraints.scale_from_tanh(norm)
    return constraints.apply(raw, prev_action)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train an Onyx RL navigation agent.')
    parser.add_argument('--algo', type=str, default='acr_td3', help='Registered algorithm name (default: acr_td3).')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file.')
    parser.add_argument('--sim', choices=('gazebo', '2d'), default='gazebo', help='Simulator backend.')
    parser.add_argument('--episodes', type=int, default=0, help='Override episodes from config.')
    parser.add_argument('--min-obstacles', type=int, default=3, help='Min cones (2d sim only).')
    parser.add_argument('--max-obstacles', type=int, default=10, help='Max cones (2d sim only).')
    parser.add_argument('--output-dir', type=str, default='', help='Override output_dir from config.')
    parser.add_argument('--resume', type=str, default='', help='Optional checkpoint path to resume from.')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg.get('train', {})
    seed = int(train_cfg.get('seed', 42))
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    output_dir = Path(args.output_dir or train_cfg.get('output_dir', f'checkpoints/{args.algo}'))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / 'metrics.csv'
    with open(output_dir / 'config.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    use_ros = args.sim == 'gazebo'
    rclpy = None
    executor = None

    if use_ros:
        import rclpy as _rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rl.common.onyx_env import OnyxArenaEnv

        rclpy = _rclpy
        rclpy.init()
        env = OnyxArenaEnv(
            env_config=cfg.get('env', {}),
            reward_config=cfg.get('reward', {}),
            node_name=f'onyx_train_{args.algo}',
        )
        executor = SingleThreadedExecutor()
        executor.add_node(env)
        threading.Thread(target=executor.spin, daemon=True).start()
        log = env.get_logger().info
        is_running = rclpy.ok
    else:
        env = Sim2DArenaEnv(
            env_config=cfg.get('env', {}),
            reward_config=cfg.get('reward', {}),
            min_obstacles=args.min_obstacles,
            max_obstacles=args.max_obstacles,
            seed=seed,
        )
        log = print
        is_running = lambda: True

    agent = create_agent(args.algo, state_dim=env.state_dim, action_dim=env.action_dim, config=cfg)
    if args.resume:
        agent.load(args.resume)
        log(f'Resumed {args.algo} from {args.resume}')

    replay = ReplayBuffer(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        max_size=int(train_cfg.get('replay_buffer_size', 200_000)),
    )

    episodes = args.episodes if args.episodes > 0 else int(train_cfg.get('episodes', 500))
    start_steps = int(train_cfg.get('start_steps', 400))
    save_every = int(train_cfg.get('save_every_episodes', 0))
    use_curriculum = (not use_ros) and bool(train_cfg.get('curriculum', False))
    init_noise = float(cfg.get('algo', {}).get('exploration_noise', 0.15))
    min_noise = float(cfg.get('algo', {}).get('exploration_noise_min', 0.05))
    global_steps = 0
    best_score = -float('inf')
    recent_goals = []
    recent_rewards = []

    try:
        with open(log_path, 'w', newline='', encoding='utf-8') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([
                'episode', 'steps', 'global_steps', 'episode_reward',
                'goal_reached', 'collision', 'mean_jerk', 'sr50',
                'actor_loss', 'critic_loss', 'q_mean', 'alpha',
            ])

            for ep in range(1, episodes + 1):
                if use_curriculum:
                    frac_ep = (ep - 1) / max(episodes - 1, 1)
                    if frac_ep < 0.25:
                        env.min_obstacles, env.max_obstacles = 0, min(3, args.max_obstacles)
                    elif frac_ep < 0.55:
                        env.min_obstacles, env.max_obstacles = min(2, args.max_obstacles), min(6, args.max_obstacles)
                    else:
                        env.min_obstacles, env.max_obstacles = args.min_obstacles, args.max_obstacles

                if hasattr(agent, 'set_exploration_noise'):
                    frac = (ep - 1) / max(episodes - 1, 1)
                    agent.set_exploration_noise(init_noise + (min_noise - init_noise) * frac)

                state, _ = env.reset()
                agent.reset_episode()
                prev_action = np.zeros(env.action_dim, dtype=np.float32)
                ep_reward = 0.0
                ep_steps = 0
                jerk_values = []
                actor_losses = []
                critic_losses = []
                q_means = []
                alphas = []
                done = False
                info = {}

                while not done and is_running():
                    if global_steps < start_steps and hasattr(agent, 'constraints'):
                        action = _sample_random_action(agent.constraints, prev_action, rng)
                    elif global_steps < start_steps:
                        action = rng.uniform(-0.5, 0.5, size=env.action_dim).astype(np.float32)
                    else:
                        action = agent.select_action(state, prev_action, explore=True)

                    next_state, reward, done, info = env.step(action)
                    # Bootstrap across time-limit truncations; only mark true terminals done.
                    terminal_done = bool(info.get('goal_reached') or info.get('collision'))
                    replay.add(state, action, prev_action, reward, next_state, terminal_done)

                    if global_steps >= start_steps:
                        metrics = agent.update(replay)
                        if metrics:
                            if 'critic_loss' in metrics:
                                critic_losses.append(metrics['critic_loss'])
                            if 'actor_loss' in metrics:
                                actor_losses.append(metrics['actor_loss'])
                            if 'q_mean' in metrics:
                                q_means.append(metrics['q_mean'])
                            if 'alpha' in metrics:
                                alphas.append(metrics['alpha'])

                    jerk_values.append(float(np.linalg.norm(action - prev_action)))
                    state = next_state
                    prev_action = action
                    ep_reward += reward
                    ep_steps += 1
                    global_steps += 1

                goal_flag = bool(info.get('goal_reached', False))
                recent_goals.append(1.0 if goal_flag else 0.0)
                if len(recent_goals) > 50:
                    recent_goals.pop(0)
                success_rate = 100.0 * float(np.mean(recent_goals))

                recent_rewards.append(ep_reward)
                if len(recent_rewards) > 20:
                    recent_rewards.pop(0)
                rolling_score = float(np.mean(recent_rewards))

                mean_jerk = float(np.mean(jerk_values)) if jerk_values else 0.0
                mean_actor = float(np.mean(actor_losses)) if actor_losses else float('nan')
                mean_critic = float(np.mean(critic_losses)) if critic_losses else float('nan')
                mean_q = float(np.mean(q_means)) if q_means else float('nan')
                mean_alpha = float(np.mean(alphas)) if alphas else float('nan')

                writer.writerow([
                    ep, ep_steps, global_steps, round(ep_reward, 3),
                    goal_flag,
                    bool(info.get('collision', False)),
                    round(mean_jerk, 4),
                    round(success_rate, 1),
                    round(mean_actor, 5) if np.isfinite(mean_actor) else '',
                    round(mean_critic, 5) if np.isfinite(mean_critic) else '',
                    round(mean_q, 4) if np.isfinite(mean_q) else '',
                    round(mean_alpha, 5) if np.isfinite(mean_alpha) else '',
                ])
                csv_file.flush()

                log(
                    f'[{args.algo}:{args.sim}] ep={ep}/{episodes} steps={ep_steps} '
                    f'reward={ep_reward:.2f} goal={goal_flag} '
                    f'col={info.get("collision")} min_d={info.get("min_lidar", -1.0):.2f} '
                    f'jerk={mean_jerk:.3f} sr50={success_rate:.0f}%'
                )

                # Save best.pt using rolling 20-ep average reward (more reliable than 1 lucky ep).
                score = rolling_score if ep >= 20 else ep_reward
                if score > best_score:
                    best_score = score
                    agent.save(str(output_dir / 'best.pt'))

                if save_every > 0 and ep % save_every == 0:
                    agent.save(str(output_dir / f'ep_{ep}.pt'))

    except KeyboardInterrupt:
        log('Training interrupted by user; saving latest checkpoint.')
    finally:
        agent.save(str(output_dir / 'latest.pt'))
        env.stop_robot()
        if use_ros and executor is not None:
            executor.shutdown()
            env.destroy_node()
            if rclpy is not None and rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
