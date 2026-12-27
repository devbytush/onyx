# Onyx `rl` Package

Modular ROS 2 reinforcement learning package designed so **any new RL algorithm** (e.g. SAC, TQC, PPO) can plug in alongside `ACR-TD3` with zero edits to the training, evaluation, or visualization infrastructure.

## Package Layout

```text
src/rl/
├── configs/
│   └── acr_td3.yaml          # Reference config (env, action, reward, algo, train)
└── rl/
    ├── common/               # Shared infrastructure for all algorithms
    │   ├── base_agent.py     # Abstract BaseAgent interface
    │   ├── constraints.py    # Shared ActionConstraints (v/w bounds, Δv/Δω limits, EMA)
    │   ├── lidar_utils.py    # Sector downsampling + self-hit filter (0.45 m)
    │   ├── replay_buffer.py  # Ring buffer storing (s, a, prev_a, r, s', done)
    │   ├── onyx_env.py       # ROS 2 Gazebo wrapper (/arena/reset, /arena/state, /lidar/scan)
    │   ├── sim_2d_env.py     # Pure-NumPy 2D mirror (~3,700 steps/sec, zero ROS)
    │   └── web_viz.py        # Live browser dashboard at http://localhost:8080
    ├── algorithms/
    │   ├── __init__.py       # Extensible registry: create_agent(), register_agent(), list_algorithms()
    │   └── acr_td3/          # Action-Constrained / Smooth-Control TD3
    ├── train.py              # Shared trainer (--algo, --sim {2d,gazebo}, --output-dir)
    └── eval_node.py          # Shared Gazebo evaluator
```

## Shared MDP Contract

- **Observation (`state_dim = 41`):**
  `[36 normalized LiDAR min-range sectors in [0, 1], dist_norm, sin(heading_err), cos(heading_err), prev_v, prev_w]`
- **Action (`action_dim = 2`):**
  Physical `[v (m/s), w (rad/s)]`, constrained via `rl.common.constraints.ActionConstraints`.
- **Replay buffer batch keys:**
  `'state'`, `'action'`, `'prev_action'`, `'reward'`, `'next_state'`, `'done'`
  *(Time-limit truncations bootstrap with `done=0`; only `goal_reached` and `collision` set `done=1`.)*
- **Output artifacts per run:** `best.pt` (rolling 20-ep avg reward), `latest.pt`, `config.yaml`, and `metrics.csv` (`episode, steps, global_steps, episode_reward, goal_reached, collision, mean_jerk, sr50, actor_loss, critic_loss, q_mean, alpha`).

## Adding a New Algorithm

1. Create `src/rl/rl/algorithms/<algo_name>/agent.py` subclassing `rl.common.base_agent.BaseAgent` (`select_action`, `update`, `save`, `load`).
2. Add a loader entry to `_REGISTRY` in `src/rl/rl/algorithms/__init__.py` (or call `register_agent()`).
3. Copy `src/rl/configs/acr_td3.yaml` to `src/rl/configs/<algo_name>.yaml` and keep `env`, `action`, and `reward` identical for fair benchmarking.
4. Optional hooks supported automatically by `train.py`:
   - `self.constraints` (`ActionConstraints`) for constrained warmup exploration
   - `set_exploration_noise(noise)` for noise decay
   - returning `'alpha'` from `update()` to log entropy temperature in `metrics.csv`

## Build & Run

```bash
# Build
cd ~/onyx
colcon build --packages-select rl && source install/setup.bash

# Fast 2D training (no Gazebo required)
ros2 run rl train --algo acr_td3 --config src/rl/configs/acr_td3.yaml --sim 2d --episodes 500

# Live Gazebo evaluation + browser dashboard (works even when WSLg GUI is blank)
# Terminal 1: ros2 launch simulation arena.launch.py headless:=true
# Terminal 2: ros2 run rl web_viz    # open http://localhost:8080
# Terminal 3:
ros2 run rl eval_node --algo acr_td3 --config src/rl/configs/acr_td3.yaml --policy checkpoints/acr_td3/best.pt --episodes 10
```
