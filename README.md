# Elite–Crowd MARL with Social Force Model

This project implements a dense multi-agent reinforcement learning (MARL)
system where a crowd cooperatively facilitates the movement of a single elite
agent.

## Core Ideas
- Physics governed by Social Force Model (SFM)
- Continuous control only
- RL injects into desired velocity (not forces)
- Same environment supports:
  - No-RL (pure physics)
  - Monte Carlo stochastic baseline
  - PPO-controlled MARL

## Agents
- Elite (red): objective is forward displacement with smooth motion
- Crowd (gray): shared policy, cannot overtake elite

## Metrics
- Elite displacement (maximize)
- Mean elite acceleration (minimize)
- Elite lateral motion penalty

## Running

### No RL
```bash
python run_no_rl.py
