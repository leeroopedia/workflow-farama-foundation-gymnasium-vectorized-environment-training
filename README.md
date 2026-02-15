# Vectorized Environment Training with A2C

> Train an Advantage Actor-Critic (A2C) agent using Gymnasium's vectorized environments for faster, more stable reinforcement learning.

## Overview

### What is this?

This project trains an RL agent to solve the [LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) task by running multiple copies of the environment in parallel. Instead of learning from one environment at a time, the agent collects experience from many environments simultaneously, which reduces noise in gradient estimates and speeds up learning.

### Why use this?

Single-environment RL training is slow and produces high-variance gradient updates. By running 10+ environments in parallel:

- **Faster data collection** — gather transitions from all environments each step.
- **Lower gradient variance** — averaging over parallel trajectories stabilizes learning.
- **Domain randomization** — vary physics parameters across environments for more robust policies.

Without vectorized environments you would need to train for significantly longer or rely on experience replay buffers (which are not natural for on-policy algorithms like A2C).

### When to use this?

Use this workflow when:

- You are training an on-policy RL algorithm (A2C, PPO, etc.) and want to speed up training.
- You want to experiment with domain randomization across parallel environments.
- You need a reference implementation of A2C with GAE (Generalized Advantage Estimation).

**Example use cases:**

- Training a LunarLander agent with 10–50 parallel environments.
- Comparing synchronous vs. asynchronous vectorized environment performance.
- Building robust policies via domain randomization of gravity, wind, and turbulence.

---

## Quick Start

### Prerequisites

- Python 3.10+
- No GPU required (CPU is sufficient for LunarLander-v3)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-farama-foundation-gymnasium-vectorized-environment-training.git
cd workflow-farama-foundation-gymnasium-vectorized-environment-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with default settings (10 envs, 1000 updates, ~2 min on CPU)
python scripts/train.py

# Train with more environments and async mode
python scripts/train.py --num-envs 20 --async-envs

# Train with domain randomization
python scripts/train.py --randomize-domain --async-envs

# Evaluate a trained agent
python scripts/evaluate.py --episodes 10
```

---

## Project Structure

```
workflow-farama-foundation-gymnasium-vectorized-environment-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Training hyperparameters and environment config
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── actor_critic.py       # A2C agent: actor/critic networks, GAE losses
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Training loop: data collection + updates
│   ├── environments/
│   │   ├── __init__.py
│   │   └── vec_env.py            # Vectorized env creation + domain randomization
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading and CLI overrides
│       ├── visualization.py      # Training curve plots
│       └── persistence.py        # Model save/load
├── scripts/
│   ├── train.py                  # Main training entry point
│   └── evaluate.py               # Evaluate a trained model
└── tests/
    └── test_agent.py             # Unit tests for agent and environment creation
```

**Why this structure?** This follows standard ML training project conventions: `config/` for hyperparameters, `src/` with separate modules for models, training logic, environments, and utilities, `scripts/` for CLI entry points, and `tests/` for validation. Each module has a single responsibility, making it straightforward to swap components (e.g., replace A2C with PPO by only changing `src/models/`).

---

## Configuration

All settings live in `config/default.yaml`. CLI flags override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `environment.id` | Gymnasium environment ID | `LunarLander-v3` |
| `environment.num_envs` | Number of parallel environments | `10` |
| `environment.vectorization_mode` | `sync` or `async` | `sync` |
| `environment.randomize_domain` | Enable domain randomization | `false` |
| `training.n_updates` | Number of sampling + update phases | `1000` |
| `training.n_steps_per_update` | Steps per environment per phase | `128` |
| `agent.gamma` | Discount factor | `0.999` |
| `agent.gae_lambda` | GAE lambda (1=MC, 0=TD) | `0.95` |
| `agent.entropy_coef` | Entropy bonus weight | `0.01` |
| `agent.actor_lr` | Actor learning rate | `0.001` |
| `agent.critic_lr` | Critic learning rate | `0.005` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps:

1. **Vectorized Environment Creation** — Create `num_envs` parallel instances of LunarLander-v3 using `gym.make_vec` (identical envs) or `SyncVectorEnv`/`AsyncVectorEnv` (with domain randomization).

2. **Actor-Critic Network Definition** — Initialize separate actor and critic MLPs (two hidden layers of 32 units each). The critic estimates V(s); the actor outputs logits for a Categorical action distribution.

3. **Batched Data Collection** — For each update phase, collect `n_steps_per_update` transitions from all environments simultaneously. Vectorized environments auto-reset on episode completion.

4. **GAE Loss Computation & Update** — Compute Generalized Advantage Estimation by iterating backwards through collected timesteps. Update both networks with separate RMSprop optimizers.

5. **Visualization & Persistence** — Plot training curves (returns, losses, entropy) and save model weights for later evaluation.

### Advanced Options

```bash
# Use a custom config
python scripts/train.py --config config/my_experiment.yaml

# Override individual settings
python scripts/train.py --num-envs 50 --n-updates 2000 --seed 123

# Use GPU (if available)
python scripts/train.py --device cuda

# Evaluate with rendering (requires display)
python scripts/evaluate.py --render --episodes 5
```

### Domain Randomization

When `--randomize-domain` is set, each parallel environment samples different physics parameters (gravity, wind power, turbulence) from configurable distributions. This produces agents that generalize better across environment conditions.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Format with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Gymnasium Vector Environment API](https://gymnasium.farama.org/api/vector/)
- [Speed Up Training Guide](https://gymnasium.farama.org/introduction/speed_up_env/)
- [Original A2C Vector Env Tutorial](https://gymnasium.farama.org/tutorials/training_agents/A2C_vector_envs/) — the reference implementation this workflow is based on
- Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning" (ICML 2016)
- Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation" (ICLR 2016)

---

## License

MIT License
