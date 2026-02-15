#!/usr/bin/env python3
"""
Train an A2C agent with vectorized Gymnasium environments.

Usage:
    python scripts/train.py
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --num-envs 20 --n-updates 500 --async-envs
    python scripts/train.py --randomize-domain --async-envs
    python scripts/train.py --help
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.vec_env import create_vectorized_envs
from src.models.actor_critic import A2CAgent
from src.training.trainer import Trainer
from src.utils.config import build_arg_parser, load_config, apply_overrides
from src.utils.persistence import save_model
from src.utils.visualization import plot_training_curves

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    # Load and merge configuration
    config = load_config(args.config)
    config = apply_overrides(config, args)

    env_cfg = config["environment"]
    train_cfg = config["training"]
    agent_cfg = config["agent"]
    model_cfg = config["model"]
    vis_cfg = config["visualization"]

    device = torch.device(config["device"])
    logger.info("Using device: %s", device)

    # Step 1: Create vectorized environments
    logger.info("Creating vectorized environments...")
    dr_cfg = config.get("domain_randomization") if env_cfg["randomize_domain"] else None
    envs = create_vectorized_envs(
        env_id=env_cfg["id"],
        num_envs=env_cfg["num_envs"],
        max_episode_steps=env_cfg["max_episode_steps"],
        vectorization_mode=env_cfg["vectorization_mode"],
        randomize_domain=env_cfg["randomize_domain"],
        dr_cfg=dr_cfg,
    )

    obs_dim = envs.single_observation_space.shape[0]
    n_actions = envs.single_action_space.n
    logger.info("Observation dim: %d, Action count: %d", obs_dim, n_actions)

    # Step 2: Initialize the A2C agent
    agent = A2CAgent(
        n_features=obs_dim,
        n_actions=n_actions,
        device=device,
        critic_lr=agent_cfg["critic_lr"],
        actor_lr=agent_cfg["actor_lr"],
        n_envs=env_cfg["num_envs"],
        hidden_dim=agent_cfg["hidden_dim"],
    )

    # Step 3–4: Train (data collection + GAE updates)
    trainer = Trainer(
        agent=agent,
        envs=envs,
        n_updates=train_cfg["n_updates"],
        n_steps_per_update=train_cfg["n_steps_per_update"],
        gamma=agent_cfg["gamma"],
        gae_lambda=agent_cfg["gae_lambda"],
        ent_coef=agent_cfg["entropy_coef"],
        device=device,
        seed=train_cfg["seed"],
    )
    metrics = trainer.train()

    # Step 5: Visualization and model persistence
    return_queue = list(trainer.envs_wrapper.return_queue)
    plot_training_curves(
        metrics=metrics,
        return_queue=return_queue,
        n_envs=env_cfg["num_envs"],
        n_steps_per_update=train_cfg["n_steps_per_update"],
        rolling_window=vis_cfg["rolling_window"],
        save_path=vis_cfg["plot_path"],
        randomize_domain=env_cfg["randomize_domain"],
    )

    if model_cfg["save_weights"]:
        save_model(
            agent=agent,
            weights_dir=model_cfg["weights_dir"],
            actor_filename=model_cfg["actor_filename"],
            critic_filename=model_cfg["critic_filename"],
        )

    envs.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
