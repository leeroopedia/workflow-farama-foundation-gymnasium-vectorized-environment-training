#!/usr/bin/env python3
"""
Evaluate a trained A2C agent by running showcase episodes.

Usage:
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --episodes 5 --render
    python scripts/evaluate.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.actor_critic import A2CAgent
from src.utils.config import load_config
from src.utils.persistence import load_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained A2C agent on LunarLander-v3.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of evaluation episodes (default: 3)",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render the environment (requires a display)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    env_cfg = config["environment"]
    agent_cfg = config["agent"]
    model_cfg = config["model"]

    device = torch.device(config["device"])

    # Create a single evaluation environment
    render_mode = "human" if args.render else None
    env = gym.make(
        env_cfg["id"],
        render_mode=render_mode,
        max_episode_steps=env_cfg["max_episode_steps"],
    )

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    # Build the agent and load weights
    agent = A2CAgent(
        n_features=obs_dim,
        n_actions=n_actions,
        device=device,
        critic_lr=agent_cfg["critic_lr"],
        actor_lr=agent_cfg["actor_lr"],
        n_envs=1,
        hidden_dim=agent_cfg["hidden_dim"],
    )
    agent = load_model(
        agent=agent,
        weights_dir=model_cfg["weights_dir"],
        actor_filename=model_cfg["actor_filename"],
        critic_filename=model_cfg["critic_filename"],
    )

    # Run evaluation episodes
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []

    for ep in range(args.episodes):
        state, info = env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            with torch.no_grad():
                action, _, _, _ = agent.select_action(
                    np.array(state)[None, :]
                )
            state, reward, terminated, truncated, info = env.step(action.item())
            total_reward += reward
            steps += 1
            done = terminated or truncated

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        logger.info(
            "Episode %d: reward=%.2f, length=%d", ep + 1, total_reward, steps
        )

    env.close()

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)
    logger.info(
        "Evaluation over %d episodes: mean_reward=%.2f (±%.2f), mean_length=%.1f",
        args.episodes,
        mean_reward,
        std_reward,
        mean_length,
    )


if __name__ == "__main__":
    main()
