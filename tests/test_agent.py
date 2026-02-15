"""Basic tests for the A2C agent and environment creation."""

from __future__ import annotations

import torch
import numpy as np
import gymnasium as gym

from src.models.actor_critic import A2CAgent
from src.environments.vec_env import create_vectorized_envs


def test_agent_forward_shapes() -> None:
    """Verify that the agent produces correct output shapes."""
    n_features = 8
    n_actions = 4
    n_envs = 3
    device = torch.device("cpu")

    agent = A2CAgent(
        n_features=n_features,
        n_actions=n_actions,
        device=device,
        n_envs=n_envs,
    )

    obs = torch.randn(n_envs, n_features)
    values, logits = agent.forward(obs)

    assert values.shape == (n_envs, 1)
    assert logits.shape == (n_envs, n_actions)


def test_agent_select_action() -> None:
    """Verify that select_action returns tensors of the right shape."""
    n_features = 8
    n_actions = 4
    n_envs = 2
    device = torch.device("cpu")

    agent = A2CAgent(
        n_features=n_features,
        n_actions=n_actions,
        device=device,
        n_envs=n_envs,
    )

    obs = np.random.randn(n_envs, n_features).astype(np.float32)
    actions, log_probs, values, entropy = agent.select_action(obs)

    assert actions.shape == (n_envs,)
    assert log_probs.shape == (n_envs,)
    assert entropy.shape == (n_envs,)


def test_create_vectorized_envs() -> None:
    """Verify that vectorized env creation works with default settings."""
    envs = create_vectorized_envs(
        env_id="CartPole-v1",
        num_envs=2,
        max_episode_steps=200,
        vectorization_mode="sync",
    )

    assert envs.num_envs == 2
    obs, info = envs.reset()
    assert obs.shape[0] == 2
    envs.close()
