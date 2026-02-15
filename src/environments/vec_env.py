"""
Vectorized environment creation with optional domain randomization.

Supports three modes:
- ``gym.make_vec`` for identical parallel environments (simplest).
- ``SyncVectorEnv`` for serial execution with per-env configuration.
- ``AsyncVectorEnv`` for true multiprocess parallelism.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import gymnasium as gym

logger = logging.getLogger(__name__)


def _make_domain_randomized_env(
    env_id: str,
    max_episode_steps: int,
    dr_cfg: dict[str, Any],
) -> gym.Env:
    """Create a single environment with randomized physics parameters.

    Args:
        env_id: Gymnasium environment ID.
        max_episode_steps: Maximum steps per episode.
        dr_cfg: Domain randomization configuration dict containing
            mean, std, min, max for gravity, wind_power, turbulence_power.

    Returns:
        A Gymnasium environment with randomized parameters.
    """
    gravity = float(np.clip(
        np.random.normal(loc=dr_cfg["gravity_mean"], scale=dr_cfg["gravity_std"]),
        a_min=dr_cfg["gravity_min"],
        a_max=dr_cfg["gravity_max"],
    ))
    enable_wind = bool(np.random.choice([True, False]))
    wind_power = float(np.clip(
        np.random.normal(loc=dr_cfg["wind_power_mean"], scale=dr_cfg["wind_power_std"]),
        a_min=dr_cfg["wind_power_min"],
        a_max=dr_cfg["wind_power_max"],
    ))
    turbulence_power = float(np.clip(
        np.random.normal(
            loc=dr_cfg["turbulence_power_mean"], scale=dr_cfg["turbulence_power_std"]
        ),
        a_min=dr_cfg["turbulence_power_min"],
        a_max=dr_cfg["turbulence_power_max"],
    ))

    return gym.make(
        env_id,
        gravity=gravity,
        enable_wind=enable_wind,
        wind_power=wind_power,
        turbulence_power=turbulence_power,
        max_episode_steps=max_episode_steps,
    )


def create_vectorized_envs(
    env_id: str = "LunarLander-v3",
    num_envs: int = 10,
    max_episode_steps: int = 600,
    vectorization_mode: str = "sync",
    randomize_domain: bool = False,
    dr_cfg: dict[str, Any] | None = None,
) -> gym.vector.VectorEnv:
    """Create a batch of parallel Gymnasium environments.

    Args:
        env_id: Gymnasium environment identifier.
        num_envs: Number of parallel environment instances.
        max_episode_steps: Maximum steps per episode before truncation.
        vectorization_mode: ``"sync"`` or ``"async"``.
        randomize_domain: Whether to apply domain randomization.
        dr_cfg: Domain randomization config (required if ``randomize_domain``).

    Returns:
        A ``VectorEnv`` ready for batched interaction.
    """
    if randomize_domain:
        if dr_cfg is None:
            raise ValueError("dr_cfg is required when randomize_domain is True")

        env_fns = [
            lambda: _make_domain_randomized_env(env_id, max_episode_steps, dr_cfg)
            for _ in range(num_envs)
        ]

        if vectorization_mode == "async":
            logger.info(
                "Creating AsyncVectorEnv with %d domain-randomized environments",
                num_envs,
            )
            envs = gym.vector.AsyncVectorEnv(env_fns)
        else:
            logger.info(
                "Creating SyncVectorEnv with %d domain-randomized environments",
                num_envs,
            )
            envs = gym.vector.SyncVectorEnv(env_fns)
    else:
        logger.info(
            "Creating %d identical '%s' environments via make_vec (mode=%s)",
            num_envs,
            env_id,
            vectorization_mode,
        )
        envs = gym.make_vec(
            env_id,
            num_envs=num_envs,
            vectorization_mode=vectorization_mode,
            max_episode_steps=max_episode_steps,
        )

    return envs
