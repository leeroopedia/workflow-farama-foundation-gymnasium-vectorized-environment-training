"""Training curve visualization utilities."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.training.trainer import TrainingMetrics

logger = logging.getLogger(__name__)


def plot_training_curves(
    metrics: TrainingMetrics,
    return_queue: list[float] | None = None,
    n_envs: int = 1,
    n_steps_per_update: int = 128,
    rolling_window: int = 20,
    save_path: str | None = None,
    randomize_domain: bool = False,
) -> None:
    """Generate a 2x2 training progress plot.

    Panels: episode returns (rolling average), entropy, critic loss, actor loss.

    Args:
        metrics: Training metrics from ``Trainer.train()``.
        return_queue: Episode return values from ``RecordEpisodeStatistics``.
        n_envs: Number of parallel environments (for x-axis scaling).
        n_steps_per_update: Steps per update (for title).
        rolling_window: Window size for moving averages.
        save_path: If provided, save the figure to this path.
        randomize_domain: Whether domain randomization was used (for title).
    """
    fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(12, 5))
    fig.suptitle(
        f"A2C Training on LunarLander-v3\n"
        f"(n_envs={n_envs}, n_steps_per_update={n_steps_per_update}, "
        f"randomize_domain={randomize_domain})"
    )

    # Episode returns
    axs[0][0].set_title("Episode Returns")
    if return_queue is not None and len(return_queue) >= rolling_window:
        returns_arr = np.array(return_queue).flatten()
        returns_ma = (
            np.convolve(returns_arr, np.ones(rolling_window), mode="valid")
            / rolling_window
        )
        axs[0][0].plot(
            np.arange(len(returns_ma)) / n_envs, returns_ma
        )
    axs[0][0].set_xlabel("Number of episodes")

    # Entropy
    axs[1][0].set_title("Entropy")
    if len(metrics.entropies) >= rolling_window:
        entropy_ma = (
            np.convolve(
                np.array(metrics.entropies), np.ones(rolling_window), mode="valid"
            )
            / rolling_window
        )
        axs[1][0].plot(entropy_ma)
    axs[1][0].set_xlabel("Number of updates")

    # Critic loss
    axs[0][1].set_title("Critic Loss")
    if len(metrics.critic_losses) >= rolling_window:
        critic_ma = (
            np.convolve(
                np.array(metrics.critic_losses).flatten(),
                np.ones(rolling_window),
                mode="valid",
            )
            / rolling_window
        )
        axs[0][1].plot(critic_ma)
    axs[0][1].set_xlabel("Number of updates")

    # Actor loss
    axs[1][1].set_title("Actor Loss")
    if len(metrics.actor_losses) >= rolling_window:
        actor_ma = (
            np.convolve(
                np.array(metrics.actor_losses).flatten(),
                np.ones(rolling_window),
                mode="valid",
            )
            / rolling_window
        )
        axs[1][1].plot(actor_ma)
    axs[1][1].set_xlabel("Number of updates")

    plt.tight_layout()

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        logger.info("Saved training plots to %s", path)

    plt.close(fig)
