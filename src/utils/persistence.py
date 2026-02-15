"""Model save/load utilities."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from src.models.actor_critic import A2CAgent

logger = logging.getLogger(__name__)


def save_model(agent: A2CAgent, weights_dir: str, actor_filename: str, critic_filename: str) -> None:
    """Save actor and critic network weights to disk.

    Args:
        agent: Trained A2C agent.
        weights_dir: Directory to write weight files.
        actor_filename: Filename for actor weights.
        critic_filename: Filename for critic weights.
    """
    path = Path(weights_dir)
    path.mkdir(parents=True, exist_ok=True)

    actor_path = path / actor_filename
    critic_path = path / critic_filename

    torch.save(agent.actor.state_dict(), actor_path)
    torch.save(agent.critic.state_dict(), critic_path)

    logger.info("Saved actor weights to %s", actor_path)
    logger.info("Saved critic weights to %s", critic_path)


def load_model(
    agent: A2CAgent,
    weights_dir: str,
    actor_filename: str,
    critic_filename: str,
) -> A2CAgent:
    """Load actor and critic weights from disk into an existing agent.

    Args:
        agent: An A2C agent (weights will be overwritten).
        weights_dir: Directory containing weight files.
        actor_filename: Filename for actor weights.
        critic_filename: Filename for critic weights.

    Returns:
        The agent with loaded weights, set to eval mode.
    """
    path = Path(weights_dir)

    actor_path = path / actor_filename
    critic_path = path / critic_filename

    agent.actor.load_state_dict(torch.load(actor_path, weights_only=True))
    agent.critic.load_state_dict(torch.load(critic_path, weights_only=True))
    agent.actor.eval()
    agent.critic.eval()

    logger.info("Loaded model weights from %s", path)
    return agent
