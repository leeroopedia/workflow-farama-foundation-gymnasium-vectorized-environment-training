"""
Training loop for the A2C agent with vectorized environments.

Handles batched data collection, loss computation via GAE, and parameter
updates over a configurable number of sampling phases.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch
import gymnasium as gym
from tqdm import tqdm

from src.models.actor_critic import A2CAgent

logger = logging.getLogger(__name__)


@dataclass
class TrainingMetrics:
    """Accumulated metrics from training."""

    critic_losses: list[float] = field(default_factory=list)
    actor_losses: list[float] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)


class Trainer:
    """Orchestrates the A2C training loop over vectorized environments.

    Args:
        agent: The A2C agent to train.
        envs: Vectorized Gymnasium environments.
        n_updates: Total number of sampling + update phases.
        n_steps_per_update: Steps collected per environment per phase.
        gamma: Discount factor.
        gae_lambda: GAE lambda parameter.
        ent_coef: Entropy bonus coefficient.
        device: Torch device.
        seed: Random seed for the initial environment reset.
    """

    def __init__(
        self,
        agent: A2CAgent,
        envs: gym.vector.VectorEnv,
        n_updates: int = 1000,
        n_steps_per_update: int = 128,
        gamma: float = 0.999,
        gae_lambda: float = 0.95,
        ent_coef: float = 0.01,
        device: torch.device = torch.device("cpu"),
        seed: int = 42,
    ) -> None:
        self.agent = agent
        self.envs = envs
        self.n_updates = n_updates
        self.n_steps_per_update = n_steps_per_update
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ent_coef = ent_coef
        self.device = device
        self.seed = seed
        self.n_envs = envs.num_envs

    def train(self) -> TrainingMetrics:
        """Run the full training loop.

        Returns:
            A ``TrainingMetrics`` instance with per-update losses and entropies.
        """
        envs_wrapper = gym.wrappers.vector.RecordEpisodeStatistics(
            self.envs, buffer_length=self.n_envs * self.n_updates
        )
        self.envs_wrapper = envs_wrapper

        metrics = TrainingMetrics()
        states, info = envs_wrapper.reset(seed=self.seed)

        logger.info(
            "Starting training: %d updates, %d steps/update, %d envs",
            self.n_updates,
            self.n_steps_per_update,
            self.n_envs,
        )

        for update in tqdm(range(self.n_updates), desc="Training"):
            ep_value_preds = torch.zeros(
                self.n_steps_per_update, self.n_envs, device=self.device
            )
            ep_rewards = torch.zeros(
                self.n_steps_per_update, self.n_envs, device=self.device
            )
            ep_action_log_probs = torch.zeros(
                self.n_steps_per_update, self.n_envs, device=self.device
            )
            ep_entropies = torch.zeros(
                self.n_steps_per_update, self.n_envs, device=self.device
            )
            masks = torch.zeros(
                self.n_steps_per_update, self.n_envs, device=self.device
            )

            # Collect transitions from all environments
            for step in range(self.n_steps_per_update):
                actions, action_log_probs, state_value_preds, entropy = (
                    self.agent.select_action(states)
                )

                states, rewards, terminated, truncated, infos = envs_wrapper.step(
                    actions.cpu().numpy()
                )

                ep_value_preds[step] = torch.squeeze(state_value_preds)
                ep_rewards[step] = torch.tensor(rewards, device=self.device)
                ep_action_log_probs[step] = action_log_probs
                ep_entropies[step] = entropy
                masks[step] = torch.tensor(
                    [not term for term in terminated], device=self.device
                )

            # Compute losses and update
            critic_loss, actor_loss = self.agent.get_losses(
                ep_rewards,
                ep_action_log_probs,
                ep_value_preds,
                ep_entropies,
                masks,
                self.gamma,
                self.gae_lambda,
                self.ent_coef,
            )
            self.agent.update_parameters(critic_loss, actor_loss)

            metrics.critic_losses.append(critic_loss.detach().cpu().item())
            metrics.actor_losses.append(actor_loss.detach().cpu().item())
            metrics.entropies.append(ep_entropies.detach().mean().cpu().item())

        logger.info("Training complete.")
        return metrics
