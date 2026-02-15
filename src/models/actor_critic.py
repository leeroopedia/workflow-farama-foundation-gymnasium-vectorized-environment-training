"""
Advantage Actor-Critic (A2C) agent with separate actor and critic networks.

The actor outputs action logits for a Categorical distribution over discrete
actions. The critic estimates the state-value function V(s). Both networks
process batched inputs where the batch dimension equals the number of parallel
environments.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import optim


class A2CAgent(nn.Module):
    """Synchronous Advantage Actor-Critic agent.

    Args:
        n_features: Dimensionality of the observation space.
        n_actions: Number of discrete actions.
        device: Torch device for computation.
        critic_lr: Learning rate for the critic network.
        actor_lr: Learning rate for the actor network.
        n_envs: Number of parallel environments.
        hidden_dim: Width of hidden layers in both networks.
    """

    def __init__(
        self,
        n_features: int,
        n_actions: int,
        device: torch.device,
        critic_lr: float = 0.005,
        actor_lr: float = 0.001,
        n_envs: int = 1,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.device = device
        self.n_envs = n_envs

        self.critic = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        ).to(self.device)

        self.actor = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        ).to(self.device)

        self.critic_optim = optim.RMSprop(self.critic.parameters(), lr=critic_lr)
        self.actor_optim = optim.RMSprop(self.actor.parameters(), lr=actor_lr)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through both networks.

        Args:
            x: Batched observations of shape ``[n_envs, n_features]``.

        Returns:
            Tuple of (state_values, action_logits) with shapes
            ``[n_envs, 1]`` and ``[n_envs, n_actions]``.
        """
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            x = x.to(self.device)
        state_values = self.critic(x)
        action_logits = self.actor(x)
        return state_values, action_logits

    def select_action(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions from the policy and return associated quantities.

        Args:
            x: Batched observations of shape ``[n_envs, n_features]``.

        Returns:
            Tuple of (actions, log_probs, state_values, entropy).
        """
        state_values, action_logits = self.forward(x)
        action_dist = torch.distributions.Categorical(logits=action_logits)
        actions = action_dist.sample()
        log_probs = action_dist.log_prob(actions)
        entropy = action_dist.entropy()
        return actions, log_probs, state_values, entropy

    def get_losses(
        self,
        rewards: torch.Tensor,
        action_log_probs: torch.Tensor,
        value_preds: torch.Tensor,
        entropy: torch.Tensor,
        masks: torch.Tensor,
        gamma: float,
        lam: float,
        ent_coef: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute actor and critic losses using Generalized Advantage Estimation.

        Args:
            rewards: Shape ``[T, n_envs]``.
            action_log_probs: Shape ``[T, n_envs]``.
            value_preds: Shape ``[T, n_envs]``.
            entropy: Shape ``[T, n_envs]``.
            masks: Shape ``[T, n_envs]``. 1 if episode ongoing, 0 if terminated.
            gamma: Discount factor.
            lam: GAE lambda (1 = Monte Carlo, 0 = TD(0)).
            ent_coef: Entropy bonus coefficient.

        Returns:
            Tuple of (critic_loss, actor_loss).
        """
        T = len(rewards)
        advantages = torch.zeros(T, self.n_envs, device=self.device)

        gae = 0.0
        for t in reversed(range(T - 1)):
            td_error = (
                rewards[t] + gamma * masks[t] * value_preds[t + 1] - value_preds[t]
            )
            gae = td_error + gamma * lam * masks[t] * gae
            advantages[t] = gae

        critic_loss = advantages.pow(2).mean()
        actor_loss = (
            -(advantages.detach() * action_log_probs).mean()
            - ent_coef * entropy.mean()
        )
        return critic_loss, actor_loss

    def update_parameters(
        self, critic_loss: torch.Tensor, actor_loss: torch.Tensor
    ) -> None:
        """Run one gradient step on both networks.

        Args:
            critic_loss: Scalar critic loss.
            actor_loss: Scalar actor loss.
        """
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()
