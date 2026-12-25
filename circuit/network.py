import torch
import torch.nn as nn
from torch.distributions import Normal

from config import ACTION_LOW, ACTION_HIGH
ACTION_LOW = torch.tensor(ACTION_LOW)
ACTION_HIGH =torch.tensor(ACTION_HIGH)

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )

        self.mean = nn.Linear(128, action_dim)

        self.log_std = nn.Parameter(
            torch.zeros(action_dim)
        )

    def forward(self, state):
        features = self.network(state)
        mean = self.mean(features)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def get_action(self, state):
        distribution = self.forward(state)

        # Original Gaussian sample
        u = distribution.sample()

        # Squash into [-1, 1]
        y = torch.tanh(u)

        # Scale to environment action bounds
        actions = ACTION_LOW.to(y.device) + (
            (y + 1.0) / 2.0
        ) * (ACTION_HIGH - ACTION_LOW).to(y.device)

        # Joint Gaussian log probability
        log_probs = distribution.log_prob(u).sum(dim=-1)

        # Tanh correction
        tanh_correction = torch.log(
            1 - y.pow(2) + 1e-6
        ).sum(dim=-1)

        # Action scaling correction
        scale_correction = torch.log(
            (ACTION_HIGH - ACTION_LOW).to(y.device) / 2.0
        ).sum(dim=-1)

        log_probs = (
            log_probs
            - tanh_correction
            - scale_correction
        )

        return actions, log_probs, u


class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, state):
        return self.network(state)