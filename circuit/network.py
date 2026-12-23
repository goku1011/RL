import torch
import torch.nn as nn
from torch.distributions import Normal


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )

        self.mean = nn.Linear(64, action_dim)

        self.log_std = nn.Parameter(
            torch.zeros(action_dim)
        )

    def forward(self, state):
        features = self.network(state)
        mean = self.mean(features)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def get_action(self):
        return


class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, state):
        return self.network(state)