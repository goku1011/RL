import torch
import torch.nn as nn
from torch.distributions import Categorical

class ActorCritic(nn.Module):
    def __init__(self, action_dim, in_channels=5):
        super().__init__()
        
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten()
        )

        combined_dim = 64 * 4 * 4 + 4

        self.shared = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )

        self.actor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, state, coordinates):
        cnn_features = self.cnn(state)

        coordinates = torch.as_tensor(
            coordinates,
            dtype=torch.float32,
            device=cnn_features.device
        )

        if coordinates.ndim == 1:
            coordinates = coordinates.unsqueeze(0)

        if coordinates.shape[0] == 1:
            coordinates = coordinates.expand(
                cnn_features.shape[0], -1
            )

        combined = torch.cat(
            [cnn_features, coordinates],
            dim=1
        )
        shared = self.shared(combined)

        logits = self.actor(shared)
        value = self.critic(shared)

        return logits, value

    def get_action(self, state, coordinates):
        logits, value = self.forward(state, coordinates)

        distribution = Categorical(logits=logits)
        action = distribution.sample()
        log_prob = distribution.log_prob(action)

        return action, log_prob, value

    def evaluate(self, state, coordinates, actions):

        logits, values = self.forward(state, coordinates)

        distribution = Categorical(logits=logits)

        log_probs = distribution.log_prob(actions)

        entropy = distribution.entropy()

        return log_probs, values.squeeze(-1), entropy