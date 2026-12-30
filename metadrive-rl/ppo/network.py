import torch
import torch.nn as nn
from torch.distributions import Normal
import torch.nn.functional as F


class ImpalaResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = x
        x = self.conv2(F.relu(self.conv1(F.relu(x))))
        return x + residual
    

class ImpalaCNN(nn.Module):
    def __init__(self,
                 input_channels=3,
                 feature_dim=512,
                 channels=(32,64,64)):
        super().__init__()
        layers = []
        in_channels = input_channels

        for out_channels in channels:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1,))
            layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1,))
            layers.append(ImpalaResidualBlock(out_channels))
            layers.append(ImpalaResidualBlock(out_channels))
            in_channels = out_channels

        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1], feature_dim),
            nn.ReLU()
        )
        self.feature_dim = feature_dim
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(
                    module.weight,
                    gain=2 ** 0.5
                )
                nn.init.zeros_(module.bias)

            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(
                    module.weight,
                    gain=2 ** 0.5
                )
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if observations.ndim != 4:
            raise ValueError("Expected batched images")

        if observations.shape[-1] in (1, 3, 4):
            observations = observations.permute(0, 3, 1, 2)

        if observations.dtype == torch.uint8:
            observations = observations.float() / 255.0
        else:
            observations = observations.float()

        x = self.encoder(x)
        x = F.relu(x)
        x = self.pool(x)
        features = self.projection(x)
        return features
    

class ActorHead(nn.Module):
    def __init__(
        self,
        feature_dim=512,
        hidden_dim=256,
        action_dim=3,
        action_low=(-1.0, 0.0, 0.0),
        action_high=(1.0, 1.0, 1.0),
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

        self.log_std = nn.Parameter(
            torch.zeros(1, action_dim)
        )

        self.register_buffer(
            "action_scale",
            torch.tensor(
                [(h - l) / 2 for l, h in
                 zip(action_low, action_high)],
                dtype=torch.float32,
            )
        )

        self.register_buffer(
            "action_bias",
            torch.tensor(
                [(h + l) / 2 for l, h in
                 zip(action_low, action_high)],
                dtype=torch.float32,
            )
        )

        nn.init.orthogonal_(
            self.mean_layer.weight,
            gain=0.01
        )
        nn.init.zeros_(self.mean_layer.bias)

    def forward(self, features):

        mean = self.network(features)

        log_std = self.log_std.clamp(-5.0, 2.0)
        log_std = log_std.expand_as(mean)

        std = torch.exp(log_std)

        return Normal(mean, std)

    def get_action(self, features, deterministic=False):

        dist = self.forward(features)

        if deterministic:
            pre_tanh = dist.mean
        else:
            pre_tanh = dist.sample()

        squashed = torch.tanh(pre_tanh)

        action = (
            squashed * self.action_scale
            + self.action_bias
        )

        log_prob = self._squashed_log_prob(
            dist, pre_tanh
        )

        return action, log_prob

    def _squashed_log_prob(self, dist, pre_tanh):

        log_prob = dist.log_prob(pre_tanh)

        log_prob -= torch.log(
            1.0 - torch.tanh(pre_tanh).pow(2) + 1e-6
        )

        log_prob -= torch.log(
            self.action_scale + 1e-6
        )

        return log_prob.sum(dim=-1)

    def evaluate_actions(self, features, actions):

        dist = self.forward(features)

        normalized_actions = (
            actions - self.action_bias
        ) / self.action_scale

        normalized_actions = normalized_actions.clamp(
            -1.0 + 1e-6,
            1.0 - 1e-6,
        )

        pre_tanh = torch.atanh(normalized_actions)

        log_prob = self._squashed_log_prob(
            dist, pre_tanh
        )

        entropy = dist.entropy().sum(dim=-1)

        return log_prob, entropy


class CriticHead(nn.Module):
    def __init__(
        self,
        feature_dim=512,
        hidden_dim=256,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, 1),
        )

        nn.init.orthogonal_(
            self.network[-1].weight,
            gain=1.0
        )
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        return self.network(features).squeeze(-1)
    

class ImpalaActorCritic(nn.Module):
    def __init__(
        self,
        input_channels=3,
        feature_dim=512,
        hidden_dim=256,
        action_dim=3,
    ):
        super().__init__()

        self.cnn = ImpalaCNN(
            input_channels=input_channels,
            feature_dim=feature_dim,
        )

        self.actor = ActorHead(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
        )

        self.critic = CriticHead(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
        )

    def get_features(self, observations):
        return self.cnn(observations)

    def get_value(self, observations):
        features = self.get_features(observations)
        return self.critic(features)

    def get_action_and_value(
        self,
        observations,
        actions=None,
        deterministic=False,
    ):

        features = self.get_features(observations)

        dist = self.actor(features)

        if actions is None:

            action, log_prob = self.actor.get_action(
                features,
                deterministic=deterministic,
            )

            entropy = dist.entropy().sum(dim=-1)

        else:

            action = actions

            log_prob, entropy = (
                self.actor.evaluate_actions(
                    features,
                    actions,
                )
            )

        value = self.critic(features)

        return action, log_prob, entropy, value