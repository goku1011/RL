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
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1,),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1,),
                ImpalaResidualBlock(out_channels),
                ImpalaResidualBlock(out_channels)
            ])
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
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(
                    module.weight,
                    gain=2 ** 0.5,
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        if observations.ndim != 4:
            raise ValueError(
                f"Expected [B,C,H,W] or [B,H,W,C], "
                f"got {observations.shape}"
            )

        if observations.shape[-1] in (1, 3, 4):
            observations = observations.permute(0, 3, 1, 2)

        if observations.dtype == torch.uint8:
            observations = observations.float() / 255.0
        else:
            observations = observations.float()

        x = self.encoder(observations)
        x = F.relu(x)
        x = self.pool(x)
        return self.projection(x)
    

class VehicleStateEncoder(nn.Module):
    def __init__(
        self,
        state_dim,
        feature_dim=64,
        hidden_dim=128,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, feature_dim),
            nn.ReLU(),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(
                    module.weight,
                    gain=2 ** 0.5,
                )
                nn.init.zeros_(module.bias)

    def forward(self, state):
        return self.network(state.float())


class RecurrentEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=256,
        recurrent_type="gru",
        num_layers=1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.recurrent_type = recurrent_type.lower()

        if self.recurrent_type == "gru":
            self.rnn = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
            )

        elif self.recurrent_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
            )

        else:
            raise ValueError(
                "recurrent_type must be 'gru' or 'lstm'"
            )

        self.output_dim = hidden_dim

        for name, param in self.rnn.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "weight_ih" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def initial_state(self, batch_size, device):

        h = torch.zeros(
            self.num_layers,
            batch_size,
            self.hidden_dim,
            device=device,
        )

        if self.recurrent_type == "lstm":
            c = torch.zeros_like(h)
            return (h, c)

        return h

    def forward(
        self,
        x,
        hidden_state=None,
        episode_starts=None,
    ):

        if x.ndim == 2:
            x = x.unsqueeze(1)

        batch_size = x.shape[0]
        sequence_length = x.shape[1]

        if hidden_state is None:
            hidden_state = self.initial_state(
                batch_size,
                x.device,
            )

        if episode_starts is None:
            output, hidden_state = self.rnn(
                x,
                hidden_state,
            )
            return output, hidden_state

        outputs = []

        for t in range(sequence_length):

            reset = episode_starts[:, t].bool()

            if self.recurrent_type == "gru":
                hidden_state = hidden_state * (
                    ~reset
                ).float().view(1, batch_size, 1)

            else:
                h, c = hidden_state

                mask = (~reset).float().view(
                    1, batch_size, 1
                )

                hidden_state = (
                    h * mask,
                    c * mask,
                )

            out, hidden_state = self.rnn(
                x[:, t:t + 1],
                hidden_state,
            )

            outputs.append(out)

        output = torch.cat(outputs, dim=1)

        return output, hidden_state


class ActorHead(nn.Module):
    def __init__(
        self,
        feature_dim=256,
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

        action_low = torch.tensor(action_low, dtype=torch.float32)
        action_high = torch.tensor(action_high, dtype=torch.float32)

        assert len(action_low) == action_dim
        assert len(action_high) == action_dim
        assert torch.all(action_high > action_low)

        self.register_buffer(
            "action_scale",
            (action_high - action_low) / 2,
        )

        self.register_buffer(
            "action_bias",
            (action_high + action_low) / 2,
        )

        nn.init.orthogonal_(
            self.network[-1].weight,
            gain=0.01,
        )
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):

        mean = self.network(features)

        log_std = self.log_std.clamp(-5.0, 2.0)
        log_std = log_std.expand_as(mean)

        std = torch.exp(log_std)

        return Normal(mean, std)

    def _squashed_log_prob(self, dist, pre_tanh):

        log_prob = dist.log_prob(pre_tanh)

        log_prob -= torch.log(
            1.0 - torch.tanh(pre_tanh).pow(2) + 1e-6
        )

        log_prob -= torch.log(
            self.action_scale + 1e-6
        )

        return log_prob.sum(dim=-1)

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
        feature_dim=256,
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
        state_dim=10,
        feature_dim=512,
        state_feature_dim=64,
        recurrent_hidden_dim=256,
        hidden_dim=256,
        action_dim=3,
        action_low=(-1.0, 0.0, 0.0),
        action_high=(1.0, 1.0, 1.0),
        recurrent_type="gru",
        num_layers=1,
    ):
        super().__init__()

        self.cnn = ImpalaCNN(
            input_channels=input_channels,
            feature_dim=feature_dim,
        )

        self.state_encoder = VehicleStateEncoder(
            state_dim=state_dim,
            feature_dim=state_feature_dim,
        )

        fusion_dim = feature_dim + state_feature_dim

        self.recurrent = RecurrentEncoder(
            input_dim=fusion_dim,
            hidden_dim=recurrent_hidden_dim,
            recurrent_type=recurrent_type,
            num_layers=num_layers,
        )

        self.actor = ActorHead(
            feature_dim=recurrent_hidden_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            action_low=action_low,
            action_high=action_high,
        )

        self.critic = CriticHead(
            feature_dim=recurrent_hidden_dim,
            hidden_dim=hidden_dim,
        )

    def initial_state(self, batch_size, device):
        return self.recurrent.initial_state(
            batch_size,
            device,
        )

    def get_features(self, observations, car_state):

        # Support both [B,C,H,W] and [B,T,C,H,W].
        if observations.ndim == 5:

            batch_size, seq_len = observations.shape[:2]

            observations = observations.reshape(
                batch_size * seq_len,
                *observations.shape[2:],
            )

            visual_features = self.cnn(observations)

            visual_features = visual_features.reshape(
                batch_size,
                seq_len,
                -1,
            )

        else:
            visual_features = self.cnn(observations)

        state_features = self.state_encoder(car_state)

        # Handle single observations.
        if visual_features.ndim == 2:
            combined = torch.cat(
                [visual_features, state_features],
                dim=-1,
            )

        else:
            combined = torch.cat(
                [visual_features, state_features],
                dim=-1,
            )

        return combined

    def forward(
        self,
        observations,
        car_state,
        hidden_state=None,
        episode_starts=None,
        actions=None,
        deterministic=False,
    ):

        # CNN + state encoder
        features = self.get_features(
            observations,
            car_state,
        )

        # GRU / LSTM
        recurrent_features, next_hidden_state = (
            self.recurrent(
                features,
                hidden_state,
                episode_starts,
            )
        )

        # Actor and critic
        dist = self.actor(recurrent_features)

        if actions is None:

            action, log_prob = self.actor.get_action(
                recurrent_features,
                deterministic=deterministic,
            )

            entropy = dist.entropy().sum(dim=-1)

        else:

            action = actions

            log_prob, entropy = (
                self.actor.evaluate_actions(
                    recurrent_features,
                    actions,
                )
            )

        value = self.critic(recurrent_features)

        return (
            action,
            log_prob,
            entropy,
            value,
            next_hidden_state,
        )

    def get_value(
        self,
        observations,
        car_state,
        hidden_state=None,
        episode_starts=None,
    ):

        features = self.get_features(
            observations,
            car_state,
        )

        recurrent_features, next_hidden_state = (
            self.recurrent(
                features,
                hidden_state,
                episode_starts,
            )
        )

        value = self.critic(recurrent_features)

        return value, next_hidden_state
