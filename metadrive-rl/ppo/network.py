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