import torch
from torch import nn


class DnCNN(nn.Module):
    """DnCNN-style residual noise estimator for RGB images in [0, 1]."""
    def __init__(self, channels=3, depth=17, features=64):
        super().__init__()
        if depth < 3:
            raise ValueError("depth minimal 3")
        layers = [nn.Conv2d(channels, features, 3, padding=1, bias=False), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [
                nn.Conv2d(features, features, 3, padding=1, bias=False),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv2d(features, channels, 3, padding=1, bias=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)  # estimated noise residual

    def denoise(self, x):
        return torch.clamp(x - self.forward(x), 0.0, 1.0)
