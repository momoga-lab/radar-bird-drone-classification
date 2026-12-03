"""Spectrogram-only CNN for structure comparisons."""

import torch
from torch import nn


KERNELS = {"3x3": (3, 3), "5x3": (5, 3), "3x5": (3, 5)}
TIME_STRIDES = {"10": (2, 2), "20": (2, 1), "40": (1, 1)}
POOLINGS = ("avg", "max", "avgmax")
# 每项为各卷积层的输出通道数和步长（频率、时间）。三层版是上一轮选定的参照。
DEPTH_LAYOUTS = {
    "2": ((19, (4, 2)), (32, (4, 4))),
    "3": ((8, (4, 2)), (16, (2, 2)), (32, (2, 2))),
    "4": ((8, (4, 2)), (12, (2, 2)), (12, (2, 2)), (32, (1, 1))),
}


class EqualAverageMaxPool(nn.Module):
    """Average the global mean and maximum for each channel."""

    def forward(self, features):
        average = nn.functional.adaptive_avg_pool2d(features, 1)
        maximum = nn.functional.adaptive_max_pool2d(features, 1)
        return (average + maximum) * 0.5


def conv_block(in_channels, out_channels, kernel, stride):
    # 频率、时间方向分别填充一半核宽。由于核长为奇数，三种配置输出尺寸相同。
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                  padding=tuple(size // 2 for size in kernel), bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class BasicCNN(nn.Module):
    """Classify a [batch, 1, 512, 80] dB spectrogram without auxiliary features."""

    def __init__(self, kernel, time_strides=(2, 2), pooling="avg", depth=3):
        super().__init__()
        layout = list(DEPTH_LAYOUTS[str(depth)])
        if depth == 3:
            layout[1:] = [(16, (2, time_strides[0])), (32, (2, time_strides[1]))]
        elif time_strides != (2, 2):
            raise ValueError("Custom time strides apply to the three-layer layout only.")
        # 先构造所有规格固定的层。相同训练种子下，首层的核宽不会改变后续层的随机初值。
        self.body = nn.Sequential(
            *(conv_block(a[0], b[0], (3, 3), b[1]) for a, b in zip(layout[:-1], layout[1:])),
        )
        if pooling == "avg":
            self.pool = nn.AdaptiveAvgPool2d(1)
        elif pooling == "max":
            self.pool = nn.AdaptiveMaxPool2d(1)
        elif pooling == "avgmax":
            self.pool = EqualAverageMaxPool()
        else:
            raise ValueError(f"Unsupported pooling: {pooling}")
        self.head = nn.Linear(32, 2)
        self.stem = conv_block(1, layout[0][0], kernel, layout[0][1])

    def forward(self, inputs):
        return self.head(self.encode(inputs["image"]))

    def encode(self, image):
        features = self.body(self.stem(image))
        return self.pool(features).flatten(1)

    def shared_initialization(self):
        """Return the common initialization, including matching first-block BN."""
        return {name: t for name, t in self.state_dict().items() if not name.startswith("stem.0.")}

    def feature_shapes(self, input_shape):
        with torch.no_grad():
            features = torch.zeros(input_shape)
            shapes = []
            for block in (self.stem, *self.body):
                features = block(features)
                shapes.append(list(features.shape[1:]))
        return shapes


class SpreadCNN(BasicCNN):
    """Keep the 32 CNN channels and add eight projected Std/IQR channels."""

    def __init__(self, depth):
        super().__init__(KERNELS["3x5"], depth=depth)
        self.std_projection = nn.Linear(16, 4, bias=False)
        self.iqr_projection = nn.Linear(16, 4, bias=False)
        self.spread_head = nn.Linear(8, 2, bias=False)

    def forward(self, inputs):
        std, iqr = inputs["spread"].chunk(2, dim=1)
        features = torch.cat((self.std_projection(std).relu(), self.iqr_projection(iqr).relu()), dim=1)
        # Algebraically one 40→2 classifier. Split the sum to preserve the original image path
        # and its initialization. A zero feature slot contributes exactly zero.
        return self.head(self.encode(inputs["image"])) + self.spread_head(features)


class NarrowCNN(nn.Module):
    def __init__(self, conv_block, enabled_std):
        super().__init__()
        self.stem = conv_block(1, 8, (3, 5), (4, 2))
        self.body = nn.Sequential(conv_block(8, 16, (3, 3), (4, 4)))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(16, 2)
        if enabled_std:
            self.std_projection = nn.Linear(16, 4, bias=False)
            self.std_head = nn.Linear(4, 2, bias=False)
        self.enabled_std = enabled_std

    def forward(self, inputs):
        image = self.body(self.stem(inputs["image"]))
        logits = self.head(self.pool(image).flatten(1))
        if self.enabled_std:
            return logits + self.std_head(self.std_projection(inputs["std"]).relu())
        return logits


def std_from_centered(centered):
    return centered.reshape(16, 32, 80).mean(axis=1).std(axis=1, ddof=0)
