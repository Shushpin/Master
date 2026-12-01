from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class MobileNetV3SmallLSTM(nn.Module):
    """MobileNetV3-Small frame encoder followed by an LSTM gesture classifier."""

    def __init__(
        self,
        num_classes: int = 14,
        hidden_size: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.2,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        unfreeze_last_feature_blocks: int = 0,
        freeze_batchnorm_stats: bool = False,
    ) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.backbone = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        feature_dim = int(backbone.classifier[0].in_features)
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.pretrained = pretrained
        self.unfreeze_last_feature_blocks = int(unfreeze_last_feature_blocks)
        self.freeze_batchnorm_stats = bool(freeze_batchnorm_stats)

        feature_count = len(self.backbone)
        if self.unfreeze_last_feature_blocks < 0 or self.unfreeze_last_feature_blocks > feature_count:
            raise ValueError(
                f"unfreeze_last_feature_blocks must be between 0 and {feature_count}"
            )
        if freeze_backbone and self.unfreeze_last_feature_blocks:
            raise ValueError("freeze_backbone cannot be true when feature blocks are unfrozen")

        if freeze_backbone:
            self.backbone.requires_grad_(False)
            self.trainable_feature_indices: list[int] = []
            self.freeze_backbone = True
        elif self.unfreeze_last_feature_blocks:
            self.backbone.requires_grad_(False)
            start = feature_count - self.unfreeze_last_feature_blocks
            self.trainable_feature_indices = list(range(start, feature_count))
            for index in self.trainable_feature_indices:
                self.backbone[index].requires_grad_(True)
            self.freeze_backbone = False
        else:
            self.backbone.requires_grad_(True)
            self.trainable_feature_indices = list(range(feature_count))
            self.freeze_backbone = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        elif mode and self.unfreeze_last_feature_blocks:
            # Keep early frozen features in eval; only selected feature blocks stay in train mode.
            self.backbone.eval()
            for index in self.trainable_feature_indices:
                self.backbone[index].train(True)
        if self.freeze_backbone or self.freeze_batchnorm_stats:
            for module in self.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5:
            raise ValueError("input must have shape (batch, time, 3, height, width)")
        batch, steps, channels, height, width = frames.shape
        if channels != 3 or steps < 1 or height < 32 or width < 32:
            raise ValueError("input must contain RGB frame sequences at least 32x32")
        flattened = frames.reshape(batch * steps, channels, height, width)
        features = self.backbone(flattened)
        features = self.pool(features).flatten(1).reshape(batch, steps, self.feature_dim)
        sequence, _ = self.lstm(features)
        return self.classifier(self.dropout(sequence[:, -1, :]))
