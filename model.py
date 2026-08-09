"""
Edge-Aware Dual-Path Network for Medical Image Classification.

Clean implementation of the architecture described in:
M. H. Mehmood, X. Zhang, and E. U. Ugwu,
"Edge-aware dual path network for medical image classification,"
Machine Vision and Applications, vol. 37, article 30, 2026.
https://doi.org/10.1007/s00138-026-01790-4
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


class LearnableEdgeDetection(nn.Module):
    """Learnable edge/structural feature branch."""

    def __init__(self, in_channels: int = 3, out_channels: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

        self.refine = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1
        )

        for layer in (self.conv1, self.conv2, self.refine):
            nn.init.kaiming_normal_(
                layer.weight, mode="fan_out", nonlinearity="relu"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        return self.refine(x)


class LightDGFIM(nn.Module):
    """
    Light Dual-Gated Feature Interaction Module.

    Edge features provide queries while texture features provide keys/values.
    A learned gate controls the contribution of the attended texture signal.
    """

    def __init__(
        self,
        channels: int = 64,
        num_heads: int = 4,
        reduction_ratio: int = 4,
        interaction_size: int = 16,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")

        self.channels = channels
        self.num_heads = num_heads
        self.interaction_size = interaction_size

        self.query = nn.Conv2d(channels, channels, kernel_size=1)
        self.key = nn.Conv2d(channels, channels, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)

        hidden = max(1, channels // reduction_ratio)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(
            [channels, interaction_size, interaction_size]
        )

    def forward(
        self,
        edge_features: torch.Tensor,
        texture_features: torch.Tensor,
    ) -> torch.Tensor:
        batch, channels, height, width = edge_features.shape
        size = self.interaction_size

        edge_down = F.interpolate(
            edge_features,
            size=(size, size),
            mode="bilinear",
            align_corners=True,
        )
        texture_down = F.interpolate(
            texture_features,
            size=(size, size),
            mode="bilinear",
            align_corners=True,
        )

        head_dim = channels // self.num_heads
        tokens = size * size

        q = (
            self.query(edge_down)
            .view(batch, self.num_heads, head_dim, tokens)
            .permute(0, 1, 3, 2)
        )
        k = self.key(texture_down).view(
            batch, self.num_heads, head_dim, tokens
        )
        v = (
            self.value(texture_down)
            .view(batch, self.num_heads, head_dim, tokens)
            .permute(0, 1, 3, 2)
        )

        attention = F.softmax(
            torch.matmul(q, k) / (head_dim**0.5), dim=-1
        )
        attended = (
            torch.matmul(attention, v)
            .permute(0, 1, 3, 2)
            .contiguous()
            .view(batch, channels, size, size)
        )

        gate = self.gate(torch.cat([edge_down, attended], dim=1))
        fused = self.norm(edge_down + gate * attended)

        return F.interpolate(
            fused,
            size=(height, width),
            mode="bilinear",
            align_corners=True,
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + residual)


class SpatialAttentionBlock(nn.Module):
    """
    Lightweight channel reweighting block retained from the paper code.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 128,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        nn.init.kaiming_normal_(
            self.conv.weight, mode="fan_out", nonlinearity="relu"
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, in_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.pool(x).flatten(1)
        attention = F.relu(self.fc1(attention))
        attention = self.dropout(attention)
        attention = torch.sigmoid(self.fc2(attention)).view(
            x.size(0), -1, 1, 1
        )
        return self.conv(x * attention)


class EdgeAwareDualPathNet(nn.Module):
    """
    Edge-aware dual-path classifier.

    Path 1: learnable structural/edge features.
    Path 2: partial ImageNet-pretrained ResNet50 texture features.
    Fusion: two LightDGFIM stages.
    """

    def __init__(
        self,
        num_classes: int = 2,
        feature_channels: int = 64,
        in_channels: int = 3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        self.edge_branch = LearnableEdgeDetection(
            in_channels=in_channels, out_channels=feature_channels
        )

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)

        # Partial ResNet50: stem + layer1 + layer2.
        self.texture_branch = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            nn.Conv2d(512, feature_channels, kernel_size=1),
            nn.BatchNorm2d(feature_channels),
            nn.ReLU(inplace=True),
        )

        self.interaction1 = LightDGFIM(channels=feature_channels)
        self.transition = nn.Sequential(
            nn.Conv2d(
                feature_channels,
                feature_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(feature_channels),
            nn.ReLU(inplace=True),
        )
        self.interaction2 = LightDGFIM(channels=feature_channels)

        self.classifier = nn.Sequential(
            ResidualBlock(feature_channels),
            SpatialAttentionBlock(
                feature_channels, hidden_dim=128, dropout=0.5
            ),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feature_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edge_features = self.edge_branch(x)
        texture_features = self.texture_branch(x)

        fused_1 = self.interaction1(edge_features, texture_features)
        transitioned = self.transition(fused_1)
        fused_2 = self.interaction2(fused_1, transitioned)

        return self.classifier(fused_2)


# Backward-compatible name used in the original research notebook.
LightNovelDNetClassifier = EdgeAwareDualPathNet


class FocalLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.6,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self, inputs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        loss = self.alpha * (1.0 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
