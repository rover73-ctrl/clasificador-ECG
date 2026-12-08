"""Arquitectura ResNet-1D con atención Squeeze-and-Excitation para ECG de 12 derivaciones."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import NUM_CLASSES, NUM_LEADS


class SEBlock1D(nn.Module):
    """Bloque Squeeze-and-Excitation 1D para ponderar canales/derivaciones."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=-1)  # (B, C)
        scale = self.fc(scale).unsqueeze(-1)  # (B, C, 1)
        return x * scale


class ResBlock1D(nn.Module):
    """Bloque residual 1D con dos convoluciones, BatchNorm, Dropout y SE opcional."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.2,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels) if use_se else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        out = self.relu(out + identity)
        return out


class ResNet1D(nn.Module):
    """ResNet-1D para clasificación multi-etiqueta de ECG de 12 derivaciones (PTB-XL).

    Entrada esperada: tensor de forma ``(batch_size, 12, seq_len)``.
    Salida: logits sin activar de forma ``(batch_size, num_classes)`` para usar con
    ``nn.BCEWithLogitsLoss``.
    """

    def __init__(
        self,
        in_channels: int = NUM_LEADS,
        num_classes: int = NUM_CLASSES,
        base_channels: int = 64,
        kernel_size: int = 7,
        dropout: float = 0.2,
        head_dropout: float = 0.3,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.config = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "base_channels": base_channels,
            "kernel_size": kernel_size,
            "dropout": dropout,
            "head_dropout": head_dropout,
            "use_se": use_se,
        }

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.stage1 = self._make_stage(c1, c1, num_blocks=2, stride=1, kernel_size=kernel_size, dropout=dropout, use_se=use_se)
        self.stage2 = self._make_stage(c1, c2, num_blocks=2, stride=2, kernel_size=kernel_size, dropout=dropout, use_se=use_se)
        self.stage3 = self._make_stage(c2, c3, num_blocks=2, stride=2, kernel_size=kernel_size, dropout=dropout, use_se=use_se)
        self.stage4 = self._make_stage(c3, c4, num_blocks=2, stride=2, kernel_size=kernel_size, dropout=dropout, use_se=use_se)

        # Concatenar AvgPool + MaxPool captura tanto la morfología media como eventos locales/picos
        self.head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(c4 * 2, num_classes),
        )

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
        kernel_size: int,
        dropout: float,
        use_se: bool,
    ) -> nn.Sequential:
        blocks = [
            ResBlock1D(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                dropout=dropout,
                use_se=use_se,
            )
        ]
        for _ in range(1, num_blocks):
            blocks.append(
                ResBlock1D(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dropout=dropout,
                    use_se=use_se,
                )
            )
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        avg_pool = x.mean(dim=-1)
        max_pool = x.amax(dim=-1)
        features = torch.cat([avg_pool, max_pool], dim=1)
        return self.head(features)
