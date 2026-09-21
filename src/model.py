"""Baseline multimodal architecture.

Shape of the problem: one study is a stack of slices, and a finding may be
visible on only two or three of them. A model that average-pools across slices
dilutes that evidence by the stack depth, so the slice aggregator is attention-
based rather than a mean.

NOTE FOR THE CODE COMPETITION: the submission notebook runs with internet
disabled, so `pretrained=True` on any torchvision or timm backbone will fail at
submission time even though it works locally. Upload weights as a Kaggle Dataset
and load them from /kaggle/input. The scratch encoder below has no such
dependency and exists so the pipeline is runnable end to end on day one, not
because it is competitive.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


class SliceEncoder(nn.Module):
    """Small 2-D CNN applied to each slice independently."""

    def __init__(self, width: int = 32, out_dim: int = 256):
        super().__init__()
        channels = [1, width, width * 2, width * 4, width * 8]
        blocks = []
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
            )
        self.blocks = nn.Sequential(*blocks)
        self.project = nn.Linear(channels[-1], out_dim)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch * slices, 1, H, W)
        x = self.blocks(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.project(x)


class AttentionPool(nn.Module):
    """Gated attention over slices (Ilse et al., attention-based MIL).

    Learns which slices carry the finding instead of averaging them away. The
    returned weights are worth logging: on a correct model they should peak near
    the slices a radiologist would point at, which is the cheapest sanity check
    available without segmentation labels.
    """

    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.attend = nn.Linear(dim, hidden)
        self.gate = nn.Linear(dim, hidden)
        self.score = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, slices, dim)
        a = torch.tanh(self.attend(x)) * torch.sigmoid(self.gate(x))
        weights = torch.softmax(self.score(a), dim=1)  # (batch, slices, 1)
        pooled = (weights * x).sum(dim=1)
        return pooled, weights.squeeze(-1)


class KneeMRIModel(nn.Module):
    """Slice encoder -> attention pool -> twelve independent logits.

    The head is deliberately twelve independent sigmoids, not a softmax: the
    findings co-occur (effusion with an ACL tear is routine), so they are not
    mutually exclusive classes.
    """

    def __init__(
        self,
        n_labels: int = config.N_LABELS,
        width: int = 32,
        embed_dim: int = 256,
        report_dim: int | None = None,
    ):
        super().__init__()
        # Saved into the checkpoint so inference rebuilds the exact architecture.
        # Without this, a checkpoint trained at a non-default width loads into a
        # default-width model and either raises or, worse, silently mismatches.
        self.hparams = {
            "n_labels": n_labels,
            "width": width,
            "embed_dim": embed_dim,
            "report_dim": report_dim,
        }
        self.encoder = SliceEncoder(width=width, out_dim=embed_dim)
        self.pool = AttentionPool(embed_dim)
        self.report_dim = report_dim

        head_dim = embed_dim + (report_dim or 0)
        self.head = nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Dropout(0.2),
            nn.Linear(head_dim, n_labels),
        )

    def forward(
        self,
        volume: torch.Tensor,
        report_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # volume: (batch, slices, H, W)
        batch, slices, height, width = volume.shape
        flat = volume.reshape(batch * slices, 1, height, width)
        features = self.encoder(flat).reshape(batch, slices, -1)
        pooled, attention = self.pool(features)

        if self.report_dim is not None:
            if report_embedding is None:
                raise ValueError("model was built with a report branch but got none")
            pooled = torch.cat([pooled, report_embedding], dim=1)

        return self.head(pooled), attention


def build_loss(pos_weight: torch.Tensor | None = None) -> nn.Module:
    """Binary cross-entropy over the twelve labels.

    `pos_weight` matters more than usual here. The metric weights all twelve
    labels equally while prevalence does not, so an unweighted loss spends its
    capacity on the common findings and leaves the rare ones near chance, which
    is where a twelfth of the score each is sitting. Start from
    `neg_count / pos_count` per label and temper it if training destabilises.
    """
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
