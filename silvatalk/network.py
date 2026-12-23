"""Shared PyTorch definition for training and optional GPU inference."""

import torch
from torch import nn
from torch.nn import functional as F

from .features import N


class Block(nn.Module):
    def __init__(self, h, d):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.conv = nn.Conv1d(h, h * 2, 3, padding=d, dilation=d)
        self.drop = nn.Dropout(0.18)

    def forward(self, x, m):
        z = self.conv((self.norm(x) * m).transpose(1, 2)).transpose(1, 2)
        return (x + self.drop(F.glu(z, -1))) * m


class Net(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.emb = nn.ModuleList(
            nn.Embedding(len(a) + 1, h, padding_idx=0) for a, h in zip(v, [12, 14, 12, 16])
        )
        self.first = nn.Linear(54 + 16, 96)
        self.blocks = nn.ModuleList(Block(96, d) for d in (1, 1, 2, 4, 1))
        self.final = nn.Sequential(
            nn.LayerNorm(96), nn.Linear(96, 96), nn.SiLU(), nn.Dropout(0.1), nn.Linear(96, N + 3)
        )

    def forward(self, ids, pos, m):
        em = []
        for i, mod in enumerate(self.emb):
            idx = ids[:, :, i]
            if self.training and i == 3:
                idx = idx * (torch.rand_like(idx, dtype=torch.float32) > 0.28)
            em.append(mod(idx))
        m = m.unsqueeze(-1)
        x = self.first(torch.cat([*em, pos], -1)) * m
        for f in self.blocks:
            x = f(x, m)
        out = self.final(x)
        return out[:, :, :N] * 4 + 61, out[:, :, N], out[:, :, N + 1], out[:, :, N + 2]
