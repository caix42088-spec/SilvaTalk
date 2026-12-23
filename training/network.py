"""Mandarin text to SV prosody: 12 pitch anchors, log duration, break probability and length."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from silvatalk.features import N, inputs


def pack(rows, v):
    t = max(len(r["chars"]) for r in rows)

    def zero(*dim):
        return np.zeros((len(rows), t, *dim), np.float32)

    ids = zero(4)
    pos = zero(16)
    mask = zero()
    ms = zero()
    gap = zero()
    gt = zero(N)
    weight = zero(N)
    for b, r in enumerate(rows):
        words = r["chars"]
        n = len(words)
        ids[b, :n], pos[b, :n] = inputs(r, v)
        mask[b, :n] = 1
        for i, (_, _, start, dur) in enumerate(words):
            ms[b, i] = dur
            if i + 1 < n:
                gap[b, i] = words[i + 1][2] - start - dur
            # Assign each measured voiced frame once. No supervision on unvoiced or interpolated frames.
            for j in range((start + 9) // 10, (start + dur + 9) // 10):
                val = r["pitch"][j]
                if val is None:
                    continue
                k = min(N - 1, (j * 10 - start) * N // dur)
                gt[b, i, k] += val
                weight[b, i, k] += 1
    gt /= np.maximum(1, weight)
    return (
        torch.tensor(ids, dtype=torch.long),
        *(torch.tensor(z) for z in [pos, mask, ms, gap, gt, weight]),
    )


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


def loss(net, data):
    ids, pos, m, d, g, p, w = data
    y, ld, br, lg = net(ids, pos, m)

    def avg(err, wt):
        return (err * wt).sum() / wt.sum().clamp_min(1)

    pw = (w > 0).float()
    pitch = avg(F.smooth_l1_loss(y, p, reduction="none", beta=1.6), w)
    slope = avg((y.diff(dim=2) - p.diff(dim=2)).abs(), pw[:, :, 1:] * pw[:, :, :-1])
    duration = avg(
        F.smooth_l1_loss(ld, (d.clamp_min(1) / 150).log(), beta=0.22, reduction="none"),
        m * (1 + 0.4 * pos[:, :, 3]),
    )
    breaks = (g >= 80).float()
    breakloss = avg(
        F.binary_cross_entropy_with_logits(br, breaks, reduction="none"),
        m * (1 - pos[:, :, 3]) * (1 + 2 * breaks),
    )
    pauses = avg(F.smooth_l1_loss(lg, (g.clamp_min(1) / 270).log(), reduction="none", beta=0.3), breaks)
    return pitch + 0.28 * slope + 3 * duration + 0.48 * breakloss + 0.45 * pauses
