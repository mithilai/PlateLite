# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Small CNN + transformer reader with one learned query per character slot.

Slot queries attend over the whole 2D feature map, so one-line, two-line and
rotated plates share one path (a CTC head would assume left-to-right text).
"""

import torch
from torch import nn
from torch.nn import functional as F

from .charset import IMG_H, IMG_W, MAX_LEN, NUM_CLASSES


class InvertedResidual(nn.Module):
    def __init__(self, c_in, c_out, stride=1, expand=3):
        super().__init__()
        mid = c_in * expand
        self.skip = stride == 1 and c_in == c_out
        self.body = nn.Sequential(
            nn.Conv2d(c_in, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU6(),
            nn.Conv2d(mid, mid, 3, stride, 1, groups=mid, bias=False), nn.BatchNorm2d(mid), nn.ReLU6(),
            nn.Conv2d(mid, c_out, 1, bias=False), nn.BatchNorm2d(c_out),
        )

    def forward(self, x):
        return x + self.body(x) if self.skip else self.body(x)


class Attention(nn.Module):
    """Plain matmul attention with static shapes: exports to simple mobile ops."""

    def __init__(self, dim, heads, n_query, n_key):
        super().__init__()
        self.h, self.d, self.nq, self.nk = heads, dim // heads, n_query, n_key
        self.q, self.kv, self.out = nn.Linear(dim, dim), nn.Linear(dim, dim * 2), nn.Linear(dim, dim)

    def forward(self, x, mem):
        q = self.q(x).reshape(-1, self.nq, self.h, self.d).transpose(1, 2)
        k, v = self.kv(mem).chunk(2, -1)
        k = k.reshape(-1, self.nk, self.h, self.d).transpose(1, 2)
        v = v.reshape(-1, self.nk, self.h, self.d).transpose(1, 2)
        if x.is_cuda:  # same maths, but the GPU never has to store the whole attention matrix
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            y = ((q @ k.transpose(-1, -2)) * self.d**-0.5).softmax(-1) @ v
        return self.out(y.transpose(1, 2).reshape(-1, self.nq, self.h * self.d))


class Block(nn.Module):
    def __init__(self, dim, heads, n_query, n_key, cross=False, drop=0.1):
        super().__init__()
        self.cross = cross
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.att = Attention(dim, heads, n_query, n_key)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.ReLU(), nn.Linear(dim * 2, dim))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mem=None):
        y = self.n1(x)
        x = x + self.drop(self.att(y, mem if self.cross else y))
        return x + self.drop(self.ff(self.n2(x)))


class PlateNet(nn.Module):
    def __init__(self, dim=192, heads=6):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 24, 3, 2, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU6())
        self.cnn = nn.Sequential(
            InvertedResidual(24, 48, 2, expand=2), InvertedResidual(48, 48, expand=2),
            # Halves the height only: characters are narrow, so horizontal detail is kept.
            InvertedResidual(48, 80, (2, 1)), InvertedResidual(80, 80), InvertedResidual(80, 80),
            InvertedResidual(80, 128), InvertedResidual(128, 128), InvertedResidual(128, 128),
            nn.Conv2d(128, dim, 1, bias=False), nn.BatchNorm2d(dim),
        )
        n = (IMG_H // 8) * (IMG_W // 4)
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.encoder = nn.ModuleList(Block(dim, heads, n, n) for _ in range(2))
        self.slots = nn.Parameter(torch.randn(1, MAX_LEN, dim) * 0.02)
        self.read = nn.ModuleList(Block(dim, heads, MAX_LEN, n, cross=True) for _ in range(2))
        self.mix = Block(dim, heads, MAX_LEN, MAX_LEN)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, NUM_CLASSES)

    def forward(self, x):
        """x: B x 1 x 96 x 192 in [0, 1] -> B x MAX_LEN x NUM_CLASSES logits."""
        # Per-image contrast normalisation makes exposure largely irrelevant.
        mu = x.mean((2, 3), keepdim=True)
        x = (x - mu) / (((x - mu) ** 2).mean((2, 3), keepdim=True) + 1e-4).sqrt()
        x = self.cnn(self.stem(x)).flatten(2).transpose(1, 2) + self.pos
        for b in self.encoder:
            x = b(x)
        q = self.slots + x.mean(1, keepdim=True)
        for b in self.read:
            q = b(q, x)
        return self.head(self.norm(self.mix(q)))


def loss_fn(logits, target):
    return F.cross_entropy(logits.reshape(-1, NUM_CLASSES).float(), target.reshape(-1), label_smoothing=0.05)
