"""The four small architectures trained in this reproduction.

ViT and ResNet (classes Attention, Block, ViT, ResBlock, ResNet) are adapted from
https://github.com/rkparikh77/vit-from-scratch (models.py, MIT licence, same author):
the attention-map inspection code is removed and stochastic depth defaults to 0, because
the paper trains without dropout. MLP and AllCNN follow the descriptions in Appendix C
of Mao et al. (2024), with the AllCNN narrowed to fit the compute budget.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    """Pre-norm Vision Transformer on 4x4 patches of a 32x32 image, classifying from a class token."""

    def __init__(self, patch=4, dim=128, depth=4, heads=4, mlp_ratio=2, classes=10, img=32):
        super().__init__()
        self.patch, self.grid = patch, img // patch
        self.embed = nn.Linear(3 * patch * patch, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, self.grid ** 2 + 1, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio) for _ in range(depth))
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, classes)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def patchify(self, x):
        """(B, 3, H, W) -> (B, num_patches, 3*P*P), patches in row-major order."""
        B, C, H, W = x.shape
        P = self.patch
        x = x.view(B, C, H // P, P, W // P, P).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, (H // P) * (W // P), C * P * P)

    def forward(self, x):
        t = self.embed(self.patchify(x))
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        for b in self.blocks:
            t = b(t)
        return self.head(self.norm(t)[:, 0])


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                      if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(y)) + self.short(x))


class ResNet(nn.Module):
    """A ResNet-18-shaped CNN with narrow layers."""

    def __init__(self, width=16, classes=10):
        super().__init__()
        w = [width, width * 2, width * 4, width * 8]
        self.stem = nn.Sequential(nn.Conv2d(3, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU())
        layers, cin = [], w[0]
        for i, c in enumerate(w):
            layers += [ResBlock(cin, c, 1 if i == 0 else 2), ResBlock(c, c, 1)]
            cin = c
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(cin, classes)

    def forward(self, x):
        return self.head(F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1))


class MLP(nn.Module):
    """Fully-connected network with hidden sizes [1024, 512, 256, 128] and batch norm (paper, App. C (i))."""

    def __init__(self, classes=10):
        super().__init__()
        sizes, layers = [3 * 32 * 32, 1024, 512, 256, 128], []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()]
        self.net = nn.Sequential(nn.Flatten(), *layers, nn.Linear(sizes[-1], classes))

    def forward(self, x):
        return self.net(x)


class AllCNN(nn.Module):
    """Five 3x3 conv layers then average pooling (paper, App. C (ii)); channels (c, c, c, 1.5c, 1.5c).
    The paper uses c = 96; the default here is narrower."""

    def __init__(self, c=48, classes=10):
        super().__init__()
        d = c * 3 // 2
        spec, layers, cin = [(c, 1), (c, 1), (c, 2), (d, 1), (d, 2)], [], 3
        for cout, stride in spec:
            layers += [nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU()]
            cin = cout
        self.net = nn.Sequential(*layers, nn.Conv2d(cin, classes, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


ARCHS = {"mlp": MLP, "allcnn": AllCNN, "resnet": ResNet, "vit": ViT}


def n_params(m):
    return sum(p.numel() for p in m.parameters())
