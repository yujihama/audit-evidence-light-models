"""Optional visual context over the rest of a line for two visually ambiguous pairs."""

import torch
from torch import nn

from field_audit.image import CHARS

ZERO, OH, COMMA, DOT = (1 + CHARS.index(c) for c in "0O,.")
LIMIT = 1.75


def layer(cin, cout, dilation):
    return nn.Sequential(
        nn.Conv2d(cin, cout, (1, 3), dilation=(1, dilation), padding=(0, dilation), bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
    )


def preserve_max(a, b, delta):
    """Adjust an ambiguity without changing the best score of either pair as a whole."""
    # Never let neighbouring print defeat a visual margin greater than 2 * LIMIT.
    top = torch.maximum(a, b)
    x, y = a + delta, b - delta
    maximum = torch.maximum(x, y)
    return top + (x - maximum), top + (y - maximum)


def refine(raw, residual):
    # Explicit slices keep all other classes, especially CTC blank, signs and unknowns, identical.
    dz, dc = torch.tanh(residual.float()).split(1, dim=2)
    z, o = preserve_max(raw[:, :, ZERO : ZERO + 1], raw[:, :, OH : OH + 1], dz * LIMIT)
    c, d = preserve_max(raw[:, :, COMMA : COMMA + 1], raw[:, :, DOT : DOT + 1], dc * LIMIT)
    return torch.cat(
        (
            raw[:, :, :ZERO],
            z,
            raw[:, :, ZERO + 1 : OH],
            o,
            raw[:, :, OH + 1 : COMMA],
            c,
            d,
            raw[:, :, DOT + 1 :],
        ),
        dim=2,
    )


class Context(nn.Module):
    """Learn from visual features only. Neither the field spec nor the transcript is an input."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.surround = nn.Sequential(
            layer(128, 48, 1),
            layer(48, 48, 2),
            layer(48, 48, 4),
            layer(48, 48, 8),
            layer(48, 48, 16),
            layer(48, 32, 1),
            nn.Conv2d(32, 2, 1),
        )
        nn.init.zeros_(self.surround[-1].weight)
        nn.init.zeros_(self.surround[-1].bias)

    def train_outputs(self, x):
        base = self.base
        f = base.visual(x)
        raw = base.read(f + base.context(f)).squeeze(2).transpose(1, 2).float()
        residual = self.surround(f.detach()).squeeze(2).transpose(1, 2)
        density = base.density(f).flatten(1).sigmoid()
        reject = base.reject(f).flatten(1).amax(1)
        return refine(raw, residual), density, reject, raw

    def forward(self, x):
        return self.train_outputs(x)[:3]
