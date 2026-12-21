"""Generate new optical exposures from matched, unlabelled pixels. No text synthesis.

A shared coverage check is evaluated on both flat and textured prints. A generated image
never replaces a clean training reference. Only the original transcript is supervised.
"""

import random
import numpy as np
import torch
from torch.nn import functional as F

from field_distill.japanese import H, W
from field_distill.paper import load_bank
from field_distill.printed import STRIDE, HARD
from field_distill.sources import read_json
from . import ARMS, EXPOSURES, OCR, SEED, SLOTS

STYLES = ("mono", "second", "second", "mono", "gray", "second", "mono", "weak")


def material(device):
    folder = OCR / "field_distill"
    pin = read_json(folder / "paper.lock.json")["sha256"]
    stats = load_bank(folder / "material_bank", pin).astype(np.float32)
    axes = (-2, -1)
    floors = np.array([9, 2, 3], np.float32).reshape(1, -1, 1, 1)
    centered = stats - np.median(stats, axis=axes, keepdims=True)
    scale = np.maximum(floors, 2 * stats.std(axis=axes, keepdims=True))
    return torch.from_numpy(np.clip(centered / scale, -1, 1)).to(device)


def overlap(n, m, device):
    """Exact 1D area reduction, including fractional first and last pixels."""
    pos = torch.arange(m + 1, device=device, dtype=torch.float64) * (n / m)
    col = torch.arange(n, device=device, dtype=torch.float64)[None, :]
    length = torch.minimum(col + 1, pos[1:, None]) - torch.maximum(col, pos[:-1, None])
    return length.clamp_min(0).float() * (m / n)


def has_ink(signal, anchors, lengths):
    """Look for support near each printed centre. Do not use brightness of the paper as ink."""
    peak = F.max_pool1d(signal.amax(-2), STRIDE, stride=STRIDE)
    visible = F.max_pool1d(peak, 3, stride=1, padding=1)[:, 0] >= 0.23
    required = anchors.gt(0)
    # A collision of two centres in the same frame must not pass as two checked glyphs.
    return (required.sum(1) == lengths) & lengths.gt(0) & (visible | ~required).all(1)


class Press:
    def __init__(self, device, arm):
        if arm not in ARMS or SLOTS + EXPOSURES > HARD:
            raise ValueError("Unexpected exposure recipe")
        self.arm = arm
        self.device = device
        self.rng = random.Random(SEED + 1)
        self.generator = torch.Generator(device=device).manual_seed(SEED + 2)
        self.stats = material(device)
        self.counts = torch.zeros(3, dtype=torch.long, device=device)
        self.by_style = torch.zeros((len(STYLES), 2), dtype=torch.long, device=device)
        # Reuse transfer matrices, independently of the chosen arm.
        self.heights = tuple(range(13, 30))
        self.widths = tuple(range(169, 351, 7))
        self.y = {h: overlap(H, h, device) for h in self.heights}
        self.x = {w: overlap(W, w, device).T.contiguous() for w in self.widths}

    def uniform(self, shape):
        return torch.rand(shape, device=self.device, generator=self.generator)

    def normal(self, shape):
        return torch.randn(shape, device=self.device, generator=self.generator)

    def illumination(self, n, h, w):
        num = len(self.stats)
        index = torch.randint(num, (n,), generator=self.generator, device=self.device)
        y, x = self.rng.randrange(8), self.rng.randrange(14)
        patch = self.stats[index, :, y : y + 16, x : x + 26]
        if self.rng.getrandbits(1):
            patch = patch.flip(-1)
        a = F.interpolate(patch, size=(h, w), mode="bilinear", align_corners=False)
        return a.split(1, dim=1)

    def expose(self, clean, mode):
        # First sample at a new print resolution. Both arms share the optics and sensor noise.
        n = len(clean)
        h, w = self.rng.choice(self.heights), self.rng.choice(self.widths)
        gray = mode in ("weak", "gray")
        base = (self.y[h] @ (1 - clean)) @ self.x[w]
        p = self.uniform((n, 6, 1, 1)).split(1, dim=1)
        glow = F.avg_pool2d(base, (3, 3), stride=1, padding=1)
        dark = torch.lerp(base, glow, 0.015 + 0.32 * p[0])
        shade, grain, toner = self.illumination(n, h, w)
        # 0 and 1 are the two physical treatments. No extra random draw for the second.
        zero = torch.zeros_like(shade)
        shade, grain, toner = [torch.cat((zero, x), dim=1) for x in (shade, grain, toner)]
        value = dark * (1 + 0.13 * toner - 0.065 * shade)
        noise = self.normal(base.shape) * (0.004 + 0.019 * p[1]) * (1 + 0.63 * grain)
        level = 0.205 + 0.195 * p[2] + 0.018 * shade
        if gray:
            k = 0.22 if mode == "weak" else 0.40
            slope = k + (1 - k) * p[3]
            printed = (value * slope + noise).clamp(0, 1)
            empty = noise.clamp(0, 1)
        else:
            printed = (value + noise > level).float()
            empty = (noise > level).float()
        plate = torch.cat((printed, empty), 1)
        if gray:
            scans = F.interpolate(plate, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)
        else:
            # Changing the reproduction phase matters for tiny punctuation.
            nearest = self.rng.choice(("nearest-exact", "nearest"))
            scans = F.interpolate(plate, size=(H, W), mode=nearest)
        if mode == "second":
            h2, w2 = self.rng.choice(self.heights), self.rng.choice(self.widths)
            scans = (self.y[h2] @ scans) @ self.x[w2]
            scans = F.interpolate(scans, size=(H, W), mode="bilinear", align_corners=False)
        # Quantise two plates with identical illumination and noise, with and without print.
        plateau = F.interpolate(shade, size=(H, W), mode="bilinear", align_corners=False)
        variation = 0.015 + 0.071 * p[4] + 0.049 * plateau
        camera = self.normal(clean.shape) * 0.008
        room = (1 - variation - camera).clamp(0.70, 1.0).repeat(1, 2, 1, 1)
        scans = (room - (0.66 + 0.32 * p[5]) * scans).clamp(0, 1)
        scans = (scans * 255).round() / 255
        first, empty = scans.chunk(2, dim=1)
        return first, (empty - first).clamp_min(0)

    @torch.no_grad()
    def apply(self, batch, step):
        image, clean, labels, lengths, anchors, active = batch
        if self.arm == "repeat":
            return batch
        block = slice(SLOTS, SLOTS + EXPOSURES)
        mode = (step - 1) % len(STYLES)
        versions, signal = self.expose(clean[block], STYLES[mode])
        flat = has_ink(signal[:, :1], anchors[block], lengths[block])
        paper = has_ink(signal[:, 1:], anchors[block], lengths[block])
        use = flat & paper
        which = int(self.arm == "paper")
        image[block] = torch.where(use[:, None, None, None], versions[:, which : which + 1], image[block])
        active[block] |= use
        self.counts += torch.stack((flat.sum(), paper.sum(), use.sum()))
        self.by_style[mode, 0] += len(versions)
        self.by_style[mode, 1] += use.sum()
        return image, clean, labels, lengths, anchors, active
