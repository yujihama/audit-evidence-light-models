"""Adapt the visual-only unfamiliar-glyph guard to realistic scanner noise, using the approved mark classes."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from field_audit.image import MODEL
from field_audit.illumination import compensate
from field_audit.train_marks import train
from field_audit.vision import prepare

from .degrade import jpeg, simulate
from .paper import load_bank
from .sources import FONTS_SHA, checked, digest, read_json

ROOT = Path(__file__).resolve().parent
PARENT = "5dd6946d8ffcf848d59ec7db80f74e7dd0f5181ec0c8eba9c58ba021c03074f0"
PARENT_ONNX = "6373bb8e75cff2af84820ce745bb0a2cdd571165b32593fde1054e3f7d3e3a05"
SEED = 1534911


class Augment:
    def __init__(self, copies=False):
        self.copies = copies
        self.paper = read_json(ROOT / "paper.lock.json")["sha256"]
        self.bank = load_bank(ROOT / "material_bank", self.paper)

    @staticmethod
    def rescan(fax, rng):
        """Rescan a hard-edged image with and without ink using identical noise and sampling."""
        h, w = fax.shape
        gaussian = np.random.default_rng(rng.getrandbits(48))
        # Cover both nearly lossless copies of a fax and second-generation office photocopies.
        sigma = rng.uniform(0.18, 0.98)
        soft = cv2.GaussianBlur(fax, (5, 5), sigma)
        if rng.random() < 0.42:
            dest = (round(w * rng.uniform(0.62, 1.05)), round(h * rng.uniform(0.67, 1.08)))
            soft = cv2.resize(cv2.resize(soft, dest, interpolation=cv2.INTER_AREA), (w, h))
        bg = rng.uniform(201, 255) + gaussian.normal(0.0, rng.uniform(0.2, 5.0), (h, w))
        gain = rng.uniform(0.59, 1)
        quality = rng.randint(24, 90) if rng.random() < 0.8 else None

        def print_scan(v):
            x = np.clip(v, 0, 255).astype(np.uint8)
            return jpeg(x, quality) if quality else x

        scan = print_scan(bg - gain * soft)
        return scan, cv2.subtract(print_scan(bg), scan)

    def __call__(self, clean, fax, rng):
        # Keep an original print or a binary scan alongside every damaged view.
        if rng.random() < 0.24:
            return ((clean, clean), (fax, fax))
        mode = rng.choice(("camera", "camera", "pale", "draft", "copy", "fax_jpeg", "reprint", "reprint"))
        if self.copies and (mode == "reprint" or rng.random() < 0.25):
            scan, signal = self.rescan(fax, rng)
        elif mode == "reprint":
            factor = rng.uniform(0.56, 0.97)
            tmp = cv2.resize(fax, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            blurred = cv2.resize(tmp, fax.shape[::-1], interpolation=cv2.INTER_LINEAR)
            base = round(rng.uniform(182, 248))
            scan = jpeg(
                cv2.subtract(base, cv2.convertScaleAbs(blurred, alpha=rng.uniform(0.59, 0.95))),
                rng.randint(20, 82),
            )
            signal = cv2.min(blurred, cv2.absdiff(scan, base))
        else:
            scan, signal = simulate(
                255 - clean, mode, rng.getrandbits(46), self.bank[rng.randrange(len(self.bank))]
            )
        meta, ink, _ = prepare(scan, 0)
        if rng.random() < 0.7:
            ink = compensate(scan, 0, None, meta, ink)
        other = clean if rng.random() < 0.5 else fax
        return ((other, other), (ink, cv2.min(signal, ink)))


def main(args):
    checked(MODEL / "fonts.json", FONTS_SHA)
    checked(MODEL / "marks.onnx", PARENT_ONNX)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    aug = Augment(args.copies)
    weights = torch.load(checked(args.init, PARENT), weights_only=True, map_location="cpu")
    meta = dict(
        data="Locally rendered known and unfamiliar glyphs, scan simulation and registered paper statistics.",
        parent_checkpoint=PARENT,
        parent_onnx=PARENT_ONNX,
        paper=aug.paper,
        copies=args.copies,
        parent_metadata=digest(MODEL / "marks.json"),
    )
    train(
        args.out,
        args.steps,
        64,
        args.workers,
        2000,
        "cuda" if torch.cuda.is_available() else "cpu",
        True,
        seed=SEED,
        augment=aug,
        initial=dict(weights=weights, metadata=meta),
        lr=0.00065,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("init", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--copies", action="store_true", help="Cover a wider range of copy transfers")
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args())
