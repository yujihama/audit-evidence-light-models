"""Estimate low frequency paper, grain and toner statistics. Never paste generated pixels."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .materials import LOCK, MODEL_ID, REV, SIZE, STYLES, SUFFIX, job
from .sources import checked, digest, dump, read_json, risk_sources

GRID = (40, 24)


def project(gray):
    """A maximum of 3 values per 19 x 19 block. Discard the generated image's strokes."""
    if gray.shape != SIZE[::-1] or gray.dtype != np.uint8:
        raise ValueError("Not a material reference")
    # Estimate paper between grid lines. Average ABSOLUTE high-pass energy, never its sign or phase.
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    energy = cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 0.95))
    shade = 255 - cv2.resize(bg, GRID, interpolation=cv2.INTER_AREA)
    texture = cv2.resize(energy, GRID, interpolation=cv2.INTER_AREA)
    toner = cv2.resize(cv2.subtract(bg, gray), GRID, interpolation=cv2.INTER_AREA)
    return np.stack((shade, texture, toner))


def pack(risk, generated, out):
    sources = risk_sources(risk)
    meta = read_json(generated / "generation.json")
    if (
        meta["generator"] != MODEL_ID
        or meta["revision"] != REV
        or meta["lock"] != digest(LOCK)
        or meta["prompts"] != {k: v + SUFFIX for k, v in STYLES.items()}
        or meta["steps"] != 4
        or meta["guidance"] != 1.0
        or meta["size"] != list(SIZE)
    ):
        raise ValueError("Unregistered material generator")
    rows = meta["rows"]
    if len(rows) != 128 or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Need 128 distinct paper references")
    bank = []
    for i, row in enumerate(rows):
        if {k: v for k, v in row.items() if k != "sha256"} != job(i, sources):
            raise ValueError("Unexpected source page or prompt")
        p = checked(generated / row["file"], row["sha256"])
        bgr = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        bank.append(project(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
    a = np.stack(bank)
    out.mkdir(exist_ok=True, parents=True)
    # Small uncompressed uint8 file. No pickle, raw reference or external weights in the trainer.
    np.save(out / "paper.npy", a, allow_pickle=False)
    meta.update(shape=list(a.shape), sha256=digest(out / "paper.npy"), grid=list(GRID))
    dump(out / "paper.json", meta)
    print("Reference statistics", a.shape, meta["sha256"], flush=True)
    for name, channel in zip(("shade", "grain", "toner"), a.transpose(1, 0, 2, 3)):
        print(name, np.percentile(channel, (0, 10, 50, 90, 100)), flush=True)


def load_bank(folder, pin):
    data = read_json(checked(folder / "paper.json", pin))
    if data["generator"] != MODEL_ID or data["revision"] != REV or data["lock"] != digest(LOCK):
        raise ValueError("Unexpected generator")
    a = np.load(checked(folder / "paper.npy", data["sha256"]), allow_pickle=False)
    if a.shape != (128, 3, *GRID[::-1]) or a.dtype != np.uint8:
        raise ValueError("Bad paper statistics")
    return a


def robust(a, minimum):
    a = a.astype(np.float32)
    return np.clip((a - np.median(a)) / max(minimum, 2 * float(a.std())), -1, 1)


def factors(record, h, w, seed):
    """Equal base noise/scan settings for both arms. Only the spatial profiles change."""
    if record is None:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    # Crop a random part of the *statistics* field, never sample characters from the reference.
    y = rng.integers(0, 8)
    x = rng.integers(0, 14)
    cube = record[:, y : y + rng.integers(10, 17), x : x + rng.integers(14, 27)]
    if rng.integers(2):
        cube = cube[:, :, ::-1]
    return tuple(
        cv2.resize(robust(a, floor), (w, h), interpolation=cv2.INTER_LINEAR)
        for a, floor in zip(cube, (9, 2, 3))
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("risk", type=Path)
    cli.add_argument("generated", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    pack(args.risk, args.generated, args.out)
