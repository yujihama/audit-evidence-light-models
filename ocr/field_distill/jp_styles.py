"""A handwriting-style typeface shift. Reuse exam phrases for diagnosis only, never pool scores."""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont

from . import jp_widths, styles
from .sources import checked, digest, dump, read_json

COUNT = 512
BLANK = 64
SEED = 29823399
NAME = "type_exam"


def sample(root):
    folder = root / "widths_exam"
    manifest = folder / "manifest.json"
    rows = read_json(manifest)["rows"]
    refs = [r for r in rows if r["mode"] == "native"]
    return (
        [r for r in refs if r["text"]][:COUNT] + [r for r in refs if not r["text"]][:BLANK],
        digest(manifest),
    )


def generate(root):
    path = root / NAME
    path.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    family, (file, _) = next(iter(styles.verify(root.parent / "styles", diagnostic=True).items()))
    with TTFont(file, lazy=True) as font:
        covered = set(font.getBestCmap())
    refs, original = sample(root)
    rows = []
    for i, r in enumerate(refs):
        text = r["text"]
        if not all(ord(c) in covered for c in text):
            raise ValueError("Unsupported diagnostic character")
        size = r["size"]
        rng = random.Random(SEED + i)
        clean = (
            jp_widths.render(text, file, size, rng)
            if text
            else np.full((size, rng.randint(size * 2, size * 13)), 255, np.uint8)
        )
        if text and not np.any(clean < 170):
            raise ValueError("Missing diagnostic ink")
        for name, v in zip(jp_widths.STYLES, jp_widths.variants(clean, SEED * 19 + i), strict=True):
            f = path / f"{i:04d}-{name}.png"
            if not cv2.imwrite(str(f), v):
                raise ValueError("Could not save diagnostic")
            rows.append(
                dict(
                    index=i,
                    source=r["index"],
                    text=text,
                    mode=name,
                    path=f.name,
                    sha256=digest(f),
                    face=family,
                    style="held",
                    kind=r["kind"],
                    size=size,
                )
            )
    dump(path / "manifest.json", dict(widths=original, seed=SEED, styles=styles.PIN, rows=rows))


def inspect(root):
    f = root / NAME / "manifest.json"
    refs, h = sample(root)
    m = read_json(f)
    rows = m["rows"]
    (name,) = styles.verify(root.parent / "styles", diagnostic=True)
    if (
        len(rows) != len(jp_widths.STYLES) * (COUNT + BLANK)
        or m["styles"] != styles.PIN
        or m["seed"] != SEED
        or m["widths"] != h
        or len(refs) != COUNT + BLANK
    ):
        raise ValueError("Incomplete diagnostic")
    for k, row in enumerate(rows):
        i, j = divmod(k, len(jp_widths.STYLES))
        r = refs[i]
        if (
            r["index"] != row["source"]
            or row["index"] != i
            or row["face"] != name
            or row["mode"] != jp_widths.STYLES[j]
            or row["text"] != r["text"]
            or row["size"] != r["size"]
        ):
            raise ValueError("Inconsistent source phrase or style")
    return dict(unique=COUNT, blank=BLANK, manifest=digest(f), same_phrases_as="widths_exam", face=name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("exam",))
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--retry", action="store_true")
    args = p.parse_args()
    path = args.root / NAME
    rows = read_json(checked(path / "manifest.json", inspect(args.root)["manifest"]))["rows"]
    jp_widths.measure(args.root, path, rows, jp_widths.STYLES, args.model, args.threads, args.retry)
