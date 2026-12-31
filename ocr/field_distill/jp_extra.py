"""Additional self-authored originals to cover rare and out-of-context Japanese characters."""

import argparse
import multiprocessing as mp
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .degrade import MODES, lost_glyphs, simulate
from .japanese import HERE, PINS, TRAIN_TYPE, faces, phrase, render, sha_pixels
from .jp_scans import photocopies
from .paper import load_bank
from .sources import FONTS_SHA, digest, dump, read_json

N = 98304
SEED = 78236649
STYLES = (
    "faxscan",
    "rescan",
    "faxscan",
    "rescan",
    "faxscan",
    "rescan",
    "camera",
    "draft",
    "pale",
    "camera",
    "copy",
    "fax_jpeg",
)
NEUTRAL = {"faxscan", "fax", "copy", "fax_jpeg"}


def generate_text(chars, rng, index):
    if index % 5 < 3:
        return phrase("train", rng, chars, random_text=True)
    if index % 5 == 3:
        return phrase("train", rng, chars, random_text=False)
    # Mix kana, ideographs, digits, letters and punctuation with no dependency
    # between token identity and its left/right context.
    sets = [chars, chars[60:]]
    for symbols in (
        "あいうえおかきくけこさしすせそたちつてとふまみむめもらりるれろつんをなにぬねのはへほ",
        "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンー",
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-()/,:.￥",
    ):
        token = "".join(c for c in symbols if c in chars)
        if token:
            sets.append(token)
    return "".join(rng.choice(rng.choice(sets)) for _ in range(rng.randint(5, 15))), "mixed"


def init(folder, table, bank, context=False):
    global _data, _table, _bank, _context
    cv2.setNumThreads(1)
    _data = np.load(folder / "lines.npy", mmap_mode="r+", allow_pickle=False)
    _table, _bank = table, bank
    _context = context


def reference(i, table, context):
    make, draw, series = generate_text, render, SEED
    if context:
        from .jp_context import compose, print_line, SERIES

        make, draw, series = compose, print_line, SERIES
    rng = random.Random(series + i)
    name = rng.choice(list(table))
    path, chars = table[name]
    for _ in range(100):
        text, kind = make(chars, rng, i)
        if not set(text).issubset(chars) or len(text) > 19:
            continue
        line = draw(path, text, rng)
        if line is not None:
            break
    else:
        raise ValueError("Cannot generate clean reference")
    clean, boxes = line
    return clean, boxes, dict(text=text, kind=kind, face=name)


def create(i):
    series = SEED
    if _context:
        from .jp_context import SERIES

        series = SERIES
    clean, boxes, meta = reference(i, _table, _context)
    mode = STYLES[i % len(STYLES)]
    row = _data[i]
    row["clean"] = clean
    for j, key in enumerate(("paper", "uniform")):
        material = _bank[(i * 53 + 97) % len(_bank)] if j == 0 else None
        seed = 2 * series + i
        if mode in MODES:
            img, signal = simulate(clean, mode, seed, material)
        else:
            stages = photocopies(clean, seed, material)
            img, signal = next(stages)
            if mode == "rescan":
                img, signal = next(stages)
        row[key] = img
        row["ok"][j] = not lost_glyphs(clean, signal, boxes)
    return dict(
        face=meta["face"], text=meta["text"], kind=meta["kind"], mode=mode, clean_sha256=sha_pixels(clean)
    )


def build(folder, workers, context=False):
    count, series = N, SEED
    if context:
        from .jp_context import SAMPLES, SERIES

        count, series = SAMPLES, SERIES
    table = faces("train")
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paper = read_json(HERE / "paper.lock.json")["sha256"]
    bank = load_bank(HERE / "material_bank", paper)
    path = folder / "lines.npy"
    arr = np.lib.format.open_memmap(path, mode="w+", shape=(count,), dtype=TRAIN_TYPE)
    rows = []
    with mp.Pool(workers, initializer=init, initargs=(folder, table, bank, context)) as pool:
        for i, row in enumerate(pool.imap(create, range(count), chunksize=96)):
            rows.append(row)
            if (i + 1) % 8192 == 0:
                print(i + 1, flush=True)
    arr.flush()
    dump(folder / "originals.json", rows)
    meta = dict(
        lines=len(rows),
        legible=arr["ok"].sum(0).tolist(),
        usable=int(arr["ok"].all(1).sum()),
        modes=Counter(r["mode"] for r in rows),
        distribution=Counter(r["kind"] for r in rows),
        unique=len({r["clean_sha256"] for r in rows}),
        seed=series,
        fonts_sha256=FONTS_SHA,
        faces=list(table),
        parent=PINS,
        paper=paper,
        sha256=digest(path),
        labels=digest(folder / "originals.json"),
    )
    dump(folder / "input.json", meta)
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--context", action="store_true", help="Generate the separate punctuation and glyph set")
    build(**vars(p.parse_args()))
