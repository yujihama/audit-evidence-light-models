"""Reprint the exact training assignments of field_lens at each glyph's natural advance.

The two widths may differ. Use a separate no-ink exposure per spelling and compare
the two isolated marks after recentering. A moving right neighbor is not evidence.
"""

import argparse
from collections import Counter
import multiprocessing as mp
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw

from field_audit.corpus import face
from field_audit.synth import fonts
from field_distill.contrast import templates
from field_distill.paper import load_bank
from field_distill.sources import checked, digest, dump, read_json
from field_lens import data as fixed
from field_lens.optics import ABSTAIN, LABELS, PAIRS

HERE = Path(__file__).resolve().parent
FIXED = "cc64cb9b48ce85bd4b88342fafb3868cfc04b3775996ff08265720b39d7554ba"


def reflow(words, at, path, size, spacing):
    if len(words) != 2 or [
        j for j, (a, b) in enumerate(zip(*words, strict=True)) if a != b
    ] != [at]:
        raise ValueError("Need a single substitution")
    ft = face(path, size)
    # Same outer raster, blank margins, rendering per glyph and noise geometry as fixed.render.
    widths = {c: ft.getlength(c) for c in set("".join(words))}
    length = 10.0 + sum(
        (max(widths[a], widths[b]) + spacing) for a, b in zip(*words, strict=True)
    )
    result = []
    for text in words:
        clear = Image.new("L", (round(length) + 11, size + 24), 255)
        draw = ImageDraw.Draw(clear)
        pen = 10.0
        for j, c in enumerate(text):
            if j == at:
                origin = pen
            else:
                draw.text((round(pen), size + 6), c, fill=0, font=ft, anchor="ls")
            pen += widths[c] + spacing
        empty = np.array(clear)
        draw.text((round(origin), size + 6), text[at], fill=0, font=ft, anchor="ls")
        result.append((np.asarray(clear), empty, origin + widths[text[at]] / 2))
    return result


def legible(signals):
    if len(signals) != 2:
        raise ValueError("Need both marks")
    if any(np.count_nonzero(a >= 26) < 2 or int(a.sum()) < 165 for a in signals):
        return False
    diff = cv2.absdiff(*signals)
    return np.count_nonzero(diff >= 22) >= 2 and int(diff.sum()) >= 170


def example(i, pools, paths, bank):
    # Preserve draw order from fixed.example, including its subpixel jitter.
    r = random.Random(fixed.SEED + i)
    words, at, pair = fixed.sibling(r, pools)
    mode = r.choice(fixed.MODES)
    size = r.randint(16, 36)
    scans = reflow(words, at, r.choice(paths), size, r.choice((0, 0, 0, 0, 0.75, 1.5)))
    material = bank[r.randrange(len(bank))]
    shift = r.uniform(-0.102, 0.102) * size
    h = r.randint(24, 34)
    dy = r.randint(-2, 2)
    row = np.zeros((), dtype=fixed.DTYPE)
    row["id"] = i + 1
    row["gold"] = [LABELS.index(c) if c in LABELS else ABSTAIN for c in pair]
    for j, item in enumerate((None, None, material)):
        signals = []
        for k, (full, empty, x) in enumerate(scans):
            if j:
                params = mode, fixed.SEED + 2_000_000 + i, item
                full = fixed.rescan(full, *params)
                empty = fixed.rescan(empty, *params)
            # Check only ink that disappears if we remove this glyph. Never compare
            # the two text strips directly because the right neighbors can move.
            signal = cv2.getRectSubPix(
                cv2.subtract(empty, full),
                (2 * size, full.shape[0]),
                (x - 0.5, (full.shape[0] - 1) / 2),
            )
            signals.append(signal)
            row["views"][j, k] = fixed.capture(full, x + shift, h, dy)
        a, b = row["views"][j]
        row["visible"][j] = int(
            legible(signals)
            and np.count_nonzero(cv2.absdiff(a, b) > 24) >= 3
            and a.max() > 45
            and b.max() > 45
        )
    return (
        row,
        mode,
        pair if pair in PAIRS else "negative",
        abs(scans[0][2] - scans[1][2]) > 0.01,
    )


def init(file, pools, paths, bank):
    global _array, _params
    cv2.setNumThreads(1)
    _array = np.load(file, mmap_mode="r+", allow_pickle=False)
    _params = pools, paths, bank


def put(i):
    row, mode, pair, shifted = example(i, *_params)
    _array[i] = row
    return mode, pair, shifted


def build(work, source, workers, smoke=False):
    if workers < 1:
        raise ValueError("Need a worker")
    src = work / "lens/data"
    old = read_json(checked(src / "input.json", FIXED))
    previous, n, pin = fixed.load(src, False)
    assert pin == FIXED and n == fixed.TRAIN
    data = work / ("spacing/smoke/data" if smoke else "spacing/data")
    data.mkdir(exist_ok=False, parents=True)
    out = data / "triples.npy"
    length = 256 if smoke else len(previous)
    arr = np.lib.format.open_memmap(out, dtype=fixed.DTYPE, mode="w+", shape=(length,))
    bank = load_bank(fixed.MATERIAL / "material_bank", fixed.PAPER)
    argv = out, templates(source), fonts(), bank
    counts, modes, moved = Counter(), Counter(), Counter()
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=argv) as pool:
        for i, (mode, pair, shifted) in enumerate(
            pool.imap_unordered(put, range(length), chunksize=32), 1
        ):
            counts[pair] += 1
            modes[mode] += 1
            moved[pair] += int(shifted)
            if i % 8192 == 0:
                print("Reprinted", i, flush=True)
    arr.flush()
    same = all(
        np.array_equal(arr[key], previous[key][:length]) for key in ("id", "gold")
    )
    if not same or not smoke and (old["pairs"] != counts or old["modes"] != modes):
        raise ValueError("Different examples or labels")
    visible = np.all(arr["visible"] > 0, axis=1) & (arr["gold"][:, 0] != ABSTAIN)
    match = np.all(previous["visible"][:length] > 0, axis=1) & visible
    train = 192 if smoke else n
    info = dict(
        fixed=pin,
        seed=fixed.SEED,
        fixed_sha=old["sha256"],
        paper=fixed.PAPER,
        origins=old["origins"],
        script=digest(Path(__file__)),
        original_script=digest(Path(fixed.__file__)),
        smoke=smoke,
        n=length,
        train=train,
        fonts=old["fonts"],
        pairs=dict(sorted(counts.items())),
        modes=dict(sorted(modes.items())),
        width_changed=dict(sorted(moved.items())),
        eligible_train=int(visible[:train].sum()),
        both_layouts=int(match[:train].sum()),
        check_both=int(match[train:].sum()),
        sha256=digest(out),
    )
    dump(data / "input.json", info)
    print(
        "Native widths",
        info["width_changed"],
        info["both_layouts"],
        info["sha256"],
        flush=True,
    )


def load(folder, smoke=False):
    path = folder / "input.json"
    pin = None if smoke else read_json(HERE / "training.lock.json")["input"]
    info = read_json(checked(path, pin) if pin else path)
    if (
        info["fixed"] != FIXED
        or info["smoke"] != smoke
        or info["script"] != digest(Path(__file__))
        or info["original_script"] != digest(Path(fixed.__file__))
        or info["paper"] != fixed.PAPER
        or info["fonts"] != fixed.FONTS_SHA
        or info["origins"] != fixed.RISK_SHA
        or info["seed"] != fixed.SEED
        or info["train"] != (192 if smoke else fixed.TRAIN)
        or info["n"] != (256 if smoke else fixed.TRAIN + fixed.VALIDATION)
    ):
        raise ValueError("Unregistered spacing trial")
    rows = np.load(
        checked(folder / "triples.npy", info["sha256"]),
        mmap_mode="r",
        allow_pickle=False,
    )
    if rows.dtype != fixed.DTYPE or rows.shape != (info["n"],):
        raise ValueError("Invalid patch array")
    return rows, info["train"], digest(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    build(args.work, args.source, args.workers, args.smoke)
