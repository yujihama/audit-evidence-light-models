"""Counterfactual small print on a fractional sampling grid. Only original labels and approved fonts."""

import argparse
import multiprocessing as mp
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from field_audit.corpus import render
from field_audit.image import CHARS, MODEL
from field_audit.synth import fonts
from field_audit.vision import prepare

from . import cache
from .degrade import jpeg, lost_glyphs
from .paper import factors, load_bank
from .sources import FONTS_SHA, checked, digest, dump, read_json
from .variety import minimal_pair

HERE = Path(__file__).resolve().parent
SEED, PAIRS = 19543783, 65536
MODES = ("scan", "scan", "scan", "copied", "jpeg", "mono", "copy")
DIGITS = "0123456789"
ALNUM = DIGITS + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def alternatives(r):
    """Never use a field's expected answer, an account lookup, or an evaluation template."""
    kind = r.choice(("run", "run", "run", "digit", "mixed", "amount", "date", "id"))
    if kind == "mixed":
        return tuple(minimal_pair(r))
    if kind == "date":
        sequence = [
            f"{r.randint(1970, 2060)}",
            f"{r.randint(1, 12):02d}",
            f"{r.randint(1, 28):02d}",
        ]
        if r.randrange(2):
            sequence.reverse()
        v = r.choice("/-.").join(sequence)
        i = r.choice([j for j, c in enumerate(v) if c in DIGITS])
        return v, v[:i] + r.choice(DIGITS.replace(v[i], "")) + v[i + 1 :]
    if kind == "amount":
        value = f"{r.randint(1000, 99999999):,}.{r.randint(0, 99):02d}"
        if r.randrange(2):
            value = value.translate(str.maketrans(",.", ".,"))
        if r.randrange(3) == 0:
            return "-" + value, value
        if r.randrange(2):
            return "-" + value, "+" + value
        return value, value[:-3] + ("," if value[-3] == "." else ".") + value[-2:]
    symbols = r.choice(
        (
            "08",
            "08",
            "06",
            "08",
            "68",
            "38",
            "58",
            "39",
            "17",
            "14",
            "57",
            "69",
            "89",
            "35",
        )
    )
    alphabet = DIGITS
    if kind == "id":
        symbols = r.choice(("0O", "0O", "1I", "1I", "Z2", "B8", "S5", "6G", "P9", "QO", "0D", "-+"))
        alphabet = r.choice((DIGITS, ALNUM, ALNUM))
    left = "".join(r.choices(alphabet, k=r.randint(0, 5)))
    amount = r.choice((1, 1, 2, 2, 3)) if kind == "run" else 1
    right = "".join(r.choices(alphabet, k=r.randint(max(0, 5 - len(left)), 9)))
    return tuple(left + c * amount + right for c in symbols)


def scan(clean, style, factor, ratio, level, seed, material):
    """Occupy a fraction of each scanner pixel, apply the same exposure to the no-ink case."""
    h, w = clean.shape
    rng = np.random.default_rng(seed)
    small = (max(12, round(w * ratio / factor)), max(8, round(h / factor)))
    shade, grain, toner = factors(material, small[1], small[0], seed)
    dark = cv2.resize(255 - clean, small, interpolation=cv2.INTER_AREA).astype(np.float32)
    dark = cv2.GaussianBlur(dark, (3, 3), rng.uniform(0.03, 0.52)) * (1 + 0.1 * toner)
    noise = rng.normal(0, rng.uniform(0.1, 4), dark.shape) * (1 + 0.5 * grain)
    base = 242 - 12 * shade + noise
    response = rng.uniform(0.58, 0.94)
    threshold = level + 9 * shade + noise
    quality = int(rng.integers(23, 76))

    def expose(ink):
        if style in ("scan", "mono", "copied"):
            pix = np.uint8(ink <= threshold) * 255
            if style == "copied":
                pix = jpeg(cv2.GaussianBlur(pix, (3, 3), 0.46), quality)
        elif style in ("jpeg", "copy"):
            pix = jpeg((base - response * ink).clip(0, 255).astype(np.uint8), quality)
        else:
            raise ValueError("Unknown exposure")
        interp = cv2.INTER_NEAREST if style in ("mono", "scan") else cv2.INTER_LINEAR
        return cv2.resize(pix, (w, h), interpolation=interp)

    read = expose(dark)
    return read, expose(np.zeros_like(dark))


def uncertain(clean, signal, boxes):
    if lost_glyphs(clean, signal, boxes):
        return True
    for x, y, r, b in boxes:
        original = clean[y:b, x:r] < 155
        support = original & (signal[y:b, x:r] >= 45)
        if int(support.sum()) < max(2, 0.25 * int(original.sum())):
            return True
    return False


def create(i, paths, bank):
    r = random.Random(SEED + i)
    labels = alternatives(r)
    if (
        len(labels) != 2
        or labels[0] == labels[1]
        or any(not t or len(t) > 24 or set(t) - set(CHARS) for t in labels)
    ):
        raise ValueError("Invalid small-print contrast")
    style = r.choice(MODES)
    path = r.choice(paths)
    # Render at three times print size before sampling the scanner's grid.
    size = r.randint(16, 32)
    scale = 3 * r.choice((1.19, 1.40, 1.55, 1.65, 1.82, 1.93, 2, 2, 2, 2.15, 2.4, 2.55))
    ratio = r.uniform(0.83, 1.15)
    level = r.uniform(70, 129)
    pad = r.randint(7, 24), r.randint(8, 22)
    material = bank[r.randrange(len(bank))]
    view = r.choice(("normal", "normal", "normal", "padded", "binary"))
    out = np.zeros(2, dtype=cache.DTYPE)
    for index, text in enumerate(labels):
        gray, boxes = render(text, path, size * 3, 1070, 170)
        gray = cv2.copyMakeBorder(gray, pad[1], 14, pad[0], 14, cv2.BORDER_CONSTANT, value=255)
        boxes = boxes + [pad[0], pad[1], pad[0], pad[1]]
        h, w = gray.shape
        # Letter positions are not moved by scanner sampling. No new outlines enter the readout.
        noisy, blank = scan(gray, style, scale, ratio, level, SEED + 3 * i, material)
        natural = (max(4, round(w / 3)), max(4, round(h / 3)))
        interp = cv2.INTER_NEAREST if style in ("mono", "scan") else cv2.INTER_AREA
        low = cv2.resize(noisy, natural, interpolation=interp)
        clean = cv2.resize(gray, natural, interpolation=cv2.INTER_AREA)
        box = boxes * np.array([natural[0] / w, natural[1] / h] * 2)
        box[:, :2] = np.floor(box[:, :2])
        box[:, 2:] = np.ceil(box[:, 2:])
        box = box.astype(int)
        _, ink, _ = prepare(low, 0)
        # Recover the no-ink observation with exactly the same interpolation and nuisance values.
        signal = cv2.subtract(cv2.resize(blank, natural, interpolation=interp), low)
        visible = cache.visible(ink, signal, view)
        bad = uncertain(clean, visible, box)
        cache.pair(out[index], ink, 255 - clean, text, box, bad, view)
    identical = np.array_equal(out["image"][0], out["image"][1])
    if identical:
        out["reject"] = 1
        out["length"] = -1
        for col in ("reference", "label", "center"):
            out[col] = 0
    return out, style, identical


def init(path, paths, bank):
    global _samples, _paths, _bank
    cv2.setNumThreads(1)
    _samples = np.load(path, mmap_mode="r+", allow_pickle=False)
    _paths, _bank = paths, bank


def worker(i):
    pair, style, equal = create(i, _paths, _bank)
    _samples[2 * i : 2 * i + 2] = pair
    return style, int(equal), int(pair["reject"].sum())


def build(folder, workers):
    checked(MODEL / "fonts.json", FONTS_SHA)
    from fontTools.ttLib import TTFont

    paths = fonts()
    for path in paths:
        with TTFont(path) as tt:
            if set(ALNUM + "-,./+") - set(map(chr, tt.getBestCmap())):
                raise ValueError("Missing contrast glyph")
    paper = read_json(HERE / "paper.lock.json")["sha256"]
    bank = load_bank(HERE / "material_bank", paper)
    folder.mkdir(parents=True, exist_ok=False)
    file = folder / "strips.npy"
    dest = np.lib.format.open_memmap(file, mode="w+", dtype=cache.DTYPE, shape=(2 * PAIRS,))
    totals = Counter()
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(file, paths, bank)) as pool:
        for i, (mode, same, bad) in enumerate(pool.imap_unordered(worker, range(PAIRS), chunksize=64), 1):
            totals.update([mode])
            totals.update(equal=same, masked=bad)
            if i % 8192 == 0:
                print(i, "/", PAIRS, dict(totals), flush=True)
    dest.flush()
    if (
        int(dest["reject"].sum()) != totals["masked"]
        or int((dest["length"] > 0).sum()) + totals["masked"] != 2 * PAIRS
    ):
        raise ValueError("Incomplete training set")
    dump(
        folder / "input.json",
        dict(
            seed=SEED,
            pairs=PAIRS,
            sha256=digest(file),
            totals=dict(sorted(totals.items())),
            paper=paper,
            fonts_sha256=FONTS_SHA,
            alphabet=CHARS,
        ),
    )
    print("pin", digest(folder / "input.json"), flush=True)


def load(folder):
    pin = read_json(HERE / "microprint.lock.json")["sha256"]
    meta = read_json(checked(folder / "input.json", pin))
    data = np.load(
        checked(folder / "strips.npy", meta["sha256"]),
        mmap_mode="r",
        allow_pickle=False,
    )
    if (
        data.dtype != cache.DTYPE
        or data.shape != (2 * PAIRS,)
        or meta["pairs"] != PAIRS
        or meta["seed"] != SEED
        or meta["paper"] != read_json(HERE / "paper.lock.json")["sha256"]
        or meta["fonts_sha256"] != FONTS_SHA
        or meta["alphabet"] != CHARS
    ):
        raise ValueError("Unregistered small-print data")
    return data, pin


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    build(args.folder, args.workers)
