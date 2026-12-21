"""Counterfactual glyph pairs for a context-independent review check."""

import argparse
import multiprocessing as mp
import random
from pathlib import Path

import cv2
import numpy as np

from field_audit.corpus import render
from field_audit.marks import TRAIN_MARKS, verify_sets
from field_audit.pair_check import EXTENDED, H, LABELS, PAIRS, W, patch
from field_audit.synth import fonts
from field_audit.vision import prepare

from .degrade import jpeg, lost_glyphs, simulate
from .paper import load_bank
from .sources import FONTS_SHA, digest, dump, read_json

ROOT = Path(__file__).resolve().parent
COUNT = 65536
VALIDATION = 3072
SEED = 32249941
EXTENDED_COUNT, EXTENDED_VALIDATION, EXTENDED_SEED = 131072, 4096, 41214739
DTYPE = np.dtype([("pixels", "u1", (H, W)), ("label", "u1")])


def recipe(seed):
    rng = random.Random(seed)
    glyphs = rng.choice((PAIRS[0], PAIRS[0], PAIRS[1], PAIRS[2], PAIRS[2]))
    if rng.random() < 0.08:
        glyphs = rng.sample("23456789ABCDEFGHJKLMNPQRSTUVWXYZ/-+", k=2)
    alphabet = rng.choice(
        ("0123456789", "0123456789", "ABCEFGHIJKLMNO0123456789", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789.,-/")
    )
    if glyphs == PAIRS[2]:
        alphabet = rng.choice(("0123456789", "0123456789", "0123456789-,."))
    before = "".join(rng.choices(alphabet, k=rng.randint(0, 5)))
    after = "".join(rng.choices(alphabet, k=rng.randint(1 if len(before) < 2 else 0, 5)))
    if not any(c.isalnum() for c in before + after):
        after += str(rng.randrange(10))
    return before, after, glyphs, rng


def expanded_recipe(seed):
    rng = random.Random(seed)
    kind = rng.random()
    if kind < 0.16:
        glyphs = "0O"
    elif kind < 0.26:
        glyphs = "1I"
    elif kind < 0.40:
        glyphs = ",."
    elif kind < 0.60:
        glyphs = rng.choice(("EF", "5S", "8B", "2Z", "6G", "38", "69", "XY", "0D", "79", "-/", "4A", "+-"))
    elif kind < 0.78:
        # A mark and an in-alphabet glyph in exactly the same context. No development marks or test glyphs.
        symbols = "°¨ª¯±²³¶¹¼¾÷”…" + '"' + "';!_" + chr(96)
        glyphs = rng.choice(symbols if rng.random() < 0.65 else TRAIN_MARKS) + rng.choice(",.,.-/:XY0")
    else:
        glyphs = rng.sample(EXTENDED, 2)
    alphabet = rng.choice(
        (
            "0123456789",
            "0123456789,.-",
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-/",
            "A1B2I3O456S7890ZXY",
        )
    )
    before = "".join(rng.choices(alphabet, k=rng.randint(0, 6)))
    after = "".join(rng.choices(alphabet, k=rng.randint(0, 6)))
    if len(before + after) < 3 or not any(c.isalnum() for c in before + after):
        after += str(rng.randrange(100, 9999))
    return before, after, glyphs, rng


def image_pair(gray, material, seed, mode):
    if mode != "native":
        return simulate(gray, mode, seed, material)
    rng = np.random.default_rng(seed)
    h, w = gray.shape
    sh, sw = round(h * rng.uniform(0.34, 0.73)), round(w * rng.uniform(0.68, 1.02))
    low = cv2.resize(255 - gray, (sw, sh), interpolation=cv2.INTER_AREA)
    z = cv2.GaussianBlur(low, (3, 3), rng.uniform(0.18, 0.57))
    v = ((z + rng.normal(0, 4.8, z.shape)) > rng.uniform(63, 121)).astype(np.uint8) * 255
    high = cv2.resize(v, (w, h), interpolation=cv2.INTER_NEAREST)
    if rng.random() < 0.28:
        high = jpeg(cv2.GaussianBlur(high, (3, 3), rng.uniform(0.44, 0.90)), rng.integers(26, 81))
    return 255 - high, high


def group(i, paths, bank, extended=False):
    seed = (EXTENDED_SEED if extended else SEED) + i
    labels = EXTENDED if extended else LABELS
    pre, suf, alternatives, rng = (expanded_recipe if extended else recipe)(seed)
    path = rng.choice(paths)
    size = rng.randint(15, 36)
    left, top = rng.randint(3, 10), rng.randint(4, 10)
    mode = rng.choice(("native",) * 7 + ("camera", "draft", "fax_jpeg", "pale", "copy"))
    material = bank[rng.randrange(len(bank))]
    scale, shift = rng.randint(21, 26), rng.randint(-2, 2)
    dx = rng.uniform(-2.1, 2.1)
    for ch in alternatives:
        raw, boxes = render(pre + ch + suf, path, size, 464, 62)
        clean = cv2.copyMakeBorder(raw, top, 7, left, 7, cv2.BORDER_CONSTANT, value=255)
        box = boxes[len(pre)] + [left, top, left, top]
        damaged, signal = image_pair(clean, material, seed, mode)
        for im, evidence in ((clean, 255 - clean), (damaged, signal)):
            meta, ink, _ = prepare(im, 0)
            x = (box[0] + box[2]) / 2
            band = cv2.boundingRect((ink > 58).astype(np.uint8))
            x += dx * band[3] / scale
            visible = meta["ink_pixels"] and not lost_glyphs(clean, cv2.min(evidence, ink), [box])
            label = labels.index(ch) if visible and ch in labels else len(labels)
            yield patch(ink, band, x, scale, shift), label


def setup(out, extended):
    global _store, _paths, _bank, _extended
    _extended = extended
    cv2.setNumThreads(1)
    _store = np.load(out / "pairs.npy", mmap_mode="r+", allow_pickle=False)
    _paths = fonts()
    _bank = load_bank(ROOT / "material_bank", read_json(ROOT / "paper.lock.json")["sha256"])


def write_group(i):
    for j, item in enumerate(group(i, _paths, _bank, _extended)):
        _store[4 * i + j] = item
    return i


def generate(out, workers=3, extended=False):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pairs.npy"
    if path.exists():
        raise FileExistsError(path)
    if extended:
        verify_sets(fonts())
    labels = EXTENDED if extended else LABELS
    count, validation = (EXTENDED_COUNT, EXTENDED_VALIDATION) if extended else (COUNT, VALIDATION)
    n = count + validation
    store = np.lib.format.open_memmap(path, mode="w+", dtype=DTYPE, shape=(4 * n,))
    del store
    with mp.get_context("spawn").Pool(workers, initializer=setup, initargs=(out, extended)) as pool:
        for i, j in enumerate(pool.imap(write_group, range(n), chunksize=72)):
            if i != j:
                raise ValueError("Unmatched pair")
            if (i + 1) % 8000 == 0:
                print(i + 1, "twins", flush=True)
    a = np.load(path, allow_pickle=False, mmap_mode="r")
    counts = np.bincount(a["label"][: 4 * count], minlength=len(labels) + 1).tolist()
    meta = dict(
        seed=EXTENDED_SEED if extended else SEED,
        train=4 * count,
        validation=4 * validation,
        alphabet=labels,
        counts=counts,
        fonts_sha256=FONTS_SHA,
        paper=digest(ROOT / "material_bank/paper.json"),
        sha256=digest(path),
    )
    dump(out / "input.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    generate(args.out, args.workers, args.extended)
