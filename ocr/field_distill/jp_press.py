"""A second exposure of each saved Japanese bitmap, with an independent no-ink control."""

import argparse
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .degrade import jpeg, lost_glyphs, simulate
from .japanese import H, HERE, PINS, TRAIN_TYPE, W, faces, original, sha_pixels
from .jp_extra import reference
from .paper import factors, load_bank
from .sources import FONTS_SHA, checked, digest, dump, read_json

SEED = 43175829
MODE = ("halftone", "reprint", "fax", "reprint", "camera", "grayfax", "draft", "halftone", "pale", "carbon")
DTYPE = np.dtype([("view", "u1", (H, W)), ("ok", "?")])
SPLITS = ("train", "extra", "context")


def exposure(clean, mode, seed, record):
    if mode in ("camera", "draft", "pale", "fax"):
        return simulate(clean, mode, seed, record)
    rng = np.random.default_rng(seed)
    h, w = int(rng.integers(12, 27)), int(rng.integers(179, W + 1))
    shade, grain, toner = factors(record, h, w, seed + 753)
    raw = cv2.resize(255 - clean, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    ink = cv2.GaussianBlur(raw, (3, 3), rng.uniform(0.17, 0.57), sigmaY=rng.uniform(0.15, 0.58))
    # Use exactly the same scanner response and nuisance variables for both images.
    contrast = 1 + 0.11 * toner - 0.06 * shade
    noise = rng.normal(0, rng.uniform(0.8, 5.9), (h, w)) * (1 + 0.6 * grain)
    if mode == "carbon":
        old = np.zeros_like(ink)
        old[1:, 1:] = ink[:-1, :-1]
        bg = rng.uniform(193, 237) - 24 * shade + noise
        strength = (0.9 * ink + 0.1 * old) * rng.uniform(0.4, 0.87) * contrast
        image, blank = (z.clip(0, 255).astype(np.uint8) for z in (bg - strength, bg))
    else:
        level = rng.uniform(55, 116) + 11 * shade + 6 * grain + noise
        if mode == "halftone":
            screen = np.array([[-1, 0.43], [1, -0.43]], np.float32)
            sy, sx = rng.integers(0, 2, 2)
            level += rng.uniform(6, 29) * screen[(np.arange(h)[:, None] + sy) % 2, (np.arange(w) + sx) % 2]
        elif mode not in ("reprint", "grayfax"):
            raise ValueError("Unknown printer mode")
        image, blank = (np.uint8(v <= level) * 255 for v in (ink * contrast, 0.0))
    interp = int(rng.choice((cv2.INTER_NEAREST, cv2.INTER_LINEAR))) if mode == "halftone" else cv2.INTER_LINEAR
    if mode == "reprint":
        # A second scanner digitises the printed image with a different sampling pitch.
        h2, w2 = int(rng.integers(17, 33)), int(rng.integers(187, W + 1))
        method = int(rng.choice([cv2.INTER_NEAREST, cv2.INTER_CUBIC]))
        q = int(rng.integers(26, 83))
        dark, response = rng.uniform(7, 29), rng.uniform(0.65, 0.89)

        def capture(a):
            signal = cv2.resize(a, (W, H), interpolation=method)
            plate = cv2.resize(signal, (w2, h2), interpolation=cv2.INTER_AREA)
            return jpeg((response * plate + dark).clip(0, 255).astype(np.uint8), q)

        image, blank = capture(image), capture(blank)
    image, blank = (cv2.resize(v, (W, H), interpolation=interp) for v in (image, blank))
    return image, cv2.subtract(blank, image)


def pins():
    from .jp_train import PIN

    return dict(train=PIN, **{k: read_json(HERE / f"{k}.lock.json")["sha256"] for k in SPLITS[1:]})


def init(folder, arr, labels, table, bank):
    global _out, _images, _truth, _table, _bank
    cv2.setNumThreads(1)
    _out = np.load(folder / "views.npy", mmap_mode="r+", allow_pickle=False)
    _images, _truth, _table, _bank = arr, labels, table, bank


def make(index):
    offset = index
    for name, images, rows in zip(SPLITS, _images, _truth, strict=True):
        if offset < len(rows):
            break
        offset -= len(rows)
    else:
        raise IndexError(index)
    clean = images["clean"][offset]
    expected = rows[offset]
    # Re-render only to recover the same glyph masks. Always augment the saved bitmap.
    again, boxes, meta = (
        original("train", offset, _table) if name == "train" else reference(offset, _table, name == "context")
    )
    if (
        not np.array_equal(again, clean)
        or sha_pixels(clean) != expected["clean_sha256"]
        or meta["text"] != expected["text"]
        or meta["face"] != expected["face"]
    ):
        raise ValueError("Japanese reference bitmap changed")
    seed = SEED + index
    mode = MODE[int(np.random.default_rng(seed + 4171).integers(len(MODE)))]
    view, signal = exposure(clean, mode, seed, _bank[(index * 73 + 71) % len(_bank)])
    ok = not lost_glyphs(clean, signal, boxes)
    _out[index]["view"] = view
    _out[index]["ok"] = ok
    return mode, int(ok)


def build(root, workers):
    folder = root / "press"
    pin = pins()
    paper = read_json(HERE / "paper.lock.json")["sha256"]
    bank = load_bank(HERE / "material_bank", paper)
    arrays, labels = [], []
    for name in SPLITS:
        directory = root / name
        info = read_json(checked(directory / "input.json", pin[name]))
        if info["paper"] != paper or info["parent"] != PINS or info["fonts_sha256"] != FONTS_SHA:
            raise ValueError("Unexpected Japanese source")
        arr = np.load(checked(directory / "lines.npy", info["sha256"]), mmap_mode="r", allow_pickle=False)
        rows = read_json(checked(directory / "originals.json", info["labels"]))
        if arr.dtype != TRAIN_TYPE or arr.shape != (len(rows),):
            raise ValueError("Partial input")
        arrays.append(arr)
        labels.append(rows)
    count = sum(map(len, labels))
    if len({r["clean_sha256"] for rows in labels for r in rows}) != count:
        raise ValueError("Repeated original line")
    table = faces("train")
    folder.mkdir(exist_ok=False)
    path = folder / "views.npy"
    out = np.lib.format.open_memmap(path, mode="w+", dtype=DTYPE, shape=(count,))
    counts, usable = Counter(), Counter()
    # Use shared read-only memory maps on Linux.
    with mp.get_context("fork").Pool(
        workers, initializer=init, initargs=(folder, arrays, labels, table, bank)
    ) as pool:
        for i, (mode, ok) in enumerate(pool.imap(make, range(count), chunksize=64), 1):
            counts[mode] += 1
            usable[mode] += ok
            if i % 8192 == 0:
                print("second exposures", i, "usable", sum(usable.values()), flush=True)
    out.flush()
    if int(out["ok"].sum()) != sum(usable.values()) or sum(counts.values()) != count:
        raise ValueError("Incomplete export")
    obj = dict(
        inputs=pin, paper=paper, lines=count, seed=SEED, modes=counts, eligible=usable, sha256=digest(path)
    )
    dump(folder / "input.json", obj)
    print("Verified", digest(folder / "input.json"), flush=True)


def open_press(root, n):
    pin = read_json(HERE / "press.lock.json")["sha256"]
    folder = root / "press"
    obj = read_json(checked(folder / "input.json", pin))
    if (
        obj["inputs"] != pins()
        or obj["seed"] != SEED
        or obj["lines"] != n
        or obj["paper"] != read_json(HERE / "paper.lock.json")["sha256"]
    ):
        raise ValueError("Unregistered recapture")
    a = np.load(checked(folder / "views.npy", obj["sha256"]), allow_pickle=False, mmap_mode="r")
    if a.dtype != DTYPE or a.shape != (n,) or int(a["ok"].sum()) != sum(obj["eligible"].values()):
        raise ValueError("Invalid second exposures")
    return a, pin


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=5)
    build(**vars(p.parse_args()))
