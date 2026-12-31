"""Two additional fax and second-generation views, tied to each original Japanese training line."""

import argparse
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np

from .degrade import jpeg, lost_glyphs
from .japanese import H, HERE, SIZES, W, faces, original, sha_pixels
from .paper import factors, load_bank
from .sources import checked, digest, dump, read_json

SEED = 951223
DTYPE = np.dtype([("copies", "u1", (2, H, W)), ("ok", "?", 2)])


def photocopies(gray, seed, material):
    rng = np.random.default_rng(seed)
    h, w = int(rng.integers(11, 26)), int(rng.integers(190, W + 1))
    shade, grain, toner = factors(material, h, w, seed + 7247)
    x = cv2.resize(255 - gray, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    sx, sy = rng.uniform(0.18, 0.56, 2)
    ink = cv2.GaussianBlur(x, (3, 3), sx, sigmaY=sy)
    if rng.random() < 0.2:
        ink = cv2.dilate(ink, np.ones((1, 2), np.uint8))
    cutoff = rng.uniform(54, 116) + shade * 12 + grain * 7 - toner * 8
    dither = rng.uniform(0, 8) * rng.standard_normal((h, w))

    def binary(v):
        edges = np.uint8((v + dither) > cutoff) * 255
        return cv2.resize(edges, (W, H), interpolation=cv2.INTER_NEAREST)

    marked, zero = binary(ink), binary(0.0)
    yield 255 - marked, cv2.subtract(marked, zero)
    # Ink and zero-ink controls go through the identical lens, gain, grain and JPEG encoder.
    sh, sw = int(rng.integers(21, 36)), int(rng.integers(215, 380))
    shade, grain, toner = factors(material, H, W, seed + 8019)
    background = rng.uniform(199, 250) - shade * 13
    if material is None:
        background = np.full((H, W), background, np.float32)
    background += rng.normal(0, rng.uniform(1.0, 5.8), (H, W)) * (1 + 0.4 * grain)
    q = int(rng.integers(25, 88))
    gain = rng.uniform(0.56, 0.94) + 0.085 * toner
    blur = rng.uniform(0.22, 0.78)

    def rescan(a):
        tmp = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA)
        transfer = cv2.resize(tmp, (W, H), interpolation=cv2.INTER_LINEAR)
        signal = cv2.GaussianBlur(transfer, (5, 5), blur)
        return jpeg((background - gain * signal).clip(0, 255).astype(np.uint8), q)

    photo, blank = rescan(marked), rescan(zero)
    yield photo, cv2.subtract(blank, photo)


def setup(out, table, bank, labels):
    global _data, _table, _bank, _labels
    cv2.setNumThreads(1)
    _table, _bank, _labels = table, bank, labels
    _data = np.load(out / "scans.npy", mmap_mode="r+", allow_pickle=False)


def convert(i):
    clean, boxes, row = original("train", i, _table)
    if sha_pixels(clean) != _labels[i]["clean_sha256"] or row["text"] != _labels[i]["text"]:
        raise ValueError("Rendering does not match the training input")
    material = _bank[(41 * i + 13) % len(_bank)] if _bank is not None else None
    for j, (img, signal) in enumerate(photocopies(clean, SEED + i, material)):
        _data["copies"][i, j] = img
        _data["ok"][i, j] = not lost_glyphs(clean, signal, boxes)
    return i


def build(data, out, workers, uniform=False):
    from .jp_train import PIN

    metadata = read_json(checked(data / "input.json", PIN))
    labels = read_json(checked(data / "originals.json", metadata["labels"]))
    bank = None if uniform else load_bank(HERE / "material_bank", metadata["paper"])
    table = faces("train")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "scans.npy"
    a = np.lib.format.open_memmap(path, mode="w+", shape=(SIZES["train"],), dtype=DTYPE)
    with mp.Pool(workers, initializer=setup, initargs=(out, table, bank, labels)) as pool:
        for i, j in enumerate(pool.imap(convert, range(len(a)), chunksize=96)):
            if i != j:
                raise ValueError("Unmatched pair")
            if (j + 1) % 4096 == 0:
                print(j + 1, flush=True)
    a.flush()
    info = dict(
        source=PIN,
        paper=None if uniform else metadata["paper"],
        seed=SEED,
        sha256=digest(path),
        legible=a["ok"].sum(0).tolist(),
    )
    dump(out / "input.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--uniform", action="store_true")
    build(**vars(p.parse_args()))
