"""Recover supervised glyph locations from our own print routine. No OCR predictions enter the labels."""

import argparse
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np

from .japanese import HERE, HOLD, W, H, TRAIN_TYPE, faces, original, sha_pixels
from .jp_extra import reference
from .jp_press import SPLITS, pins
from .jp_singles import DTYPE as GLYPH, N as SINGLES
from .sources import checked, digest, dump, read_json, FONTS_SHA

LINES = 196608
POS = np.dtype([("box", "<i2", (20, 4)), ("label", "<i4", 20), ("length", "<i4")])


def source_pins():
    return {**pins(), "singles": read_json(HERE / "singles.lock.json")["sha256"]}


def read_sources(root):
    """An input is an original array, our synthetic text and face, and its print parameters."""
    raw, labels = [], []
    paper = read_json(HERE / "paper.lock.json")["sha256"]
    for name, pin in source_pins().items():
        single = name == "singles"
        folder = root / name
        info = read_json(checked(folder / "input.json", pin))
        if info["paper"] != paper or info["fonts" if single else "fonts_sha256"] != FONTS_SHA:
            raise ValueError("Unregistered print material")
        truth = read_json(checked(folder / "originals.json", info["labels"]))
        path = folder / ("pairs.npy" if single else "lines.npy")
        array = np.load(checked(path, info["sha256"]), allow_pickle=False, mmap_mode="r")
        if array.dtype != (GLYPH if single else TRAIN_TYPE) or array.shape != (len(truth),):
            raise ValueError("Inconsistent synthetic examples")
        raw.append(array)
        labels.append(truth)
    if sum(map(len, raw[:-1])) != LINES or len(raw[-1]) != SINGLES:
        raise ValueError("Incorrect number of original lines")
    return raw, labels


def check_text(tables, labels):
    record_faces = {r["face"] for group in labels for r in group}
    held = {f for test in HOLD.values() for f in test}
    if not record_faces.issubset(tables) or record_faces.intersection(held):
        raise ValueError("Unknown or reserved training font")
    texts = [row["text"] for group in labels for row in group]
    chars = "".join(sorted(set("".join(texts))))
    if not texts or len(chars) != 3352 or "□" in chars or not all(1 <= len(t) <= 20 for t in texts):
        raise ValueError("Missing characters or ambiguous labels")
    return chars


def init(output, labels, table, chars):
    global _out, _labels, _table, _lookup
    cv2.setNumThreads(1)
    _out = np.load(output, mmap_mode="r+", allow_pickle=False)
    _labels = labels
    _table = table
    _lookup = {c: i for i, c in enumerate(chars, 1)}


def recover(index):
    off = index
    for name, group in zip((*SPLITS, "singles"), _labels, strict=True):
        if off < len(group):
            break
        off -= len(group)
    else:
        raise IndexError(index)
    record = group[off]
    text = record["text"]
    if name == "singles":
        boxes = np.array([record["box"]], np.int32)
    else:
        image, boxes, meta = (
            original("train", off, _table) if name == "train" else reference(off, _table, name == "context")
        )
        if (
            sha_pixels(image) != record["clean_sha256"]
            or meta["face"] != record["face"]
            or meta["text"] != text
        ):
            raise ValueError("Lost correspondence to saved original")
    if (
        boxes.shape != (len(text), 4)
        or np.any(boxes[:, :2] < 0)
        or np.any(boxes[:, 2:] > [W, H])
        or np.any(boxes[:, 2:] <= boxes[:, :2])
    ):
        raise ValueError("Malformed glyph geometry")
    row = _out[index]
    row["label"][: len(text)] = [_lookup[c] for c in text]
    row["length"] = len(text)
    row["box"][: len(text)] = boxes
    return len(text)


def build(root, workers):
    raw, labels = read_sources(root)
    table = faces("train")
    chars = check_text(table, labels)
    folder = root / "geometry"
    folder.mkdir(exist_ok=False)
    (folder / "chars.txt").write_bytes(chars.encode("utf-8"))
    path = folder / "glyphs.npy"
    array = np.lib.format.open_memmap(path, mode="w+", dtype=POS, shape=(LINES + SINGLES,))
    # Fork shares text and the approved-font table. Each worker writes its own row.
    total = 0
    with mp.get_context("fork").Pool(
        workers, initializer=init, initargs=(path, labels, table, chars)
    ) as pool:
        for count, length in enumerate(pool.imap_unordered(recover, range(len(array)), chunksize=256), 1):
            total += length
            if count % 16384 == 0:
                print(count, len(array), total, flush=True)
    array.flush()
    if np.any(array["length"] <= 0) or np.count_nonzero(array["label"]) != total:
        raise ValueError("Missing supervised glyphs")
    if len(raw) != 4:
        raise ValueError("Partial dataset")
    dump(
        folder / "index.json",
        dict(
            sources=source_pins(),
            alphabet=digest(folder / "chars.txt"),
            labels=digest(path),
            glyphs=total,
            faces=list(table),
            inputs=len(array),
            fonts=FONTS_SHA,
        ),
    )
    print("pin", digest(folder / "index.json"))


def load(root):
    pin = read_json(HERE / "geometry.lock.json")["sha256"]
    folder = root / "geometry"
    info = read_json(checked(folder / "index.json", pin))
    chars = checked(folder / "chars.txt", info["alphabet"]).read_text(encoding="utf-8")
    positions = np.load(checked(folder / "glyphs.npy", info["labels"]), allow_pickle=False)
    if (
        info["sources"] != source_pins()
        or positions.shape != (LINES + SINGLES,)
        or positions.dtype != POS
        or len(chars) != 3352
    ):
        raise ValueError("Unexpected print geometry")
    return chars, positions, pin


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    build(args.root, args.workers)
