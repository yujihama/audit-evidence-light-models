"""Reprint training strings with matched punctuation and unprinted gaps at the same position.

An empty slot never has a label. The two images share every other character, face, baseline,
sensor pitch, toner and illumination. Never sample truth or pixels from an evaluation split.
"""

import argparse
import multiprocessing as mp
import random
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .degrade import lost_glyphs
from .japanese import H, W, HERE, HOLD
from .jp_press import pins
from .paper import load_bank
from .reprint import MODES, SIZES, read_inputs, recopy, tile, typefaces
from .sources import FONTS_SHA, checked, digest, dump, read_json
from .styles import PIN, available

N, SEED = 32768, 44710061
JOIN = re.compile(r"([ぁ-ヿ一-鿿]{2,9})([-+.:・/]?)([A-Z0-9].+)")
# Strongest contrast controls first. Retain sparse punctuation and horizontal-stroke negatives.
PAIRS = (
    (":", "."),
    ("", "一"),
    ("・", ":"),
    ("-", ""),
    (",", "."),
    ("/", ""),
    ("ー", ""),
    ("-", "+"),
    (":", ""),
    ("・", ""),
    (".", "・"),
    ("+", ""),
    (",", ""),
    (".", ""),
    (":", "."),
    ("一", "-"),
)
DTYPE = np.dtype(
    [
        ("clean", "u1", (H, W)),
        ("view", "u1", (H, W)),
        ("box", "<i2", (20, 4)),
        ("length", "u1"),
        ("label", "<i2", (20,)),
    ]
)
PAIR = np.dtype([("source", "<i4"), ("twins", DTYPE, 2), ("ok", "?", 2), ("distinct", "?")])


def candidates(rows):
    good = [i for i, r in enumerate(rows) if len(r["text"]) < 19 and JOIN.fullmatch(r["text"])]
    if len(good) < N:
        raise ValueError("Missing source labels")
    return np.random.default_rng(SEED).permutation(good)[:N]


def render(prefix, suffix, marks, face, rng):
    path, _, variation = face
    size = rng.choice(SIZES)
    weight = rng.choice((300, 350, 400, 400, 480, 550, 630, 720))
    axes = tuple(max(lo, min(hi, weight)) if tag == "wght" else d for tag, lo, d, hi in variation)
    items = []
    pen = 0
    gap = rng.choice((0, 0, 0, 0, 0, 1, 2))

    def typeset(chars):
        nonlocal pen
        for char in chars:
            ink, dx, dy, advance = tile(path, size, axes, char)
            if not ink.size:
                return False
            x = max(pen + dx, items[-1][1] + items[-1][0].shape[1] if items else 0)
            items.append((ink, x, dy))
            pen += advance + gap
        return True

    if not typeset(prefix):
        return
    start = max(pen, items[-1][1] + items[-1][0].shape[1]) + 1
    bits = [tile(path, size, axes, c) if c else None for c in marks]
    if any(b is not None and not b[0].size for b in bits):
        return
    width = max(
        [b[0].shape[1] + 2 for b in bits if b] + [round(size * rng.choice((0.42, 0.53, 0.73, 1.0, 1.05)))]
    )
    pen = start + width + 1
    if not typeset(suffix):
        return
    others = items[: len(prefix)], items[len(prefix) :]
    slot = [[(b[0], start + (width - b[0].shape[1]) // 2, b[2])] if b else [] for b in bits]
    all_parts = items + slot[0] + slot[1]
    left = min(x for b, x, y in all_parts)
    top = min(y for b, x, y in all_parts)
    w = max(x + b.shape[1] for b, x, y in all_parts) - left
    h = max(y + b.shape[0] for b, x, y in all_parts) - top
    h2 = rng.randint(18, 29)
    w2 = min(W - 10, round(w * h2 / h * rng.uniform(0.80, 1.07)))
    if w2 < 4 * (len(items) + 1):
        return
    pad = rng.randint(2, min(W - w2 - 1, 19))
    y0 = rng.randint(1, H - h2 - 1)
    outputs = []
    for mid in slot:
        layer = np.zeros((h, w), np.uint8)
        boxes = []
        for b, x, y in others[0] + mid + others[1]:
            x -= left
            y -= top
            r = x + b.shape[1]
            bottom = y + b.shape[0]
            layer[y:bottom, x:r] = np.maximum(layer[y:bottom, x:r], b)
            boxes.append((x, y, r, bottom))
        rc = np.rint(np.asarray(boxes) * np.array([w2 / w, h2 / h] * 2)).astype(np.int32)
        rc += [pad, y0, pad, y0]
        resized = cv2.resize(layer, (w2, h2), interpolation=cv2.INTER_CUBIC if h2 > h else cv2.INTER_AREA)
        a = np.full((H, W), 255, np.uint8)
        a[y0 : y0 + h2, pad : pad + w2] = 255 - resized
        if lost_glyphs(a, 255 - a, rc):
            return
        outputs.append((a, rc))
    if (cv2.absdiff(outputs[0][0], outputs[1][0]) >= 55).sum() < 3:
        return
    return outputs, size, axes


def init(path, rows, table, bank, indices, alphabet):
    global _out, _rows, _table, _bank, _ids, _vocab
    cv2.setNumThreads(1)
    _out = np.load(path, mmap_mode="r+", allow_pickle=False)
    _rows, _table, _bank, _ids = rows, table, bank, indices
    _vocab = {x: i + 1 for i, x in enumerate(alphabet)}


def make(i):
    key = int(_ids[i])
    rng = random.Random(SEED + key * 71)
    row = _out[i]
    row["source"] = key
    left, _, right = JOIN.fullmatch(_rows[key]["text"]).groups()
    pair = PAIRS[i % len(PAIRS)]
    required = set(left + right + "".join(pair))
    faces = [k for k, (_, supported, _) in _table.items() if required.issubset(supported)]
    for _ in range(48):
        face = rng.choice(faces)
        parts = render(left, right, pair, _table[face], rng)
        if parts:
            break
    else:
        raise ValueError("Could not typeset matched controls")
    items, size, axes = parts
    mode = rng.choice(MODES)
    material = _bank[rng.randrange(len(_bank))]
    for m, (clean, boxes) in enumerate(items):
        t = left + pair[m] + right
        if len(boxes) != len(t) or len(t) > 20:
            raise ValueError("Unaligned slot")
        sample = row["twins"][m]
        sample["length"] = len(t)
        sample["label"][: len(t)] = [_vocab[c] for c in t]
        sample["box"][: len(t)] = boxes
        sample["clean"] = clean
        view, sig = recopy(clean, mode, SEED * 5 + key, material)
        sample["view"] = view
        row["ok"][m] = not lost_glyphs(clean, sig, boxes)
    a, b = row["twins"]["view"]
    row["distinct"] = int((cv2.absdiff(a, b) >= 32).sum()) >= 3
    return dict(
        source=key,
        pair=pair,
        face=face,
        size=size,
        axes=axes,
        mode=mode,
        ok=row["ok"].tolist(),
        distinct=bool(row["distinct"]),
    )


def eligible(arr):
    return arr["ok"].all(1) & arr["distinct"]


def build(root, workers):
    rows, alphabet, names, gpin = read_inputs(root)
    table = typefaces(names, alphabet)
    extra = available(root.parent / "styles", alphabet)
    if set(table) & set(extra) or set(extra) & set().union(*HOLD.values()):
        raise ValueError("Unverified font overlap")
    table.update(extra)
    ref = read_json(HERE / "paper.lock.json")["sha256"]
    bank = load_bank(HERE / "material_bank", ref)
    folder = root / "marks"
    folder.mkdir(exist_ok=False)
    ix = candidates(rows)
    raw = folder / "pairs.npy"
    data = np.lib.format.open_memmap(raw, mode="w+", dtype=PAIR, shape=(N,))
    refs = []
    with mp.get_context("fork").Pool(
        workers, initializer=init, initargs=(raw, rows, table, bank, ix, alphabet)
    ) as pool:
        for r in pool.imap(make, range(N), chunksize=64):
            refs.append(r)
            if len(refs) % 4096 == 0:
                print(len(refs), N, flush=True)
    data.flush()
    valid = eligible(data)
    if not np.array_equal(data["source"], ix) or len(set(ix)) != N:
        raise ValueError("Wrong training order")
    dump(folder / "views.json", refs)
    metadata = dict(
        seed=SEED,
        originals=pins(),
        geometry=gpin,
        fonts=FONTS_SHA,
        styles=PIN,
        paper=ref,
        faces=list(table),
        pairs=N,
        accepted=int(valid.sum()),
        missing=(~data["ok"]).sum(axis=0).tolist(),
        indistinct=int((~data["distinct"]).sum()),
        contrasts=Counter("|".join(r["pair"]) for r, ok in zip(refs, valid, strict=True) if ok),
        sha256=digest(raw),
        views=digest(folder / "views.json"),
    )
    dump(folder / "input.json", metadata)
    print("pin", digest(folder / "input.json"), metadata["accepted"], flush=True)


def load(root):
    folder = root / "marks"
    pin = read_json(HERE / "jp_marks.lock.json")["sha256"]
    info = read_json(checked(folder / "input.json", pin))
    checked(folder / "views.json", info["views"])
    arr = np.load(checked(folder / "pairs.npy", info["sha256"]), mmap_mode="r", allow_pickle=False)
    if (
        info["originals"] != pins()
        or info["fonts"] != FONTS_SHA
        or info["styles"] != PIN
        or info["paper"] != read_json(HERE / "paper.lock.json")["sha256"]
        or info["geometry"] != read_json(HERE / "geometry.lock.json")["sha256"]
        or info["seed"] != SEED
        or info["pairs"] != N
        or arr.dtype != PAIR
        or arr.shape != (N,)
        or info["accepted"] != int(eligible(arr).sum())
    ):
        raise ValueError("Unexpected punctuation source")
    return arr, pin


def audit(root, refs):
    """Include every variant in the text and pixel exclusions, even pairs rejected for weak signal."""
    from .japanese import sha_pixels
    from field_audit.evidence import norm

    arr, pin = load(root)
    rows = read_json(root / "marks" / "views.json")
    alphabet = (root / "print_kd" / "chars.txt").read_text(encoding="utf8")
    if len(rows) != N or not np.array_equal(arr["source"], candidates(refs)):
        raise ValueError("Unmatched print origins")
    texts = set()
    pixels = set()
    for i, (raw, r) in enumerate(zip(arr, rows, strict=True)):
        key = int(raw["source"])
        if (
            key != r["source"]
            or tuple(r["pair"]) != PAIRS[i % len(PAIRS)]
            or r["face"] in set().union(*HOLD.values())
        ):
            raise ValueError("Incorrect matching reference or held face")
        left, _, right = JOIN.fullmatch(refs[key]["text"]).groups()
        for token, child in zip(r["pair"], raw["twins"], strict=True):
            text = left + token + right
            if text != "".join(alphabet[u - 1] for u in child["label"][: child["length"]]):
                raise ValueError("Inconsistent punctuation label")
            texts.add(norm(text))
            pixels.add(sha_pixels(child["clean"]))
    return (
        texts,
        pixels,
        dict(
            input=pin, source_rows=N, texts=len(texts), clean=len(pixels), eligible=int(eligible(arr).sum())
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    build(**vars(p.parse_args()))
