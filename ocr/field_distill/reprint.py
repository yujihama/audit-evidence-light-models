"""Print existing training transcripts on a second approved face at a different native resolution.

Preserve known labels, inspect every printed glyph against the matched no-ink control, and
use the same accepted positions in the flat-paper and locally generated paper experiments.
"""

import argparse
import multiprocessing as mp
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import ImageFont

from field_audit.image import MODEL
from field_audit.synth import fonts
from .degrade import jpeg, lost_glyphs
from .ink_grid import LINES, load as geometry
from .japanese import H, W, HERE, HOLD, sha_pixels
from .jp_press import SPLITS, pins
from .paper import factors, load_bank
from .sources import checked, digest, dump, read_json, FONTS_SHA

N = 98304
SEED = 12891133
TYPE = np.dtype(
    [
        ("original", "<i4"),
        ("clean", "u1", (H, W)),
        ("paper", "u1", (H, W)),
        ("flat", "u1", (H, W)),
        ("boxes", "<i2", (20, 4)),
        ("ok", "?", 2),
    ]
)
MODES = (
    "matrix",
    "fax",
    "carbon",
    "double",
    "matrix",
    "ghost",
    "fax",
    "copy",
    "faint",
    "double",
    "desk",
    "fax",
)
SIZES = (15, 17, 20, 22, 24, 27, 31, 37, 42)


def read_inputs(root):
    chars, pos, gpin = geometry(root)
    index = read_json(root / "geometry" / "index.json")
    allowed = set(index["faces"])
    held = set().union(*HOLD.values())
    if allowed.intersection(held) or index["fonts"] != FONTS_SHA:
        raise ValueError("Unexpected print faces")
    rows = []
    for name, h in pins().items():
        assert name in SPLITS
        meta = read_json(checked(root / name / "input.json", h))
        rows.extend(read_json(checked(root / name / "originals.json", meta["labels"])))
    if len(rows) != LINES:
        raise ValueError("Missing original labels")
    for r, p in zip(rows, pos[:LINES], strict=True):
        if r["face"] not in allowed or r["text"] != "".join(chars[i - 1] for i in p["label"][: p["length"]]):
            raise ValueError("Reference does not match the original print")
    return rows, chars, index["faces"], gpin


def typefaces(names, chars):
    checked(MODEL / "fonts.json", FONTS_SHA)
    available = {}
    for path in fonts():
        name = Path(path).name
        if name not in names:
            continue
        with TTFont(path, lazy=True) as f:
            cmap = f.getBestCmap()
            support = frozenset(c for c in chars if cmap.get(ord(c)))
            axis = (
                tuple((a.axisTag, a.minValue, a.defaultValue, a.maxValue) for a in f["fvar"].axes)
                if "fvar" in f
                else ()
            )
        available[name] = (path, support, axis)
    if set(available) != set(names):
        raise ValueError("Unverified print typeface")
    return available


def indices():
    # Uniform sample without replacement. A source can contribute at most one new pair.
    return np.random.default_rng(SEED).permutation(LINES)[:N]


@lru_cache(maxsize=64)
def font(path, size, axes):
    f = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)
    if axes:
        f.set_variation_by_axes(list(axes))
    return f


@lru_cache(maxsize=42000)
def tile(path, size, axes, char):
    f = font(path, size, axes)
    mask, (x, y) = f.getmask2(char, mode="L", anchor="ls")
    z = np.asarray(mask, dtype=np.uint8).reshape(mask.size[::-1])
    a, b, w, h = cv2.boundingRect(z)
    ink = z[b : b + h, a : a + w].copy()
    return ink, x + a, y + b, round(f.getlength(char))


def compose(text, face, rng):
    path, _, variation = face
    size = rng.choice(SIZES)
    weight = rng.choice((290, 350, 400, 480, 550, 650, 720))
    axes = tuple(max(lo, min(hi, weight)) if tag == "wght" else default for tag, lo, default, hi in variation)
    parts = []
    pos = 0
    extra = rng.choice((0, 0, 0, 0, 1, 2))
    for char in text:
        blk, dx, y, advance = tile(path, size, axes, char)
        if not blk.size:
            return None
        x = pos + dx
        if parts:
            left = parts[-1][1] + parts[-1][0].shape[1]
            x = max(x, left)
        parts.append((blk, x, y))
        pos += advance + extra
    left = min(x for b, x, y in parts)
    top = min(y for b, x, y in parts)
    width = max(x + b.shape[1] for b, x, y in parts) - left
    height = max(y + b.shape[0] for b, x, y in parts) - top
    if min(width, height) < 2:
        return None
    out = np.zeros((height, width), np.uint8)
    bounds = []
    for b, x, y in parts:
        x -= left
        y -= top
        right, base = x + b.shape[1], y + b.shape[0]
        out[y:base, x:right] = b
        bounds.append((x, y, right, base))
    # Distinct full-size ink masks, with the same font and baseline for punctuation.
    height2 = rng.randint(18, 29)
    width2 = min(W - 10, round(width * height2 / height * rng.uniform(0.81, 1.09)))
    if width2 < 4 * len(text):
        return None
    glyphs = cv2.resize(
        out, (width2, height2), interpolation=cv2.INTER_CUBIC if height2 > height else cv2.INTER_AREA
    )
    pad = rng.randint(2, min(W - width2 - 1, 19))
    y0 = rng.randint(1, H - height2 - 1)
    clean = np.full((H, W), 255, np.uint8)
    clean[y0 : y0 + height2, pad : pad + width2] = 255 - glyphs
    boxes = np.rint(np.asarray(bounds) * np.array([width2 / width, height2 / height] * 2)).astype(np.int32)
    boxes += [pad, y0, pad, y0]
    if lost_glyphs(clean, 255 - clean, boxes):
        return None
    return clean, boxes, size, axes


def recopy(clear, mode, seed, material):
    """Identical sensor pitch, exposure and optical changes in the two material arms."""
    rng = np.random.default_rng(seed)
    fax = mode in ("fax", "double", "copy")
    low = mode in ("matrix", "fax", "double")
    h = rng.integers(13, 25) if low else rng.integers(19, 34)
    w = rng.integers(198, 329) if low else rng.integers(230, 378)
    shade, grain, toner = factors(material, h, w, seed + 171)
    x = cv2.resize(255 - clear, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if mode == "ghost":
        x = np.maximum(x, np.roll(x, 1, axis=1) * rng.uniform(0.19, 0.64))
    if mode == "copy" and rng.integers(2):
        x = cv2.dilate(x, np.ones((2, 1), np.uint8))
    f = rng.uniform(0.19, 0.47 if low else 0.59)
    x = cv2.GaussianBlur(x, (3, 3), f, sigmaY=rng.uniform(0.17, 0.52))
    if mode == "matrix":
        period = rng.uniform(2.2, 5.7)
        wave = np.cos(np.arange(h, dtype=np.float32) * 2 * np.pi / period)[:, None]
        x = x * (0.79 + wave * rng.uniform(0.12, 0.36))
    b = rng.normal(0, rng.uniform(1.3, 6.6), (h, w)).astype(np.float32) * (1 + 0.24 * grain)
    # A narrow stripe simulates uneven contact or a fold. It never adds ink.
    row = np.arange(w, dtype=np.float32) - rng.uniform(0, w)
    edge = np.exp(-0.5 * (row / rng.uniform(3, 23)) ** 2)
    contact = 1.0 - edge * rng.uniform(0.12, 0.59)
    x *= contact * np.clip(1 + 0.12 * toner - 0.09 * shade, 0.45, 1.6)
    if fax:
        level = rng.uniform(52, 119) + b + 13 * shade
        a = 255 - 255 * (x > level).astype(np.uint8)
        z = 255 - 255 * (0 > level).astype(np.uint8)
    else:
        low_light = mode in ("carbon", "desk")
        neutral = rng.uniform(181 if low_light else 216, 249)
        gain = rng.uniform(0.31, 0.57) if mode == "faint" else rng.uniform(0.62, 0.97)
        base = neutral + b - shade * (33 if low_light else 13)
        z = np.clip(base, 0, 255).astype(np.uint8)
        a = np.clip(base - x * gain, 0, 255).astype(np.uint8)
    if mode == "double":
        a, z = (
            cv2.resize(t, (int(w * 1.23), int(h * 1.45)), interpolation=cv2.INTER_NEAREST) for t in (a, z)
        )
        a, z = (cv2.GaussianBlur(t, (3, 3), 0.56) for t in (a, z))
    if mode not in ("fax", "copy"):
        q = int(rng.integers(26, 85))
        a, z = jpeg(a, q), jpeg(z, q)
    interp = cv2.INTER_NEAREST if mode in ("fax", "copy") else cv2.INTER_LINEAR
    a, z = (cv2.resize(im, (W, H), interpolation=interp) for im in (a, z))
    return a, cv2.subtract(z, a)


def init(path, rows, table, bank, choice):
    global _out, _rows, _table, _bank, _ids
    cv2.setNumThreads(1)
    _out = np.load(path, mmap_mode="r+", allow_pickle=False)
    _rows, _table, _bank, _ids = rows, table, bank, choice


def alternate(row, table, rng):
    required = set(row["text"])
    names = [k for k, (_, cmap, _) in table.items() if k != row["face"] and required.issubset(cmap)]
    if not names:
        names = [row["face"]]
    for _ in range(32):
        name = rng.choice(names)
        parts = compose(row["text"], table[name], rng)
        if parts is not None and sha_pixels(parts[0]) != row["clean_sha256"]:
            return name, parts
    raise ValueError("Could not typeset every glyph from the original")


def make(i):
    j = int(_ids[i])
    entry = _rows[j]
    row = _out[i]
    style = MODES[i % len(MODES)]
    name, (clean, boxes, size, axis) = alternate(entry, _table, random.Random(SEED + 17 * j))
    row["original"] = j
    row["clean"] = clean
    row["boxes"][: len(boxes)] = boxes
    material = _bank[(23 * i + 11) % len(_bank)]
    for m, (key, profile) in enumerate((("paper", material), ("flat", None))):
        v, sig = recopy(clean, style, SEED * 3 + j, profile)
        row[key] = v
        row["ok"][m] = not lost_glyphs(clean, sig, boxes)
    return dict(
        index=i,
        original=j,
        face=name,
        size=size,
        axes=axis,
        mode=style,
        changed=name != entry["face"],
        clean_sha256=sha_pixels(clean),
        ok=row["ok"].tolist(),
    )


def build(root, workers, additional=False):
    rows, chars, names, gpin = read_inputs(root)
    if additional:
        from .styles import available, PIN

        table = available(root.parent / "styles", chars)
        if set(names).intersection(table) or set(table).intersection(set().union(*HOLD.values())):
            raise ValueError("Repeated font in supplementary treatment")
        names = list(table)
    else:
        table = typefaces(names, chars)
    ppin = read_json(HERE / "paper.lock.json")["sha256"]
    bank = load_bank(HERE / "material_bank", ppin)
    folder = root / ("newstyles" if additional else "newprint")
    folder.mkdir(exist_ok=False)
    choice = indices()
    raw = folder / "prints.npy"
    out = np.lib.format.open_memmap(raw, mode="w+", dtype=TYPE, shape=(N,))
    refs = []
    with mp.get_context("fork").Pool(
        workers, initializer=init, initargs=(raw, rows, table, bank, choice)
    ) as pool:
        for r in pool.imap(make, range(N), chunksize=128):
            refs.append(r)
            if len(refs) % 8192 == 0:
                print(len(refs), N, flush=True)
    out.flush()
    valid = out["ok"].all(axis=1)
    if not np.array_equal(out["original"], choice) or len(set(choice)) != N or len(refs) != N:
        raise ValueError("Lost reference index")
    counts = Counter(r["mode"] for r, keep in zip(refs, valid, strict=True) if keep)
    dump(folder / "views.json", refs)
    obj = dict(
        originals=pins(),
        seed=SEED,
        faces=names,
        geometry=gpin,
        paper=ppin,
        fonts=FONTS_SHA,
        lines=N,
        changed_face=sum(r["changed"] for r in refs),
        accepted=int(valid.sum()),
        modes=counts,
        per_condition=out["ok"].sum(axis=0).tolist(),
        views=digest(folder / "views.json"),
        sha256=digest(raw),
    )
    if additional:
        obj["styles"] = PIN
    dump(folder / "input.json", obj)
    print("pin", digest(folder / "input.json"), obj["accepted"], obj["changed_face"], flush=True)


def load(root, additional=False):
    from .styles import PIN

    name = "newstyles" if additional else "newprint"
    pin = read_json(HERE / (name + ".lock.json"))["sha256"]
    folder = root / name
    obj = read_json(checked(folder / "input.json", pin))
    checked(folder / "views.json", obj["views"])
    a = np.load(checked(folder / "prints.npy", obj["sha256"]), mmap_mode="r", allow_pickle=False)
    if (
        obj["originals"] != pins()
        or obj.get("styles") != (PIN if additional else None)
        or obj["geometry"] != read_json(HERE / "geometry.lock.json")["sha256"]
        or obj["paper"] != read_json(HERE / "paper.lock.json")["sha256"]
        or obj["fonts"] != FONTS_SHA
        or obj["lines"] != N
        or a.dtype != TYPE
        or a.shape != (N,)
        or obj["seed"] != SEED
        or not np.array_equal(a["original"], indices())
        or int(a["ok"].all(1).sum()) != obj["accepted"]
    ):
        raise ValueError("Unregistered alternate print")
    return a, pin


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--additional", action="store_true")
    build(**vars(p.parse_args()))
