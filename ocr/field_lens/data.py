"""Matched substitutions. Change the ink of one glyph, optionally blend the paper statistics."""

import argparse
from collections import Counter
import multiprocessing as mp
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw

from field_audit.corpus import face
from field_audit.illumination import compensate
from field_audit.synth import fonts
from field_audit.vision import prepare
from field_distill.contrast import templates
from field_distill.degrade import jpeg, simulate
from field_distill.paper import load_bank
from field_distill.sources import FONTS_SHA, RISK_SHA, checked, digest, dump, read_json
from .optics import ABSTAIN, H, LABELS, PAIRS, W, tile

SEED = 38921737
TRAIN = 98304
VALIDATION = 4096
HERE = Path(__file__).resolve().parent
MATERIAL = HERE.parent / "field_distill"
PAPER = read_json(MATERIAL / "paper.lock.json")["sha256"]
DTYPE = np.dtype(
    [("views", "u1", (3, 2, H, W)), ("gold", "u1", (2,)), ("visible", "u1", (3,)), ("id", "<u4")]
)
MODES = ("clean", "fax", "fax", "fax", "fax_jpeg", "rescan", "rescan", "copy", "camera", "draft", "pale")


def sibling(r, pools):
    # Use real training neighbors, not the regular ledger grammar as a label.
    pair = r.choice(("0O",) * 5 + ("1I",) * 3 + (",.",) * 6 + ("8B",) * 2 + ("neg",) * 2)
    if pair == ",.":
        src = r.choice(pools["amount"]).replace(",", "").replace(".", "")
        if len(src.lstrip("-")) < 3:
            src = "9" + src.lstrip("-") + "30"
        at = r.randint(int(src.startswith("-")) + 1, len(src) - 1)
        if r.random() < 0.4 and at >= 4:
            loc = r.randint(1, at - 2)
            src = src[:loc] + r.choice(",.") + src[loc:]
            at += 1
        src = src[:at] + "." + src[at:]
    else:
        src = r.choice(pools[r.choice(("id", "id", "account"))])
        if r.randrange(2):
            src = src.replace("/", "").replace("-", "")
        at = r.choice([i for i, c in enumerate(src) if c.isalnum()])
        if pair == "neg":
            pair = "".join(r.sample("2345679ACDEFGHJKLMNPQRSTUVWXYZ-/+:", k=2))
    words = [src[:at] + a + src[at + 1 :] for a in pair]
    return words, at, pair


def render(words, at, path, size, spacing):
    """Identical neighbors for both spellings. The third exposure has an empty slot."""
    if len(words) != 2 or [i for i, (a, b) in enumerate(zip(*words, strict=True)) if a != b] != [at]:
        raise ValueError("Expected a one-slot pair")
    ft = face(path, size)
    gap = max(ft.getlength(text[at]) for text in words)
    pen = 10.0
    poses = []
    for i, c in enumerate(words[0]):
        poses.append(pen)
        pen += (ft.getlength(c) if i != at else gap) + spacing
    base = Image.new("L", (round(pen) + 11, size + 24), 255)
    draw = ImageDraw.Draw(base)
    for i, c in enumerate(words[0]):
        if i != at:
            draw.text((round(poses[i]), size + 6), c, fill=0, font=ft, anchor="ls")
    center = poses[at] + gap / 2
    stack = []
    for text in words:
        page = base.copy()
        letter = text[at]
        ImageDraw.Draw(page).text(
            (round(center - ft.getlength(letter) / 2), size + 6), letter, fill=0, font=ft, anchor="ls"
        )
        stack.append(np.asarray(page))
    stack.append(np.asarray(base))
    return stack, center


def rescan(gray, mode, seed, record):
    if mode == "clean":
        return gray
    marked, _ = simulate(gray, "fax" if mode == "rescan" else mode, seed, record)
    if mode == "rescan":
        r = random.Random(seed + 128)
        h, w = gray.shape
        q = r.uniform(0.61, 0.94)
        low = cv2.resize(marked, (max(1, round(w * q)), max(1, round(h * q))), interpolation=cv2.INTER_AREA)
        soft = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
        marked = jpeg(
            cv2.convertScaleAbs(soft, alpha=r.uniform(0.65, 0.96), beta=r.randrange(6, 30)), r.randint(26, 81)
        )
    return marked


def visible(arr):
    """Reject a pair when either mark disappears or both are visually inseparable."""
    a, b, blank = arr
    for p in (a, b):
        signal = cv2.subtract(blank, p)
        if np.count_nonzero(signal >= 26) < 2 or int(signal.sum()) < 165:
            return False
    diff = cv2.absdiff(a, b)
    return np.count_nonzero(diff >= 22) >= 2 and int(diff.sum()) >= 170


def capture(a, x, h, y):
    meta, ink, _ = prepare(a, 0)
    ink = compensate(a, 0, None, meta, ink)
    band = cv2.boundingRect((ink > 58).astype(np.uint8))
    if band[3] <= 0:
        return np.zeros((H, W), np.uint8)
    return tile(ink, band, x, h, y)


def example(i, pools, paths, bank):
    r = random.Random(SEED + i)
    words, at, pair = sibling(r, pools)
    mode = r.choice(MODES)
    size = r.randint(16, 36)
    scans, x = render(words, at, r.choice(paths), size, r.choice((0, 0, 0, 0, 0.75, 1.5)))
    material = bank[r.randrange(len(bank))]
    target = x + r.uniform(-0.102, 0.102) * size
    h = r.randint(24, 34)
    dy = r.randint(-2, 2)
    item = np.zeros((), dtype=DTYPE)
    item["id"] = i + 1
    item["gold"] = [LABELS.index(c) if c in LABELS else ABSTAIN for c in pair]
    for j, bank_item in enumerate((None, None, material)):
        shot = scans if j == 0 else [rescan(a, mode, SEED + 2_000_000 + i, bank_item) for a in scans]
        patches = np.stack([capture(a, target, h, dy) for a in shot[:2]])
        item["views"][j] = patches
        item["visible"][j] = int(
            visible(shot)
            and np.count_nonzero(cv2.absdiff(*patches) > 24) >= 3
            and all(np.any(patch > 45) for patch in patches)
        )
    return item, mode, pair if pair in PAIRS else "negative"


def init(file, pools, paths, bank):
    global _data, _params
    cv2.setNumThreads(1)
    _data = np.load(file, mmap_mode="r+", allow_pickle=False)
    _params = pools, paths, bank


def store(i):
    item, k, pair = example(i, *_params)
    _data[i] = item
    return k, pair


def build(source, out, workers, smoke=False):
    if workers <= 0:
        raise ValueError("Need a positive worker count")
    pools = templates(source)
    paths = fonts()
    bank = load_bank(MATERIAL / "material_bank", PAPER)
    n = 256 if smoke else TRAIN + VALIDATION
    out.mkdir(parents=True, exist_ok=False)
    file = out / "triples.npy"
    data = np.lib.format.open_memmap(file, mode="w+", dtype=DTYPE, shape=(n,))
    modes = Counter()
    pairs = Counter()
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(file, pools, paths, bank)) as pool:
        for i, (mode, pair) in enumerate(pool.imap_unordered(store, range(n), chunksize=32), 1):
            modes[mode] += 1
            pairs[pair] += 1
            if i % 8192 == 0:
                print("Rendered", i, flush=True)
    data.flush()
    if not np.array_equal(data["id"], np.arange(1, n + 1)):
        raise ValueError("Incomplete matched dataset")
    clean = data["visible"][:, 0].astype(bool)
    used = np.all(data["visible"] > 0, axis=1) & (data["gold"][:, 0] != ABSTAIN)
    meta = dict(
        origins=RISK_SHA,
        paper=PAPER,
        fonts=FONTS_SHA,
        script=digest(Path(__file__)),
        seed=SEED,
        smoke=smoke,
        shape=[H, W],
        pairs=dict(sorted(pairs.items())),
        modes=dict(sorted(modes.items())),
        n=n,
        train=TRAIN if not smoke else 192,
        invalid_clean=int((~clean).sum()),
        eligible=int(used.sum()),
        eligible_train=int(used[: TRAIN if not smoke else 192].sum()),
        valid_per_view=data["visible"].sum(axis=0).tolist(),
        sha256=digest(file),
    )
    dump(out / "input.json", meta)
    print("Material", meta, flush=True)


def load(out, smoke=False):
    pin = read_json(HERE / "training.lock.json")["input"] if not smoke else None
    manifest = out / "input.json"
    info = read_json(checked(manifest, pin) if pin else manifest)
    if (
        info["origins"] != RISK_SHA
        or info["paper"] != PAPER
        or info["fonts"] != FONTS_SHA
        or info["seed"] != SEED
        or info["script"] != digest(Path(__file__))
        or info["smoke"] != smoke
        or info["n"] != (256 if smoke else TRAIN + VALIDATION)
        or info["train"] != (192 if smoke else TRAIN)
    ):
        raise ValueError("Unexpected optical training source")
    data = np.load(checked(out / "triples.npy", info["sha256"]), mmap_mode="r", allow_pickle=False)
    if data.shape != (info["n"],) or data.dtype != DTYPE:
        raise ValueError("Bad patch layout")
    return data, info["train"], digest(manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    build(a.source, a.out, a.workers, a.smoke)
