"""Single-slot counterfactuals from the registered training ledger, with shared noise and neighbour pixels."""

import argparse
from collections import Counter
import multiprocessing as mp
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw

from field_audit.corpus import face
from field_audit.image import CHARS
from field_audit.synth import fonts
from field_audit.vision import prepare
from . import cache
from .degrade import simulate
from .microprint import uncertain
from .paper import load_bank
from .sources import FONTS_SHA, RISK_SHA, digest, checked, dump, read_json, risk_sources, pixels

HERE = Path(__file__).resolve().parent
SEED = 81271229
N = 65536
GROUPS = ("0O", "1I", ",.", "+-", "08", "B8", "S5", "Z2", "69", "17", "6G")
MODES = ("clean", "clean", "clean", "camera", "camera", "copy", "fax", "fax_jpeg", "pale", "draft")


def templates(folder):
    pools = {key: [] for key in ("id", "amount", "account")}
    for doc, truth in risk_sources(folder):
        pixels(folder, doc)
        for spec in doc["pages"][0]["fields"]:
            t = truth[spec["id"]]
            if spec["kind"] in pools and not t["control"] and t["text"] and not (set(t["text"]) - set(CHARS)):
                pools[spec["kind"]].append(t["text"])
    if not all(pools.values()):
        raise ValueError("Empty field pool")
    return pools


def challenge(r, pools):
    """Start from a training example. Preserve neighbours and the location of the ambiguous glyph."""
    group = r.choice(("0O",) * 9 + ("1I",) * 5 + (",.",) * 10 + ("+-",) * 2 + GROUPS[4:])
    if group == ",.":
        text = r.choice(pools["amount"])
        if len(text.lstrip("-")) < 2:
            text += "00"
        slots = [i for i, c in enumerate(text) if c in group]
        if not slots or r.randrange(3) == 0:
            at = len(text) - r.randint(1, min(len(text.lstrip("-")) - 1, 4))
            text = text[:at] + "," + text[at:]
        else:
            at = r.choice(slots)
        if r.randrange(2):
            text = text.translate(str.maketrans(".,", ",."))
    elif group == "+-":
        text = "+" + r.choice(pools["amount"]).lstrip("-")
        at = 0
    else:
        src = "id" if group[1].isalpha() or group[0].isalpha() or r.randrange(2) else "account"
        text = r.choice(pools[src])
        if src == "id" and r.randrange(3) == 0:
            text = text.replace("/", "").replace("-", "")
        at = r.choice([i for i, c in enumerate(text) if c.isalnum()])
    labels = tuple(text[:at] + c + text[at + 1 :] for c in group)
    if len(text) > 24 or any(set(t) - set(CHARS) for t in labels):
        raise ValueError("Unsupported glyph")
    return labels, at, group


def render_pair(labels, at, path, size):
    """Place each neighbour once. An alternate cannot change the kerning of the other characters."""
    if len(labels) != 2 or [i for i, (x, y) in enumerate(zip(*labels, strict=True)) if x != y] != [at]:
        raise ValueError("Expected one and only one letter change")
    f = face(path, size)
    advances = [float(f.getlength(c)) for c in labels[0]]
    advances[at] = max(f.getlength(t[at]) for t in labels)
    starts = np.cumsum([0] + advances[:-1]) + 10
    box = np.array([f.getbbox(c) for c in set("".join(labels))])
    y = int(10 - box[:, 1].min())
    h = int(y + box[:, 3].max() + 10)
    w = round(sum(advances)) + 25
    canvas = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(canvas)
    boxes = np.zeros((len(starts), 4), dtype=np.int32)
    for j, c in enumerate(labels[0]):
        if j == at:
            continue
        x = round(starts[j])
        draw.text((x, y), c, fill=0, font=f)
        boxes[j] = np.asarray(f.getbbox(c)) + [x, y, x, y]
    for text in labels:
        out = canvas.copy()
        c = text[at]
        x = round(starts[at] + 0.5 * (advances[at] - f.getlength(c)))
        ImageDraw.Draw(out).text((x, y), c, fill=0, font=f)
        boxes[at] = np.asarray(f.getbbox(c)) + [x, y, x, y]
        if np.any(boxes < 0) or np.any(boxes[:, 2] > w) or np.any(boxes[:, 3] > h):
            raise ValueError("Unbounded print")
        yield np.array(out), boxes.copy()


def exposure(i, pools, paths, bank):
    r = random.Random(SEED + i)
    labels, at, group = challenge(r, pools)
    style, path, size = r.choice(MODES), r.choice(paths), r.randint(16, 34)
    material = bank[r.randrange(len(bank))]
    mode = r.choice(("original",) * 6 + ("padded", "binary"))
    pair = np.zeros(2, dtype=cache.DTYPE)
    for j, (gray, boxes) in enumerate(render_pair(labels, at, path, size)):
        if style == "clean":
            noisy, delta = gray, 255 - gray
        else:
            noisy, delta = simulate(gray, style, SEED + N + i, material)
        _, ink, _ = prepare(noisy, 0)
        support = cache.visible(ink, delta, mode)
        bad = uncertain(gray, support, boxes)
        cache.pair(pair[j], ink, 255 - gray, labels[j], boxes, bad, mode)
    diff = cv2.absdiff(*pair["image"])
    indistinct = np.count_nonzero(diff >= 20) < 2 or np.sum(diff) < 190
    if indistinct:
        pair["length"] = -1
        pair["reject"] = 1
        for name in ("label", "center", "reference"):
            pair[name] = 0
    return pair, style, group, int(indistinct)


def init(path, pools, paths, bank):
    global _strips, _args
    cv2.setNumThreads(1)
    _strips = np.load(path, mmap_mode="r+", allow_pickle=False)
    _args = pools, paths, bank


def write(i):
    arr, style, group, indistinct = exposure(i, *_args)
    _strips[2 * i : 2 * i + 2] = arr
    return style, group, indistinct, int(arr["reject"].sum())


def make(source, out, workers):
    paths = fonts()
    pools = templates(source)
    sha = read_json(HERE / "paper.lock.json")["sha256"]
    bank = load_bank(HERE / "material_bank", sha)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "strips.npy"
    rows = np.lib.format.open_memmap(path, dtype=cache.DTYPE, mode="w+", shape=(2 * N,))
    styles, groups = Counter(), Counter()
    obscured = identical = 0
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(path, pools, paths, bank)) as pool:
        for n, (style, group, bad, rejected) in enumerate(
            pool.imap_unordered(write, range(N), chunksize=32), 1
        ):
            styles[style] += 1
            groups[group] += 1
            obscured += rejected
            identical += bad
            if n % 4096 == 0:
                print(n, obscured, identical, flush=True)
    rows.flush()
    if np.any(rows["length"] == 0) or int(rows["reject"].sum()) != obscured:
        raise ValueError("Incomplete alternate print")
    ok = (rows["length"].reshape(-1, 2) > 0).all(1)
    valid = rows["label"].reshape(N, 2, -1)[ok]
    if not np.all((valid[:, 0] != valid[:, 1]).sum(axis=1) == 1):
        raise ValueError("Training labels lost their contrast")
    note = out / "input.json"
    dump(
        note,
        dict(
            paper=sha,
            risk=RISK_SHA,
            fonts=FONTS_SHA,
            seed=SEED,
            pairs=N,
            obscured=obscured,
            indistinct=identical,
            eligible=int(ok.sum()),
            styles=dict(sorted(styles.items())),
            groups=dict(sorted(groups.items())),
            sha256=digest(path),
        ),
    )
    print("Prepared", int(ok.sum()), digest(note), flush=True)


def load(folder):
    pin = read_json(HERE / "contrast.lock.json")["sha256"]
    data = read_json(checked(folder / "input.json", pin))
    if (
        data["risk"] != RISK_SHA
        or data["fonts"] != FONTS_SHA
        or data["pairs"] != N
        or data["seed"] != SEED
        or data["paper"] != read_json(HERE / "paper.lock.json")["sha256"]
    ):
        raise ValueError("Changed illustration inputs")
    arr = np.load(checked(folder / "strips.npy", data["sha256"]), mmap_mode="r", allow_pickle=False)
    if arr.shape != (2 * N,) or arr.dtype != cache.DTYPE:
        raise ValueError("Invalid print memory")
    return arr, data, pin


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("risk", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    make(a.risk, a.out, a.workers)
