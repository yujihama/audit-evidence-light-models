"""Pair an isolated glyph with the otherwise identical empty ruled cell. Training faces only."""

import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .degrade import lost_glyphs, simulate
from .japanese import H, W, HERE, PINS, faces, parent, sha_pixels
from .jp_widths import get_font
from .paper import load_bank
from .sources import FONTS_SHA, checked, digest, dump, read_json

SEED = 14573903
N = 16384
CHARACTERS = "一二三四五六七八九十百千万上下中大小日月年月円正負金額計数年月全書有無工口人入目川日品ロカエアツソシンフタニイハー〇0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-+:.,/%()・、。"
MODES = ("paper", "paper", "paper", "camera", "copy", "pale", "draft", "fax_jpeg")
DTYPE = np.dtype([("clean", "u1", (H, W)), ("view", "u1", (H, W)), ("empty", "u1", (H, W)), ("label", "i4")])


def borders(r):
    a = np.full((H, W), 255, np.uint8)
    slope = r.randint(-5, 5)
    ink = r.randint(0, 159)
    left = r.randint(0, 3)
    width = r.randint(40, W - left)
    v = r.randrange(6)
    for top in (True, False):
        if v == 0 or v == 1 + int(top):
            continue
        y = r.choice([-1, 0, 1, 2, 3]) if top else H - r.choice([0, 1, 2, 3, 4])
        cv2.line(a, (left, y), (left + width - 1, y + slope), ink, r.choice([1, 1, 2]), cv2.LINE_AA)
    if v == 5:
        cv2.line(a, (left, 0), (left + 1, H - 1), ink, 1, cv2.LINE_AA)
    return a


def build(root):
    cv2.setNumThreads(1)
    d = root / "singles"
    d.mkdir(exist_ok=False)
    table = faces("train")
    alphabet = parent()
    pin = read_json(HERE / "paper.lock.json")["sha256"]
    bank = load_bank(HERE / "material_bank", pin)
    mapping = {
        name: "".join(dict.fromkeys(c for c in CHARACTERS if c in chars)) for name, (_, chars) in table.items()
    }
    path = d / "pairs.npy"
    pairs = np.lib.format.open_memmap(path, mode="w+", dtype=DTYPE, shape=(N,))
    hashes = set()
    audit = []
    refused = 0
    for i, row in enumerate(pairs):
        r = random.Random(SEED + i)
        for attempt in range(128):
            name = r.choice(list(table))
            text = r.choice(mapping[name])
            font = get_font(table[name][0], r.randint(13, 28))
            x1, y1, x2, y2 = font.getbbox(text)
            w, h = x2 - x1, y2 - y1
            if not (w and h and h <= H - 2):
                continue
            x = r.randint(5, r.choice([15, 72, 310]))
            y = r.randint(max(1, (H - h) // 2 - 3), min((H - h) // 2 + 3, H - h - 1))
            a = Image.new("L", (W, H), 255)
            ImageDraw.Draw(a).text((x - x1, y - y1), text, fill=r.randint(0, 52), font=font)
            clean = np.array(a)
            sha = sha_pixels(clean)
            if sha in hashes:
                continue
            rule = borders(r)
            view, negative = np.minimum(clean, rule), rule
            mode = r.choice(MODES)
            if mode != "paper":
                kwargs = (mode, SEED + 1000 * i + attempt, bank[(31 * i + 7) % len(bank)])
                view, _ = simulate(view, *kwargs)
                negative, _ = simulate(rule, *kwargs)
            box = [[x, y, x + w, y + h]]
            evidence = cv2.subtract(negative, view)
            if lost_glyphs(clean, evidence, box) or int(evidence.max()) < 50:
                refused += 1
                continue
            hashes.add(sha)
            row["clean"], row["view"], row["empty"] = clean, view, negative
            row["label"] = alphabet.index(text) + 1
            audit.append(dict(face=name, text=text, mode=mode, box=box[0], clean_sha256=sha))
            break
        else:
            raise ValueError("No visible isolated glyph")
    pairs.flush()
    dump(d / "originals.json", audit)
    meta = dict(
        lines=N,
        seed=SEED,
        rejected=refused,
        distribution=Counter(r["text"] for r in audit),
        parent=PINS,
        fonts=FONTS_SHA,
        paper=pin,
        sha256=digest(path),
        labels=digest(d / "originals.json"),
    )
    dump(d / "input.json", meta)
    print("Pairs", len(hashes), "unreadable attempts", refused, "pin", digest(d / "input.json"))


def load(root):
    d = root / "singles"
    pin = read_json(HERE / "singles.lock.json")["sha256"]
    item = read_json(checked(d / "input.json", pin))
    rows = read_json(checked(d / "originals.json", item["labels"]))
    a = np.load(checked(d / "pairs.npy", item["sha256"]), mmap_mode="r", allow_pickle=False)
    alphabet = parent()
    if (
        item["parent"] != PINS
        or item["fonts"] != FONTS_SHA
        or item["paper"] != read_json(HERE / "paper.lock.json")["sha256"]
        or item["seed"] != SEED
        or item["lines"] != N
        or a.dtype != DTYPE
        or len(rows) != N
        or a.shape != (N,)
        or any(alphabet.index(r["text"]) + 1 != k for r, k in zip(rows, a["label"], strict=True))
    ):
        raise ValueError("Unregistered isolated character controls")
    return a, pin


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
