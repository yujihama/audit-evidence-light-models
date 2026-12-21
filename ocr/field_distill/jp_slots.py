"""Paired punctuation diagnostics on held faces. Vary the centre symbol while preserving neighbours."""

import argparse
import random
from collections import defaultdict
from field_audit.line_review import prepare_line
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .japanese import faces, HOLD, PARENT
from .jp_widths import STYLES, get_font, variants, measure
from .sources import checked, digest, dump, read_json

NAME = "slots_exam"
TOKENS = {
    "gap": "",
    "colon": ":",
    "point": ".",
    "comma": ",",
    "middle": "・",
    "minus": "-",
    "plus": "+",
    "kanji": "一",
}
COUNT = 256
NEGATIVE = 32
SEED = 31212443
SIZES = (15, 17, 20, 26)
# Only the printed text is input. The engine never receives the set of possible marks.
WORDS = "対象 件名 発送 受領 申請 年間 手当 価格 個数 検品 翌期 指定 月額 累計 伝言 番号".split()


def controls(index, table, split):
    group = index % COUNT
    if split not in ("dev", "exam"):
        raise ValueError("Unknown control split")
    path, letters = table[HOLD[split][group % 2]]
    size = SIZES[(group // 2) % 4]
    font = get_font(path, size)
    start_number = 604000 if split == "exam" else 804000
    r = random.Random(SEED + index + (0 if split == "exam" else 117301))
    key = r.choice(WORDS) + r.choice(["", "番号", "別", "表"])
    tail = (
        r.choice(["", "A", "CT"])
        + str(start_number + ((index * 2357 + 313) % 65537))
        + r.choice(["", "円", "件"])
    )
    if set(key + tail + "".join(TOKENS.values())) - set(letters):
        raise ValueError("Unsupported fixed control glyph")
    w = round(font.getlength(key))
    span = max(round(font.getlength(c)) for c in TOKENS.values())
    span += r.randint(0, 2)
    width = w + span + round(font.getlength(tail)) + 10
    h = round(size * 1.75)
    y = round(size * 1.20)
    base = Image.new("L", (width, h), 255)

    def draw(img, pos, text):
        ImageDraw.Draw(img).text((pos, y), text, font=font, fill=10, anchor="ls")

    if index < COUNT:
        draw(base, 5, key)
        draw(base, 5 + w + span, tail)
    noise = SEED * 31 + index + start_number
    condition = (group // 8) % 4
    for i, (mode, token) in enumerate(TOKENS.items()):
        image = base.copy()
        if token and index < COUNT:
            draw(image, 5 + w + (span - round(font.getlength(token))) // 2, token)
        if index >= COUNT:
            # Corresponding no-ink controls have different background rows.
            ImageDraw.Draw(image).line([(0, i % 2), (width - 1, i % 2)], fill=105 + (i * 17) % 130, width=1)
        pixels = np.array(image)
        if index < COUNT and (pixels[0].min() < 100 or pixels[-1].min() < 100 or pixels[:, -1].min() < 100):
            raise ValueError("Clipped control")
        raster = tuple(variants(pixels, noise if index < COUNT else noise + i))[condition]
        yield (
            dict(
                index=index,
                mode=mode,
                style="held",
                kind=STYLES[condition],
                size=size,
                face=HOLD[split][group % 2],
                text=(key + token + tail if index < COUNT else ""),
                path=f"{index:03d}-{mode}.png",
            ),
            raster,
        )


def generate(root):
    table = faces("exam")
    folder = root / NAME
    folder.mkdir(exist_ok=False)
    rows = []
    for j in range(COUNT + NEGATIVE):
        for rec, pixels in controls(j, table, "exam"):
            path = folder / rec["path"]
            if not cv2.imwrite(str(path), pixels):
                raise OSError("Failed control raster")
            h = digest(path)
            rows.append(dict(**rec, sha256=h))
    dump(folder / "manifest.json", dict(seed=SEED, tokens=TOKENS, rows=rows))


def collisions(by_key):
    """All printed controls stay in the denominator, even after a mark vanishes."""
    buckets = defaultdict(list)
    for (index, mode), raster in by_key.items():
        buckets[index, raster].append(mode)
    ties = [dict(index=index, modes=modes) for (index, _), modes in buckets.items() if len(modes) > 1]
    return dict(
        ties=ties,
        groups=len({t["index"] for t in ties}),
        rows=sum(len(t["modes"]) for t in ties),
        unavoidable=sum(len(t["modes"]) - 1 for t in ties),
    )


def inspect(root):
    folder = root / NAME
    obj = read_json(folder / "manifest.json")
    data = obj["rows"]
    if (
        obj["seed"] != SEED
        or obj["tokens"] != TOKENS
        or len(data) != (COUNT + NEGATIVE) * len(TOKENS)
        or len({r["text"] for r in data if r["text"]}) != COUNT * len(TOKENS)
        or {r["face"] for r in data} != set(HOLD["exam"])
    ):
        raise ValueError("Unexpected control structure")
    raw, rescaled = {}, {}
    for i, r in enumerate(data):
        key, slot = divmod(i, len(TOKENS))
        if r["index"] != key or r["mode"] != tuple(TOKENS)[slot] or bool(r["text"]) != (key < COUNT):
            raise ValueError("Broken punctuation pairing")
        path = checked(folder / r["path"], r["sha256"])
        if r["text"]:
            raw[key, r["mode"]] = r["sha256"]
            crop = prepare_line(
                cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            )
            rescaled[key, r["mode"]] = crop.tobytes()
    return dict(
        manifest=digest(folder / "manifest.json"),
        groups=COUNT,
        blank=NEGATIVE,
        slots=len(TOKENS),
        rendered=collisions(raw),
        input=collisions(rescaled),
        faces=sorted(HOLD["exam"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=("exam",))
    p.add_argument("--retry", action="store_true")
    p.add_argument("--model", type=Path, default=PARENT)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    directory = a.root / NAME
    measure(
        a.root,
        directory,
        read_json(directory / "manifest.json")["rows"],
        tuple(TOKENS),
        a.model,
        a.threads,
        a.retry,
    )
