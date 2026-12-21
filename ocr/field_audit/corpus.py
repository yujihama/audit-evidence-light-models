"""Whole-page fixtures. Only the risk originals can enter field_distill.

A document is rendered twice with identical geometry and content. Production code sees
only manifest.json. Character rectangles and truth are kept in a different file.
"""

import argparse
import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .marks import NOVEL
from .synth import SEEDS, fonts

# Template families do not cross fitting, probability calibration, threshold selection
# and locked evaluation. Each family fixes the column order, row count, pitch and grid.
LAYOUTS = {
    "risk": ("idan", "dain", "aidn", "dian", "iand", "anid"),
    "calibrate": ("andi", "inda", "adin"),
    "tune": ("nadi", "inad", "dnai"),
    "test": ("iadn", "dina", "adni", "nida"),
    "stress": ("aidna", "idna", "dani", "aind"),
    "novel": ("indai", "iidan"),
    "confirm": ("dnia", "naid", "ndai", "niad"),
    "unseen": ("iaind", "diain", "niadi", "idnai"),
    "markdev": ("ainid", "dniia", "nadii"),
}
KINDS = {"i": "id", "d": "date", "a": "amount", "n": "account"}
DEFAULT_DOCS = dict(
    risk=448, calibrate=128, tune=80, test=160, stress=16, novel=34, confirm=256, unseen=64, markdev=48
)


def template(split, index):
    ix = index % len(LAYOUTS[split])
    serial = sum(len(v) for k, v in list(LAYOUTS.items())[: list(LAYOUTS).index(split)]) + ix
    order = LAYOUTS[split][ix]
    return dict(
        name=f"T{serial:02}",
        columns=[KINDS[c] for c in order],
        rows=8 + serial % 4,
        pitch=49 + (serial * 7) % 19,
        margin=33 + 2 * serial,
        grid=ix % 3,
        ix=ix,
    )


def value(rng, kind, n):
    # Different implementation and distributions from the visual trainer.
    if kind == "amount":
        cents = rng.randrange(10 ** rng.randint(4, 10))
        return ("-" if n % 5 == 0 else "") + f"{cents:,}" + (f".{rng.randrange(100):02}" if n % 4 == 1 else "")
    if kind == "date":
        sep = rng.choice(("-", "/", "."))
        return f"{rng.randint(1999, 2045)}{sep}{rng.randint(1, 12):02}{sep}{rng.randint(1, 28):02}"
    if kind == "account":
        s = f"{rng.randrange(10**10):010}"
        return s[:3] + s[3] * 3 + s[6:] if n % 3 == 1 else s
    head = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZOI", k=rng.choice([1, 2, 3])))
    return head + ("/" if n % 3 == 0 else "-") + f"{rng.randrange(10**4):04}" + f"{rng.randrange(10**3):03}"


@lru_cache(maxsize=150)
def face(path, px):
    return ImageFont.truetype(path, px)


def render(text, path, px, maxwidth, height):
    # Use native string layout / kerning and rasterisation at the actual print size.
    font = face(path, px)
    left, t, r, b = font.getbbox(text)
    if r - left > maxwidth:
        return render(text, path, px - 1, maxwidth, height)
    im = Image.new("L", (r - left + 4, b - t + 4), 255)
    ImageDraw.Draw(im).text((2 - left, 2 - t), text, fill=0, font=font)
    boxes = []
    for i, c in enumerate(text):
        dx = round(font.getlength(text[: i + 1]) - font.getlength(c))
        x0, y0, x1, y1 = font.getbbox(c)
        boxes.append([2 - left + dx + x0, 2 - t + y0, 2 - left + dx + x1, 2 - t + y1])
    return np.array(im), np.asarray(boxes, int)


def rotate_box(rect, h):
    x0, y0, x1, y1 = rect
    return [h - y1, x0, h - y0, x1]


def symbol_pair(split, paths, idx, col, row, second, px):
    """Change one mark only. Vary position, font, surrounding letters and digits."""
    from .marks import DEV_MARKS, UNSEEN, support

    symbols = DEV_MARKS if split == "markdev" else UNSEEN
    pair = row // 2
    symbol = symbols[(idx + 4 * pair + 7 * second) % len(symbols)]
    supported = [path for path in paths if ord(symbol) in support(path)]
    gen = random.Random(SEEDS[split] * 10000 + idx * 100 + col * 10 + pair)
    text = (
        "".join(gen.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3))
        + gen.choice("-/")
        + f"{gen.randrange(1000000):06}"
    )
    position = gen.choice((0, 1, 2, 3, 3, 3, 5, 8, 9))
    if row % 2 == 0:
        text = text[:position] + symbol + text[position + 1 :]
    return text, gen.choice(supported), px, "known" if row % 2 else "unknown"


def page(split, idx, paths, *, layout=None, seed=None, rotated=None, value_fn=value, control_fn=symbol_pair):
    if seed is None:
        seed = (SEEDS[split] * 10000) + idx
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    tpl = template(split, idx) if layout is None else layout
    pitch, m = tpl["pitch"], tpl["margin"]
    widths = [dict(id=260, date=235, amount=307, account=252)[k] + m // 2 for k in tpl["columns"]]
    xs = np.cumsum([m] + widths).tolist()
    nrows = tpl["rows"]
    height, width = nrows * pitch + 2 * m, xs[-1] + m
    img = np.full((height, width), 255, np.uint8)
    if tpl["grid"] != 2:
        for row in range(nrows + 1):
            cv2.line(img, (m, m + row * pitch), (xs[-1], m + row * pitch), 128 if tpl["grid"] else 40, 1)
        if tpl["grid"] == 0:
            for x in xs:
                cv2.line(img, (x, m), (x, height - m), 50, 1)
    specs, truth = [], {}
    col_fonts = rng.choices(paths, k=len(widths))
    base_px = rng.randint(21, 31)
    rotate = (split == "stress" and idx % 3 == 0) or (split in ("test", "confirm") and idx % 13 == 1)
    if rotated is not None:
        rotate = rotated
    for row in range(nrows):
        for j, kind in enumerate(tpl["columns"]):
            key = f"r{row + 1}c{j + 1}"
            x, y = xs[j], m + row * pitch
            rect = [x, y, xs[j + 1], y + pitch]
            optional = row == nrows - 1 and j == 0
            txt = value_fn(rng, kind, row + idx) if not optional else ""
            if row == 2 and j == 1:
                txt = truth["r2c2"]["text"]  # same value, different row
            control = None
            if split == "novel" and kind == "id" and row < 6:
                # Matched pairs in an otherwise eligible type. No fixed length or
                # declared alphabet can reveal which one contains the withheld glyph.
                mark = NOVEL[(idx + 3 * (row // 2) + (j > 0) * 7) % len(NOVEL)]
                txt = "AB" + (mark if row % 2 == 0 else "-") + f"{(idx * 31 + (row // 2) * 107 + j):07}"
                control = "unknown" if row % 2 == 0 else "known"
            if split in ("markdev", "unseen") and kind == "id" and row < 8:
                second = j != tpl["columns"].index("id")
                txt, paired_font, paired_px, control = control_fn(split, paths, idx, j, row, second, base_px)
            if split == "stress" and row < 3 and j == 0:
                txt = ("31@76", "8/8-01", "00111100")[row]
                control = ("unknown", "known", "repeat")[row]
                kind = "code"
            if split == "stress" and j == 1 and row == 3:
                txt = ""
                control = "required_blank"
            if split == "risk" and idx % 7 == 0 and row == 5 and j == 0:
                txt = txt[:2] + rng.choice("@#&?") + txt[3:]
                control = "unknown"
            boxes = []
            if txt:
                path = rng.choice(paths) if rng.random() < 0.18 else col_fonts[j]
                px = max(16, base_px + rng.randint(-3, 3))
                if split == "novel" and control:
                    path, px = col_fonts[j], base_px
                if split in ("markdev", "unseen") and control:
                    path, px = paired_font, paired_px
                strip, bounds = render(txt, path, px, widths[j] - 28, pitch)
                hh, ww = strip.shape
                dx = x + (widths[j] - ww - rng.randint(7, 18) if kind == "amount" else rng.randint(6, 25))
                dy = y + (pitch - hh) // 2 + rng.randint(-3, 3)
                img[dy : dy + hh, dx : dx + ww] = strip
                boxes = (bounds + (dx, dy, dx, dy)).tolist()
                if (split == "stress" or (split == "risk" and idx % 9 == 0)) and row == 4 and j == 1:
                    bx, by, ex, ey = boxes[-1]
                    img[by:ey, bx:ex] = 0
                    control = "obscured"
            if rotate:
                rect = rotate_box(rect, height)
                boxes = [rotate_box(b, height) for b in boxes]
            spec = dict(id=key, row=str(row + 1), kind=kind, box=rect, required=not optional)
            if kind == "account":
                spec["length"] = 10  # part of the template, never derived from a prediction
            specs.append(spec)
            truth[key] = dict(text=txt, glyphs=boxes, control=control)
    # Render fax at page scale, including rules and the spaces between cells.
    f = rng.uniform(0.37, 0.63) if split != "stress" else 0.32
    h = int(height * f)
    low = cv2.resize(img, (int(width * 0.81), h), interpolation=cv2.INTER_AREA)
    low = cv2.GaussianBlur(low, (3, 3), rng.uniform(0.26, 0.50))
    low = np.where(low + noise.normal(0, 4, low.shape) < rng.uniform(147, 182), 0, 255).astype(np.uint8)
    fax = cv2.resize(low, (width, height), interpolation=cv2.INTER_NEAREST)
    for version, im in (("clean", img), ("fax", fax)):
        if rotate:
            im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
        yield version, im, specs, truth, tpl, 90 if rotate else 0


def generate(out, split, docs, *, series_seed=None):
    paths = fonts()
    if split in ("novel", "unseen", "markdev"):
        from .marks import verify_sets

        verify_sets(paths)
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    manifest, labels = [], {}
    for i in range(docs):
        seed = None if series_seed is None else series_seed * 10000 + i
        for version, image, specs, truth, tpl, rotation in page(split, i, paths, seed=seed):
            doc = f"{split}-{i:04}-{version}"
            name = f"{doc}.png"
            encoded = cv2.imencode(".png", image)[1].tobytes()
            (out / name).write_bytes(encoded)
            manifest.append(
                dict(
                    id=doc,
                    file=name,
                    sha256=hashlib.sha256(encoded).hexdigest(),
                    pages=[
                        dict(
                            number=1,
                            width=image.shape[1],
                            height=image.shape[0],
                            rotation=rotation,
                            fields=specs,
                        )
                    ],
                )
            )
            labels[doc] = dict(fields=truth, template=tpl["name"], version=version, pair=f"{split}-{i:04}")
    for file, obj in [("manifest", dict(documents=manifest)), ("truth", labels)]:
        (out / (file + ".json")).write_text(
            json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    print(split, len(labels), "pages", sum(len(t["fields"]) for t in labels.values()), "fields", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("split", choices=LAYOUTS)
    parser.add_argument("--docs", type=int)
    args = parser.parse_args()
    generate(args.out, args.split, args.docs or DEFAULT_DOCS[args.split])
