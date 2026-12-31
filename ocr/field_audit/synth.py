"""Procedural, paired field data. Only the pinned OFL files are accessible to rendering."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .image import CHARS, MODEL

# Distinct document series. No PDF, transcript, previous OCR prediction or OS font input.
SEEDS = dict(
    train=523401,
    dev=824133,
    risk=134807,
    calibrate=419567,
    tune=712339,
    test=975157,
    stress=712930,
    novel=196213,
    confirm=867205,
    unseen=714603,
    markdev=235604,
)
OOV = "@#&?*=<>[]{}!$~"
ALPHABET = CHARS[:-1] + OOV


def fonts():
    import free_fonts
    from fontTools.ttLib import TTFont

    root = Path(os.environ["FONT_DIR"]).resolve(strict=True)
    manifest = json.loads((MODEL / "fonts.json").read_text(encoding="utf-8"))
    allowed = {free_fonts.local(src): src for src, _, lic in free_fonts.FONTS if lic == "OFL-1.1"}
    paths = []
    for name, meta in manifest.items():
        path = (root / name).resolve(strict=True)
        if (
            path.parent != root
            or name not in allowed
            or allowed[name] != meta["source"]
            or meta["license"] != "OFL-1.1"
            or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]
        ):
            raise ValueError(f"Unverified font: {name}")
        with TTFont(path, lazy=True) as font:
            note = font["name"].getDebugName(13) or ""
            if "SIL Open Font License" not in note or "1.1" not in note:
                raise ValueError(f"Missing license: {name}")
            if not all(ord(c) in font.getBestCmap() for c in ALPHABET):
                raise ValueError(f"Missing glyphs: {name}")
        paths.append(str(path))
    if not paths:
        raise ValueError("Empty font manifest")
    return tuple(paths)


@lru_cache(maxsize=64)
def atlas(path, size=42):
    font = ImageFont.truetype(path, size)
    glyphs = {}
    for ch in ALPHABET:
        im = Image.new("L", (size * 2, size * 2))
        ImageDraw.Draw(im).text((size // 2, size), ch, font=font, fill=255, anchor="ls")
        x0, y0, x1, y1 = im.getbbox()
        glyphs[ch] = (np.asarray(im.crop((x0, y0, x1, y1))), x0 - size // 2, y0, round(font.getlength(ch), 2))
    return glyphs


def draw_text(text, path, size=42, spacing=0):
    """Foreground-positive raster and actual per-glyph ink boxes, using baseline positioning."""
    glyphs = atlas(path, size)
    pen = 8.0
    parts = []
    boxes = []
    for ch in text:
        tile, dx, y, advance = glyphs[ch]
        x = max(0, round(pen) + dx)
        h, w = tile.shape
        parts.append((tile, x, y))
        boxes.append([x, y, x + w, y + h])
        pen += max(3.0, advance + spacing)
    boxes = np.array(boxes, np.float32)
    im = np.zeros((size * 2, int(boxes[:, 2].max()) + 8), np.uint8)
    for tile, x, y in parts:
        h, w = tile.shape
        patch = im[y : y + h, x : x + w]
        np.maximum(patch, tile, out=patch)
    left, t = boxes[:, :2].min(0).astype(int)
    r, b = boxes[:, 2:].max(0).astype(int)
    return im[t:b, left:r], boxes - (left, t, left, t)


def make_text(rng, kind=None):
    kind = kind or rng.choice(("amount", "amount", "date", "account", "id", "id", "code", "repeat"))
    if kind == "amount":
        n = rng.randint(0, 10 ** rng.randint(3, 11) - 1)
        s = f"{n:,}" if rng.random() < 0.76 else str(n)
        if rng.random() < 0.38:
            s += f".{rng.randint(0, 99):02d}"
        return rng.choice(("", "", "", "", "-", "+", "")) + s
    if kind == "date":
        sep = rng.choice(("/", ".", "-"))
        return sep.join((str(rng.randint(1980, 2050)), f"{rng.randint(1, 12):02}", f"{rng.randint(1, 28):02}"))
    if kind == "repeat":
        ch = rng.choice("00011122998746")
        return str(rng.randrange(10000)) + ch * rng.randint(2, 6) + str(rng.randrange(10000))
    if kind == "account":
        return "".join(rng.choices("0123456789", k=rng.randint(4, 16)))
    if kind == "id":
        return (
            "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=rng.randint(1, 4)))
            + rng.choice(("", "-", "/"))
            + str(rng.randint(10, 99999))
            + rng.choice(("-", ".", "", "/"))
            + str(rng.randint(10, 999999))
        )
    alphabet = rng.choice(("I1O04A7306B8S5Z2", CHARS[:-1], CHARS[:36], "0123456789,./-+%():"))
    return "".join(rng.choices(alphabet, k=rng.randint(3, 16)))


def degrade(ink, rng, noise, hard=False):
    """Simulate anisotropic fax sampling, binary thresholding and toner changes."""
    h, w = ink.shape
    vh = rng.uniform(0.30, 0.66) if hard else rng.uniform(0.48, 0.92)
    vw = rng.uniform(0.56, 1.04) if hard else rng.uniform(0.80, 1.05)
    small = cv2.resize(ink, (max(1, round(w * vw)), max(1, round(h * vh))), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.65:
        small = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.22, 0.65))
    if rng.random() < 0.88:
        jitter = noise.normal(0, rng.uniform(0, 11), small.shape).astype(np.float32)
        th = rng.uniform(57, 146) if hard else rng.uniform(62, 119)
        small = np.where(small + jitter > th, 255, 0).astype(np.uint8)
    return cv2.resize(small, (w, h), interpolation=rng.choice((cv2.INTER_NEAREST, cv2.INTER_LINEAR)))


def print_pair(rng, noise, paths, flag_erased=False, *, text_fn=make_text):
    """Native kerning with subpixel fax phases. Train punctuation in context and in isolation."""
    from .corpus import render

    kind = rng.choice(("amount", "amount", "date", "id", "account", "code", "repeat", "id"))
    text = text_fn(rng, kind)
    if rng.random() < 0.055:
        i = rng.randrange(len(text))
        text = text[:i] + rng.choice(OOV) + text[i + 1 :]
    gray, boxes = render(text, rng.choice(paths), rng.randint(16, 35), 390, 60)
    left, top = rng.randint(3, 9), rng.randint(3, 9)
    ink = cv2.copyMakeBorder(255 - gray, top, 6, left, 6, cv2.BORDER_CONSTANT)
    centers = boxes[:, [0, 2]].mean(1) + left
    h, w = ink.shape
    small = cv2.resize(
        ink,
        (round(w * rng.uniform(0.69, 0.98)), round(h * rng.uniform(0.35, 0.73))),
        interpolation=cv2.INTER_AREA,
    )
    small = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.23, 0.56))
    binary = small + noise.normal(0, rng.uniform(0, 7), small.shape) > rng.uniform(65, 121)
    fax = cv2.resize(binary.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    bad = rng.random() < 0.06
    if bad:
        a = rng.choice((0, -1, rng.randrange(len(text))))
        x0, y0, x1, y1 = boxes[a]
        fax[top + y0 : top + y1, left + x0 : left + x1] = 255
    elif flag_erased:
        # A mark can disappear completely through sampling, even without deliberate
        # occlusion. Do not reward a decoder for inventing a fully erased glyph.
        occupied = (fax > 0).any(axis=0)
        bad = any(not occupied[left + x0 : left + x1].any() for x0, _, x1, _ in boxes)
    label = "".join(ch if ch in CHARS else "□" for ch in text)
    return [(ink, label, centers, False), (fax, label, centers, bad)]


def make_pair(rng, noise, paths):
    text = make_text(rng)
    if rng.random() < 0.075:
        pos = rng.randrange(len(text))
        text = text[:pos] + rng.choice(OOV) + text[pos + 1 :]
    im, boxes = draw_text(text, rng.choice(paths), spacing=rng.uniform(-1.3, 4.5))
    h = rng.randint(13, 38)
    w = max(4, round(im.shape[1] * h / im.shape[0] * rng.uniform(0.74, 1.15)))
    centers = boxes[:, [0, 2]].mean(1) * w / im.shape[1] + 5
    ink = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    ink = cv2.copyMakeBorder(ink, 4, 4, 5, 5, cv2.BORDER_CONSTANT)
    if rng.random() < 0.31:
        ink = cv2.dilate(ink, np.ones((rng.randint(1, 2), rng.randint(1, 2)), np.uint8))
    if rng.random() < 0.25:
        ink = cv2.GaussianBlur(ink, (3, 3), rng.uniform(0.3, 0.94))
    label = "".join(ch if ch in CHARS else "□" for ch in text)
    fax = degrade(ink, rng, noise, hard=rng.random() < 0.34)
    reject = rng.random() < 0.09
    if reject:
        # An obliterated end or block has no reliable label or count. Never teach
        # the reader to supply a character hidden by the occlusion.
        if rng.random() < 0.50:
            pos = rng.choice((0, len(centers) - 1, rng.randrange(len(centers))))
            x = int(centers[pos])
            width = rng.randint(max(4, h // 3), h)
            fax[:, max(0, x - width) : x + width] = 0
            fax[4:-4, max(0, x - width + 1) : x + width - 1] = 255
        else:
            fax = cv2.GaussianBlur(fax, (0, 0), max(2.0, h * 0.19))
    return [(ink, label, centers, False), (fax, label, centers, reject)]
