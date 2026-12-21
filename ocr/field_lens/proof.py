"""Independent four-column print run. Render only after freezing the development decision."""

import argparse
import hashlib
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from field_audit.__main__ import validate
from field_audit.synth import fonts
from field_distill.sources import digest, dump
from field_rescan.proof import fonts as reserved
from .study import frozen


COUNT = 128
SEED = 70128203
CONDITIONS = ("original", "thermal", "photocopy", "scan")
COLUMNS = (
    ("amount", "id", "id", "amount"),
    ("id", "amount", "id", "amount"),
    ("id", "amount", "amount", "id"),
    ("amount", "id", "amount", "id"),
)


def word(r, i, kind, section):
    currency = kind == "amount"
    if currency:
        n = r.randint(1_000_000, 999_999_999)
        text = f"{n:,}"
        if i % 4 != 0:
            text += f".{r.randrange(100):02}"
        if section == "alternative":
            if i % 3 == 0:
                text = f"{n}.{r.randrange(1000):03}"
            else:
                text = text.translate(str.maketrans(".,", ",."))
            return r.choice(("", "-", "+")) + text
        return ("-" if i % 3 == 1 else "") + text
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    prefix = "".join(r.choices(letters, k=3))
    digits = f"{r.randrange(10**8):08}"
    if section == "alternative":
        core = list(digits)
        core[r.randrange(0, 7)] = r.choice("O0BI18")
        return r.choice(("0", "I", "1", "O")) + prefix + r.choice(("/", "", "-")) + "".join(core)
    return prefix + r.choice(("-", "/", ":")) + digits


def siblings(r, group):
    if group == ",.":
        left = ("-" if r.randrange(4) == 0 else "") + str(r.randrange(1_000, 999_999))
        right = f"{r.randrange(1000):03}"
    else:
        left = "".join(r.choices("CDFHKPQX0235679", k=r.randrange(1, 6))) + r.choice(("-", "/", ""))
        right = f"{r.randrange(1_000_000):06}"
    return tuple(left + c + right for c in group)


def draw(text, path, size, limit):
    f = ImageFont.truetype(path, size)
    x, y, u, v = f.getbbox(text)
    if u - x > limit:
        if size <= 13:
            raise ValueError("Printed field too wide")
        return draw(text, path, size - 1, limit)
    stamp = Image.new("L", (u - x + 6, v - y + 6), 255)
    ImageDraw.Draw(stamp).text((3 - x, 3 - y), text, fill=0, font=f)
    return np.asarray(stamp)


def twins(labels, path, size, limit):
    """Reserve a common slot and keep neighbors in identical pixel positions for the source pair."""
    (pos,) = [j for j, (a, b) in enumerate(zip(*labels, strict=True)) if a != b]
    left, right = labels[0][:pos], labels[0][pos + 1 :]
    font = ImageFont.truetype(path, size)
    w_left = round(font.getlength(left))
    w_cell = max(round(font.getlength(s[pos])) for s in labels)
    width = w_left + w_cell + round(font.getlength(right)) + 12
    if width > limit:
        if size <= 13:
            raise ValueError("Wide counterfactual")
        return twins(labels, path, size - 1, limit)
    stamp = Image.new("L", (width, size + 12), 255)
    draw = ImageDraw.Draw(stamp)
    draw.text((6, size + 2), left, fill=0, font=font, anchor="ls")
    draw.text((6 + w_left + w_cell, size + 2), right, fill=0, font=font, anchor="ls")
    patches = []
    for s in labels:
        tmp = stamp.copy()
        off = round((w_cell - font.getlength(s[pos])) / 2.0)
        ImageDraw.Draw(tmp).text((6 + w_left + off, size + 2), s[pos], fill=0, font=font, anchor="ls")
        patches.append(np.asarray(tmp))
    return patches


def document(index, paths, held):
    rng = random.Random(SEED + index)
    dialect = (index // 2) % len(COLUMNS)
    kinds = COLUMNS[dialect]
    widths = [rng.randint(246, 329) for _ in kinds]
    step = rng.randint(52, 64)
    x = [32] + list(map(int, np.cumsum(widths) + 32))
    w = x[-1] + 32
    h = 13 * step + 64
    base = np.full((h, w), 255, dtype=np.uint8)
    if index % 3 != 0:
        for xx in x:
            base[32:-32, xx] = 65
        for y in range(32, h - 30, step):
            base[y, 32:-32] = 65
    fields = []
    answers = {}
    for col, kind in enumerate(kinds):
        face = paths[((index // 2) * 5 + col * 7) % len(paths)]
        size = rng.randint(19, 32)
        for row in range(13):
            tag = f"v{row:02}-{col}"
            left = x[col]
            right = x[col + 1]
            top = 32 + row * step
            section = "regular" if row < 4 else "alternative" if row < 8 else "matched"
            same = None
            if row == 12:
                if kind == "amount":
                    section = "blank"
                    label = ""
                else:
                    section = "outside"
                    label = "PK" + rng.choice("@#&?[]") + f"{rng.randrange(10**7):07}"
            elif row < 8:
                label = word(rng, index * 13 + row, kind, section)
            else:
                if row % 2 == 0:
                    group = (
                        ",." if kind == "amount" else ("0O", "1I", "8B")[(row // 2 + col + index // 2) % 3]
                    )
                    twin = siblings(rng, group)
                    pair_stamps = twins(twin, face, size, widths[col] - 26)
                    pick = rng.randrange(2)
                label = twin[(row + pick) % 2]
                same = f"{col}-{row // 2}"
            box = [left, top, right, top + step]
            if label:
                strip = (
                    pair_stamps[(row + pick) % 2]
                    if section == "matched"
                    else draw(label, face, size, widths[col] - 26)
                )
                hh, ww = strip.shape
                start = right - ww - 12 if kind == "amount" else left + 12
                mid = top + (step - hh) // 2
                if mid <= top or start <= left:
                    raise ValueError("Invalid field placement")
                base[mid : mid + hh, start : start + ww] = strip
            fields.append(dict(id=tag, row=str(row), box=box, kind=kind, required=row != 12))
            answers[tag] = dict(text=label, section=section, group=same, face=Path(face).name)
    rot = 90 if index % 11 == 0 else 0
    if rot:
        for s in fields:
            left, top, right, bottom = s["box"]
            s["box"] = [h - bottom, left, h - top, right]
    page = dict(number=1, width=h if rot else w, height=w if rot else h, rotation=rot, fields=fields)
    return base, page, dict(pair=f"v{index:03}", held=held, layout=f"L{dialect}", fields=answers)


def exposures(a, seed):
    """Use independent scanner operations. No renderer from the optical learner or prior benchmarks."""
    h, w = a.shape
    rng = np.random.default_rng(seed)
    yield "original", a
    sh = int(h * rng.uniform(0.40, 0.68))
    sw = int(w * rng.uniform(0.78, 0.98))
    reduced = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA)
    ink = cv2.GaussianBlur(reduced, (3, 3), rng.uniform(0.28, 0.55))
    cut = rng.uniform(153, 189) + rng.normal(0, 5, (sh, 1))
    binary = np.where(ink < cut, 0, 255).astype(np.uint8)
    thermal = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
    yield "thermal", thermal
    low = cv2.resize(binary, (int(0.79 * w), int(0.78 * h)), interpolation=cv2.INTER_LINEAR)
    copy = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    copy = cv2.addWeighted(copy, 0.82, cv2.GaussianBlur(thermal, (3, 3), 0.64), 0.10, 12.0)
    ok, encoded = cv2.imencode(".jpg", copy, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(36, 68))])
    if not ok:
        raise ValueError("Compression failed")
    yield "photocopy", cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    blurred = cv2.GaussianBlur(a, (5, 5), rng.uniform(0.55, 0.90))
    y, x = np.ogrid[0 : 1 : complex(h), 0 : 1 : complex(w)]
    stripes = 1 - rng.uniform(0.12, 0.27) * np.square(np.sin(x * 6.2 + y + rng.uniform(0.1, 1.5)))
    grey = (blurred * 0.78 + 28) * stripes + rng.normal(0, 3, (h, w))
    yield "scan", np.clip(grey, 0, 255).astype(np.uint8)


def generate(work):
    root = work / "lens"
    frozen(root)
    out = root / "proof"
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    familiar = fonts()
    reserved_fonts = tuple(str(t[0]) for t in reserved(work / "separate/proof_fonts").values())
    manifests = []
    answers = {}
    keys = set()
    for i in range(COUNT):
        held = bool(i % 2)
        a, spec, truth = document(i, reserved_fonts if held else familiar, held)
        for mode, scan in exposures(a, SEED + 5000 + i):
            if spec["rotation"]:
                scan = cv2.rotate(scan, cv2.ROTATE_90_CLOCKWISE)
            key = truth["pair"] + "-" + mode
            path = out / (key + ".png")
            fingerprint = hashlib.sha256(scan.tobytes()).hexdigest()
            if fingerprint in keys or not cv2.imwrite(str(path), scan):
                raise ValueError("Duplicate or failed print")
            keys.add(fingerprint)
            manifests.append(dict(id=key, file=path.name, sha256=digest(path), pages=[spec]))
            answers[key] = dict(truth, mode=mode)
    if len(answers) != COUNT * len(CONDITIONS):
        raise ValueError("Incomplete ledger")
    data = dict(documents=manifests)
    validate(data)
    dump(out / "manifest.json", data)
    dump(out / "truth.json", answers)
    pin = dict(
        choice=digest(root / "choice.json"),
        manifest=digest(out / "manifest.json"),
        truth=digest(out / "truth.json"),
        seed=SEED,
        originals=COUNT,
        pages=len(answers),
    )
    dump(out / "sealed.json", pin)
    print(pin, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    generate(p.parse_args().work)
