"""Paired glyph / empty-cell evaluation on reserved typefaces. Never a training source."""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .japanese import H, HERE, HOLD, PARENT, PINS, W, faces, sha_pixels
from .jp_widths import get_font, measure
from .sources import checked, digest, dump, read_json

SEEDS = {"dev": 7035161, "exam": 3345017}
STYLES = ("print", "ruled", "slanted", "gray")
CASES = {
    "strokes": "一二三十ー工エ口ロ川目日人入ニ上",
    "symbols": "-+.,:()%、。・/",
    "digits": "0123456789OI",
    "ordinary": "月正小大内中年円百件出会手金計表",
    "more": "総現値税支受印済発費店先",
}
HORIZONTAL = (15, 19, 24, 29)


def entries(name):
    seen = set()
    for face in HOLD[name]:
        for kind, chars in CASES.items():
            for ch in chars:
                key = face, ch
                if key in seen:
                    continue
                seen.add(key)
                for size in HORIZONTAL:
                    yield face, kind, ch, size


def views(r, crop):
    w, h = crop.size
    buf = np.array(crop)
    yield "print", buf
    edge = r.randint(6, 122)
    shift = r.choice((1, 2))
    buf[:shift] = edge
    buf[-shift:] = edge
    yield "ruled", buf
    theta = r.choice([-1, 1]) * r.uniform(0.6, 1.8)
    margin = int(w * 0.024) + 2
    op = cv2.getRotationMatrix2D((w / 2, h / 2), theta, 1.0)
    op[1, 2] += margin
    yield "slanted", cv2.warpAffine(buf, op, (w, h + 2 * margin), borderValue=255)
    contrast = r.uniform(0.4, 0.78)
    blur = cv2.GaussianBlur(buf, (3, 3), 0.58)
    shadow = np.linspace(209, 250, w)[None, :] - r.randint(0, 18)
    yield "gray", np.uint8((shadow - (255 - blur) * contrast).clip(0, 255))


def training_keys(root):
    f = root / "singles"
    meta = read_json(checked(f / "input.json", read_json(HERE / "singles.lock.json")["sha256"]))
    rows = read_json(checked(f / "originals.json", meta["labels"]))
    return {r["face"] for r in rows}, {r["clean_sha256"] for r in rows}


def generate(root, name):
    path = root / ("isolated_" + name)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(path)
    table = faces(name)
    trained, _ = training_keys(root)
    if set(HOLD[name]) & trained:
        raise ValueError("Previously trained face")
    path.mkdir(parents=True, exist_ok=True)
    docs = []
    for j, (family, kind, c, size) in enumerate(entries(name)):
        if c not in table[family][1]:
            raise ValueError("Unsupported reserved control " + c)
        f = get_font(table[family][0], size)
        r = random.Random(SEEDS[name] + j)
        x, y, right, bottom = f.getbbox(c)
        cw, ch = right - x, bottom - y
        w, h = size * r.choice([2, 4, 6, 9, 12]) + r.randint(1, 7), max(size, ch) + r.randint(7, 14)
        a, b = (r.randint(3, w - cw - 3), (h - ch) // 2)
        positive = []
        for blank in (False, True):
            img = Image.new("L", (w, h), 255)
            if not blank:
                ImageDraw.Draw(img).text((a - x, b - y), c, fill=r.randint(0, 47), font=f)
            index = 2 * j + int(blank)
            for k, (mode, data) in enumerate(views(random.Random(3 * SEEDS[name] + j), img)):
                if not blank:
                    positive.append(data.copy())
                elif np.max(cv2.subtract(data, positive[k])) < 20:
                    raise ValueError("Test glyph absent")
                file = path / f"{index:04}-{mode}.png"
                if not cv2.imwrite(str(file), data):
                    raise OSError(file)
                docs.append(
                    dict(
                        index=index,
                        text="" if blank else c,
                        face=family,
                        kind=kind,
                        style="held",
                        mode=mode,
                        sha256=digest(file),
                        path=file.name,
                        size=size,
                    )
                )
    dump(path / "manifest.json", dict(parent=PINS, seed=SEEDS[name], rows=docs))
    print("Independent ruled crops", len(docs), flush=True)


def inspect(root, name):
    path = root / ("isolated_" + name)
    meta = read_json(path / "manifest.json")
    docs = meta["rows"]
    n = len(list(entries(name)))
    if len(docs) != n * 2 * len(STYLES) or meta["seed"] != SEEDS[name] or meta["parent"] != PINS:
        raise ValueError("Partial single glyph test")
    trained, hashes = training_keys(root)
    if trained.intersection(HOLD[name]):
        raise ValueError("Previously trained face")
    from field_audit.line_review import prepare_line

    for i, (face, kind, c, size) in enumerate(entries(name)):
        for j, mode in enumerate(STYLES):
            a, b = [docs[(2 * i + v) * len(STYLES) + j] for v in range(2)]
            if a["text"] != c or b["text"] or a["sha256"] == b["sha256"]:
                raise ValueError("Mismatched letter control")
            for rec in (a, b):
                if (rec["face"], rec["kind"], rec["mode"], rec["size"]) != (face, kind, mode, size):
                    raise ValueError("Broken pair")
                f = checked(path / rec["path"], rec["sha256"])
                if rec["text"]:
                    im = prepare_line(
                        cv2.imdecode(np.frombuffer(f.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                    )
                    if im.shape == (H, W) and sha_pixels(im) in hashes:
                        raise ValueError("Duplicated training image")
    return dict(
        manifest=digest(path / "manifest.json"),
        pairs=n,
        views=len(STYLES),
        count=len(docs),
        faces=list(HOLD[name]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("name", choices=SEEDS)
    cli.add_argument("--generate", action="store_true")
    cli.add_argument("--model", type=Path, default=PARENT)
    cli.add_argument("--retry", action="store_true")
    cli.add_argument("--threads", type=int, default=4)
    a = cli.parse_args()
    if a.generate:
        generate(a.root, a.name)
    inspect(a.root, a.name)
    path = a.root / ("isolated_" + a.name)
    measure(a.root, path, read_json(path / "manifest.json")["rows"], STYLES, a.model, a.threads, a.retry)
