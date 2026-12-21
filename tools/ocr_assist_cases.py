"""Create independent, completely procedural OCR fixtures. No OCR result or real invoice as input.

Set FONT_DIR to the pinned local OFL files. Use a NEW output directory and a fresh seed.
The reader can only receive the PNGs and, for the declared arm, inventory.json.
"""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ocr"))
from field_audit.synth import fonts  # noqa: E402

KINDS = dict(d="date", a="amount", n="account", i="id", j="jp_line")
LABEL = dict(d="取引日", a="振込金額", n="口座番号", i="伝票番号", j="摘要")
WIDTH = dict(d=208, a=232, n=205, i=209, j=244)
LAYOUT = dict(
    dev=("dinaj", "nijda", "ajdni"), blind=("jdina", "ndaji", "ianjd", "djnai")
)
QUALITY = ("print", "copy", "fax", "small", "shadow")
BRANCH = (
    "西口",
    "東山",
    "東港",
    "北町",
    "中央",
    "南野",
    "海岸",
    "水道橋",
    "新町",
    "大通",
)
ENTRY = (
    "運送代",
    "消耗品費",
    "検査費",
    "通信費",
    "備品代",
    "賃借料",
    "振込手数料",
    "印刷代",
    "保守費",
    "会議費",
)


def as_json(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=128)
def face(path, px):
    return ImageFont.truetype(path, px)


def draw_word(draw, box, text, path, px, color, align="left", dy=0):
    lft, t, r, b = box
    while px >= 8:
        font = face(path, px)
        x, y, u, v = font.getbbox(text)
        if u - x < r - lft - 22 and v - y < b - t - 6:
            break
        px -= 1
    if align == "right":
        x0 = r - 13 - (u - x)
    elif align == "center":
        x0 = (lft + r - (u - x)) // 2
    else:
        x0 = lft + 12
    y0 = (t + b - (v - y)) // 2 + dy
    draw.text((x0 - x, y0 - y), text, font=font, fill=color)


def value(rng, k):
    if k == "j":
        return rng.choice(BRANCH) + rng.choice(("部", "支店", "")) + rng.choice(ENTRY)
    if k == "a":
        sign = rng.choice(("", "", "", "-"))
        return (
            sign
            + f"{rng.randint(75, 24_999_999):,}"
            + rng.choice(("", "", "", f".{rng.randrange(100):02}"))
        )
    if k == "d":
        sep = rng.choice(("-", "/", "."))
        return sep.join(
            (
                str(rng.randrange(2002, 2045)),
                f"{rng.randint(1, 12):02}",
                f"{rng.randint(1, 28):02}",
            )
        )
    if k == "i":
        return (
            "".join(rng.choices("ABCDEKIHSTZYVONPLM", k=rng.choice((1, 2, 3))))
            + rng.choice(("-", "/"))
            + f"{rng.randrange(10**7):07}"
        )
    n = rng.choice((7, 8, 10))
    return f"{rng.randrange(10**n):0{n}}"


def raster(gray, q, noise):
    h, w = gray.shape
    if q == "print":
        return gray
    if q == "copy":
        pix = cv2.GaussianBlur(gray, (5, 5), 0.72)
        pix = np.clip(
            pix.astype(np.float32) + noise.normal(0, 5.5, (h, w)), 0, 255
        ).astype(np.uint8)
        return cv2.imdecode(
            cv2.imencode(".jpg", pix, [cv2.IMWRITE_JPEG_QUALITY, 42])[1], 0
        )
    if q == "fax":
        small = cv2.resize(
            gray, (round(0.86 * w), round(0.55 * h)), interpolation=cv2.INTER_AREA
        )
        binary = np.where(
            small.astype(float) + noise.normal(0, 6, small.shape) < 170, 0, 255
        ).astype(np.uint8)
        return cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
    if q == "small":
        low = cv2.resize(
            gray, (round(0.74 * w), round(0.66 * h)), interpolation=cv2.INTER_AREA
        )
        return cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
    x = np.linspace(-1, 1, w)[None, :]
    y = np.linspace(-1, 1, h)[:, None]
    shade = np.clip(
        0.91 - 0.33 * np.exp(-(((x + 0.4 * y + 0.15) / 0.335) ** 2)) - 0.09 * y,
        0.43,
        0.98,
    )
    out = cv2.GaussianBlur(gray, (3, 3), 0.53) * shade + noise.normal(0, 3, (h, w))
    return np.clip(out, 0, 255).astype(np.uint8)


def rotate_box(box, w, h, k):
    # A clockwise physical turn is undone by a CCW rotation in the field reader.
    for _ in range(k):
        left, top, right, bottom = box
        box = [h - bottom, left, h - top, right]
        w, h = h, w
    return box


def document(paths, split, seed, index):
    rng = random.Random((seed << 16) + index)
    noise = np.random.default_rng((seed << 16) + index)
    q = QUALITY[index % len(QUALITY)]
    i = index // len(QUALITY)
    order = LAYOUT[split][i % len(LAYOUT[split])]
    grid = (i + index % len(QUALITY)) % 3
    pitch = rng.randint(46, 61)
    rows = 6
    margin = rng.randint(24, 53)
    y = margin + 83
    k = (
        (0, 0, 1, 0, 2, 0, 3, 0)[(i + index) % 8]
        if split == "dev"
        else (0, 0, 0, 1, 0, 0, 2, 3)[(index + 2 * (i // 4)) % 8]
    )
    edges = [margin]
    for c in order:
        edges.append(edges[-1] + WIDTH[c] + rng.randint(-13, 14))
    w = edges[-1] + margin
    h = y + rows * pitch + margin
    sheet = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(sheet)
    jp = paths[rng.choice((0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 16, 18))]
    code = paths[
        rng.choice((0, 1, 2, 4, 6, 9, 10, 11, 13, 19, 20, 21, 22, 23, 25, 26, 27, 28))
    ]
    draw_word(
        draw,
        [margin, margin - 10, w - margin, margin + 31],
        rng.choice(("入出金照合表", "口座振込明細", "取引伝票一覧", "支払承認台帳")),
        jp,
        26,
        28,
    )
    draw.rectangle((margin, y - 39, w - margin, y - 1), fill=237)
    for col, c in enumerate(order):
        draw_word(
            draw,
            [edges[col], y - 39, edges[col + 1], y],
            LABEL[c],
            jp,
            20,
            35,
            "center",
        )
    if grid != 2:
        rule = 100 if grid == 0 else 148
        for row in range(rows + 1):
            draw.line((margin, y + row * pitch, edges[-1], y + row * pitch), fill=rule)
        if grid == 0:
            for x in edges:
                draw.line((x, y - 39, x, y + rows * pitch), fill=rule)
    positions = [(row, c) for row in range(rows) for c in order if c != "j"]
    blank, faint, micro = rng.sample(positions, 3)
    fields, truth, inventory = [], [], []
    for row in range(rows):
        ids = []
        for col, c in enumerate(order):
            field_id = f"r{row + 1}c{col + 1}"
            ids.append(field_id)
            box = [
                edges[col] + 2,
                y + row * pitch + 2,
                edges[col + 1] - 1,
                y + (row + 1) * pitch - 1,
            ]
            pos = row, c
            text = "" if pos == blank else value(rng, c)
            level = rng.randrange(12, 55)
            size = rng.randint(17, 21) if q == "small" else rng.randint(20, 26)
            if pos == faint:
                # In a binary fax the foreground must survive the threshold.
                level = 94 if q == "fax" else rng.randint(195, 219)
            if pos == micro:
                size = 14 if q == "fax" else rng.randint(10, 13)
            if text:
                draw_word(
                    draw,
                    box,
                    text,
                    jp if c == "j" else code,
                    size,
                    level,
                    "right" if c == "a" else "left",
                    rng.randint(-3, 3),
                )
            fields.append(
                dict(
                    id=field_id,
                    row=row + 1,
                    kind=KINDS[c],
                    box=rotate_box(box, w, h, k),
                )
            )
            role = (
                "blank"
                if pos == blank
                else "faint"
                if pos == faint
                else "micro"
                if pos == micro
                else "ordinary"
            )
            truth.append(dict(id=field_id, text=text, critical=c != "j", role=role))
        inventory.append(dict(id=row + 1, fields=ids))
    image = np.ascontiguousarray(np.rot90(raster(np.asarray(sheet), q, noise), -k))
    raw = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
    name = f"{split}-{index:04}.png"
    page = dict(
        width=image.shape[1],
        height=image.shape[0],
        rotation=k * 90,
        number=1,
        fields=fields,
        expected_rows=inventory,
    )
    return (
        raw,
        dict(file=name, sha256=sha(raw), pages=[page]),
        dict(
            file=name,
            quality=q,
            grid=grid,
            layout=order,
            fields=truth,
            fonts=[Path(jp).name, Path(code).name],
        ),
    )


def voucher(paths, split, seed, index):
    """A separate, non-tabular family for transfer testing. No shared row grid with ledgers."""
    rng = random.Random((seed << 16) + index)
    noise = np.random.default_rng((seed << 16) + index)
    q = QUALITY[index % 5]
    style = (index // 5) % 2
    w, h = (832, 810) if style else (1080, 584)
    jp = paths[rng.choice((1, 3, 4, 7, 9, 10, 14, 16, 18))]
    num = paths[rng.choice((0, 2, 6, 13, 19, 20, 22, 26, 28))]
    sheet = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(sheet)
    draw_word(
        draw,
        [32, 21, w - 32, 71],
        rng.choice(("振込依頼書", "取引内容の確認", "支払申請書")),
        jp,
        31,
        20,
        "center",
    )
    draw.line((40, 80, w - 40, 80), fill=87, width=2)
    # No shared column headings. Each value has its own neighbouring label.
    labels = [
        ("受付番号", "i"),
        ("発行日", "d"),
        ("振込先", "j"),
        ("口座番号", "n"),
        ("支払金額", "a"),
        ("手数料", "a"),
        ("振込日", "d"),
        ("照合番号", "i"),
        ("記入者用", "i"),
        ("備考", "j"),
    ]
    order = list(range(len(labels)))
    rng.shuffle(order)
    blank = 8
    weak, tiny = rng.sample(range(8), 2)
    angle = (0, 0, 0, 0, 0, 1, 2, 3)[index % 8]
    fields, rows, answers = [], [], []
    for i, key in enumerate(order):
        label, c = labels[key]
        if style:
            x = rng.randint(41, 147)
            y = 104 + 65 * i + rng.randint(-3, 3)
            gap = rng.randint(18, 83)
            width = rng.randint(264, 356)
        else:
            x = (35 if i % 2 == 0 else 559) + rng.randint(-5, 9)
            y = 115 + 88 * (i // 2) + rng.randint(-8, 8)
            gap = rng.randint(3, 39)
            width = rng.randint(244, 299)
        box = [x + 137 + gap, y, x + 137 + gap + width, y + 49]
        if style:
            draw.rectangle((x, y, x + 137, y + 48), fill=235)
        draw_word(
            draw, [x, y, x + 137, y + 49], label, jp, rng.randint(18, 21), 46, "center"
        )
        if key % 2 or style:
            draw.line(
                (box[0] - 5, box[3] + 2, box[2] + 5, box[3] + 2),
                fill=rng.randint(90, 168),
            )
        val = value(rng, c) if key != blank else ""
        px = rng.randint(20, 30) if key != tiny else rng.randint(12, 15)
        foreground = (
            (108 if q == "fax" else rng.randint(182, 217))
            if key == weak
            else rng.randint(7, 66)
        )
        if val:
            draw_word(
                draw,
                box,
                val,
                jp if c == "j" else num,
                px,
                foreground,
                "right" if c == "a" else "left",
                rng.randint(-2, 2),
            )
        fid = f"v{i + 1}"
        fields.append(
            dict(id=fid, kind=KINDS[c], row=i + 1, box=rotate_box(box, w, h, angle))
        )
        rows.append(dict(id=i + 1, fields=[fid]))
        role = (
            "blank"
            if key == blank
            else "faint"
            if key == weak
            else "micro"
            if key == tiny
            else "ordinary"
        )
        answers.append(dict(id=fid, critical=c != "j", text=val, role=role))
    image = np.ascontiguousarray(np.rot90(raster(np.asarray(sheet), q, noise), -angle))
    raw = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
    page = dict(
        number=1,
        width=image.shape[1],
        height=image.shape[0],
        rotation=angle * 90,
        fields=fields,
        expected_rows=rows,
    )
    name = f"{split}-{index:04}.png"
    return (
        raw,
        dict(file=name, sha256=sha(raw), pages=[page]),
        dict(
            file=name,
            quality=q,
            grid="none",
            layout="stacked" if style else "paired",
            fields=answers,
            fonts=[Path(jp).name, Path(num).name],
        ),
    )


def generate(root, split, seed, count):
    paths = fonts()
    cv2.setNumThreads(1)
    root.mkdir(exist_ok=False, parents=True)
    files, answers = [], []
    for i in range(count):
        maker = voucher if split == "voucher" else document
        raw, spec, answer = maker(paths, split, seed, i)
        (root / spec["file"]).write_bytes(raw)
        files.append(spec)
        answers.append(answer)
    for key, docs in (("inventory", files), ("truth", answers)):
        (root / (key + ".json")).write_bytes(as_json(dict(documents=docs)))
    record = dict(
        seed=seed,
        split=split,
        count=count,
        source=sha(Path(__file__).read_bytes()),
        fonts=sha((ROOT / "ocr/models/field_clean/fonts.json").read_bytes()),
        **{k: sha((root / (k + ".json")).read_bytes()) for k in ("inventory", "truth")},
    )
    (root / "generation.json").write_bytes(as_json(record))
    print(root, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--split", choices=[*LAYOUT, "voucher"], required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    generate(args.directory, args.split, args.seed, args.count)
