"""Synthetic unseen formats and near neighbours for the automatic-edit gate.

Values that do not fit a local convention are intentional transcriptions. For
example a digit-looking letter in a code or an invalid calendar date must not
be "fixed" just because a different reading fits a regex. No recognizer is
called when building these pages. Inventory contains only geometry and type.
"""

import argparse
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw
import ocr_assist_cases as cases

ORDERS = ("iadn", "ndia", "dani", "andi")
HEADINGS = dict(i="処理番号", a="精算金額", d="確認日", n="口座番号")
WIDTH = dict(i=230, a=263, d=214, n=233)


def unusual(rng, kind, j):
    a, b, c = rng.randint(10, 95), rng.randint(100, 999), rng.randint(100, 999)
    if kind == "i":
        return (
            f"AR/O{b}{c}",
            f"BZ-{c}I{b}",
            f"K0-{a}{b}0",
            f"I-{a}S{c}{a}",
            f"N0/{b}B{c}",
            f"0-{a}{c}{b}",
            f"VY-{b}{c}O",
            f"DB-{a}{b}/{c}",
        )[j % 8]
    if kind == "d":
        year = rng.randint(2000, 2050)
        return (
            f"{year}.02.31",
            f"{year}.0{a % 9 + 1}{b % 28 + 1:02}",
            f"{year}/11-24",
            f"{year},10,15",
            f"{year}-0{b % 9 + 1}-O1",
            f"{year}0119",
            f"{year}.11.3I",
            f"{year}/13/10",
        )[j % 8]
    if kind == "a":
        return (
            f"-{a},{b}.{c}",
            f"{a}.{b},{c}",
            f"({a},{b},{c})",
            f"+{a},{b},{c}",
            f"{a},{b},{c}.00",
            f"{a}{b},{c}",
            f"{a}.{b}.{c},42",
            f"{a},{b}.{c}.21",
        )[j % 8]
    return (
        f"00{a}{b}{c}",
        f"00{a}-{b}-{c}",
        f"{b}O{c}{a}",
        f"I{b}{c}",
        f"0{a}{b}{c}S",
        f"+{b}{c}{a}",
        f"{b}B{c}{a}",
        f"-{b}{c}{a}",
    )[j % 8]


def document(paths, seed, index, split):
    key = (seed << 16) + index
    rng = random.Random(key)
    rot = (0, 1, 0, 0, 3, 0, 2, 0)[index % 8]
    q = cases.QUALITY[index % 5]
    order = ORDERS[(index // 5) % 4]
    jp = paths[rng.choice((0, 1, 4, 5, 7, 11, 12, 16))]
    num = paths[rng.choice((2, 6, 10, 11, 13, 19, 20, 23, 25, 27, 28))]
    pitch = rng.randint(40, 54)
    edges = [rng.randint(30, 53)]
    for kind in order:
        edges.append(edges[-1] + WIDTH[kind] + rng.randint(-12, 12))
    y = 102
    n = 10
    width, height = edges[-1] + edges[0], y + n * pitch + 36
    paper = Image.new("L", (width, height), 255)
    d = ImageDraw.Draw(paper)
    cases.draw_word(
        d, [edges[0], 8, edges[-1], 50], "確認票　照合明細", jp, 27, 20, "center"
    )
    d.rectangle((edges[0], y - 36, edges[-1], y - 1), fill=231)
    for j, kind in enumerate(order):
        cases.draw_word(
            d, [edges[j], y - 36, edges[j + 1], y], HEADINGS[kind], jp, 20, 28, "center"
        )
    for row in range(n + 1):
        if row in (0, n) or index % 3 != 1:
            d.line(
                [edges[0], y + row * pitch, edges[-1], y + row * pitch],
                fill=124 if row in (0, n) else 188,
            )
    if index % 3 == 0:
        for x in edges:
            d.line((x, y - 36, x, y + n * pitch), fill=166)
    fields, rows, truth = [], [], []
    controls = split == "boundary"
    for row in range(n):
        ids = []
        for j, kind in enumerate(order):
            fid = f"r{row + 1}c{j + 1}"
            ids.append(fid)
            box = [
                edges[j] + 2,
                y + row * pitch + 2,
                edges[j + 1] - 2,
                y + (row + 1) * pitch - 2,
            ]
            fields.append(
                dict(
                    id=fid,
                    row=row + 1,
                    kind=cases.KINDS[kind],
                    box=cases.rotate_box(box, width, height, rot),
                )
            )
            role = "ordinary"
            if controls and row < 8:
                role = "unusual"
                value = unusual(rng, kind, row + index)
            else:
                value = cases.value(rng, kind)
                if controls and row == 8:
                    role = ("blank", "faint", "small", "ordinary")[j]
                    if role == "blank":
                        value = ""
            truth.append(dict(id=fid, text=value, critical=True, role=role))
            if value:
                px = 12 if role == "small" else rng.randint(16, 27)
                ink = (
                    (120 if q == "fax" else 190)
                    if role == "faint"
                    else rng.randint(9, 56)
                )
                cases.draw_word(
                    d,
                    box,
                    value,
                    num,
                    px,
                    ink,
                    "right" if kind == "a" else rng.choice(("left", "center")),
                    rng.randint(-2, 2),
                )
        rows.append(dict(id=row + 1, fields=ids))
    raster = cases.raster(np.asarray(paper), q, np.random.default_rng(key))
    image = np.ascontiguousarray(np.rot90(raster, -rot))
    raw = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
    name = f"{split}-{index:04}.png"
    page = dict(
        width=image.shape[1],
        height=image.shape[0],
        rotation=rot * 90,
        number=1,
        fields=fields,
        expected_rows=rows,
    )
    return (
        raw,
        dict(file=name, sha256=cases.sha(raw), pages=[page]),
        dict(
            file=name,
            quality=q,
            grid=index % 3,
            layout=order,
            fields=truth,
            fonts=[Path(jp).name, Path(num).name],
        ),
    )


def generate(root, split, seed, count):
    cv2.setNumThreads(1)
    paths = cases.fonts()
    root.mkdir(parents=True, exist_ok=False)
    files, answers = [], []
    for i in range(count):
        raw, spec, answer = document(paths, seed, i, split)
        (root / spec["file"]).write_bytes(raw)
        files.append(spec)
        answers.append(answer)
    record = dict(
        seed=seed,
        split=split,
        count=count,
        source=cases.sha(Path(__file__).read_bytes()),
        base=cases.sha(Path(cases.__file__).read_bytes()),
        fonts=cases.sha(
            (cases.ROOT / "ocr/models/field_clean/fonts.json").read_bytes()
        ),
    )
    for name, items in (("inventory", files), ("truth", answers)):
        data = cases.as_json(dict(documents=items))
        (root / (name + ".json")).write_bytes(data)
        record[name] = cases.sha(data)
    (root / "generation.json").write_bytes(cases.as_json(record))
    print(root, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--split", choices=("boundary", "dense"), required=True)
    args = p.parse_args()
    generate(args.directory, args.split, args.seed, args.count)
