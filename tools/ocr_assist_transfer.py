"""Unseen document structure for transfer checks. Two sections change column order mid-page."""

import argparse
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw

import ocr_assist_cases as cases

ORDERS = ("ajind", "ijdna", "najdi", "dianj")
HEADINGS = dict(a="決済額", d="処理年月日", n="入金口座", j="取引内容", i="管理番号")


def document(paths, seed, index):
    key = (seed << 16) + index
    rng = random.Random(key)
    k = (0, 3, 0, 1, 0, 2, 0, 0)[index % 8]
    q = cases.QUALITY[index % len(cases.QUALITY)]
    jp, num = (
        paths[rng.choice((0, 1, 2, 4, 5, 7, 9, 10, 11, 12, 16, 18))],
        paths[rng.choice((2, 6, 10, 11, 13, 19, 20, 23, 25, 27, 28))],
    )
    first, second = (ORDERS[(index // 5 + d) % 4] for d in (0, 1 + index % 3))
    pitch = rng.randint(47, 59)
    width, height = 1232, 6 * pitch + 285
    paper = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(paper)
    cases.draw_word(draw, [42, 9, width - 42, 57], "入出金確認書", jp, 30, 32, "center")
    locations = [(i, c) for i in range(6) for c in "adni"]
    roles = dict(zip(rng.sample(locations, 3), ["blank", "faint", "micro"]))
    fields, rows, truth = [], [], []
    for section, order in enumerate([first, second]):
        y = 140 + section * (3 * pitch + 111)
        edge = [rng.randrange(40, 84)]
        for c in order:
            edge.append(edge[-1] + cases.WIDTH[c] + rng.randint(-10, 12))
        cases.draw_word(
            draw,
            [edge[0], y - 73, edge[-1], y - 39],
            ("当月分の入金", "翌月分の出金")[section],
            jp,
            22,
            28,
        )
        draw.rectangle([edge[0], y - 35, edge[-1], y - 1], fill=227)
        for j, c in enumerate(order):
            cases.draw_word(
                draw,
                [edge[j], y - 35, edge[j + 1], y],
                HEADINGS[c],
                jp,
                19,
                32,
                "center",
            )
        if (index + section) % 2 == 0:
            for x in edge:
                draw.line([x, y - 35, x, y + pitch * 3], fill=114)
            for i in range(4):
                draw.line([edge[0], y + i * pitch, edge[-1], y + i * pitch], fill=136)
        for i in range(3):
            row = section * 3 + i
            ids = []
            for j, c in enumerate(order):
                fid = f"r{row + 1}c{j + 1}"
                ids.append(fid)
                box = [
                    edge[j] + 2,
                    y + pitch * i + 2,
                    edge[j + 1] - 2,
                    y + pitch * (i + 1) - 2,
                ]
                role = roles.get((row, c), "ordinary")
                fields.append(
                    dict(
                        id=fid,
                        row=row + 1,
                        kind=cases.KINDS[c],
                        box=cases.rotate_box(box, width, height, k),
                    )
                )
                value = "" if role == "blank" else cases.value(rng, c)
                truth.append(dict(id=fid, text=value, critical=c != "j", role=role))
                if not value:
                    continue
                px = (
                    rng.randrange(19, 26)
                    if role != "micro"
                    else (14 if q == "fax" else 12)
                )
                ink = (
                    (128 if q == "fax" else 191)
                    if role == "faint"
                    else rng.randrange(14, 54)
                )
                cases.draw_word(
                    draw,
                    box,
                    value,
                    jp if c == "j" else num,
                    px,
                    ink,
                    "right" if c == "a" else "left",
                    rng.randint(-2, 2),
                )
            rows.append(dict(id=row + 1, fields=ids))
    image = np.ascontiguousarray(
        np.rot90(cases.raster(np.asarray(paper), q, np.random.default_rng(key)), -k)
    )
    raw = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
    name = f"transfer-{index:04}.png"
    page = dict(
        width=image.shape[1],
        height=image.shape[0],
        rotation=k * 90,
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
            grid="mixed",
            layout=f"{first}/{second}",
            fields=truth,
            fonts=[Path(jp).name, Path(num).name],
        ),
    )


def generate(root, seed, count):
    assert set(ORDERS).isdisjoint(
        o for layouts in cases.LAYOUT.values() for o in layouts
    )
    assert all(sorted(order) == sorted(cases.KINDS) for order in ORDERS)
    cv2.setNumThreads(1)
    paths = cases.fonts()
    root.mkdir(parents=True, exist_ok=False)
    files, answers = [], []
    for i in range(count):
        raw, spec, answer = document(paths, seed, i)
        (root / spec["file"]).write_bytes(raw)
        files.append(spec)
        answers.append(answer)
    record = dict(
        seed=seed,
        split="transfer",
        count=count,
        source=cases.sha(Path(__file__).read_bytes()),
        base=cases.sha(Path(cases.__file__).read_bytes()),
        fonts=cases.sha(
            (cases.ROOT / "ocr/models/field_clean/fonts.json").read_bytes()
        ),
    )
    for name, items in (("inventory", files), ("truth", answers)):
        encoded = cases.as_json(dict(documents=items))
        (root / (name + ".json")).write_bytes(encoded)
        record[name] = cases.sha(encoded)
    (root / "generation.json").write_bytes(cases.as_json(record))
    print(root, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    args = p.parse_args()
    generate(args.directory, args.seed, args.count)
