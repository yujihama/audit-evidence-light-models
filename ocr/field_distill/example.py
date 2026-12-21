"""Recreate the small fictional ledger used as a human-review example. It is not a benchmark."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from field_audit.synth import fonts
from .degrade import simulate
from .paper import load_bank
from .sources import digest, dump, read_json


def render():
    paths = {Path(p).name: p for p in fonts()}
    sheet = Image.new("L", (985, 662), 255)
    draw = ImageDraw.Draw(sheet)
    fields, refs = [], {}
    rows = [
        ("東京支店　消耗品費", "A-135982", "12,300"),
        ("東西商事　印刷代", "A-135983", "8,910"),
        ("大阪営業所　交通費", "B-218997", "10,176"),
        ("納品伝票　返品処理", "B-218998", "-2,048"),
        ("システム利用料", "C-600051", "110,000"),
        ("月末振込手数料", "C-600052", "440"),
    ]

    def place(i, kind, x, y, text, size=28, bold=False):
        file = "BIZUDGothic-Bold.ttf" if bold else "BIZUDGothic-Regular.ttf"
        face = ImageFont.truetype(paths[file], size, layout_engine=ImageFont.Layout.BASIC)
        left, t, r, b = face.getbbox(text)
        draw.text((x - left, y - t), text, font=face, fill=18)
        fid = f"r{i}-{kind}"
        fields.append(dict(id=fid, row=i, kind=kind, box=[x - 8, y - 6, x + r - left + 8, y + b - t + 6]))
        refs[fid] = text

    place(0, "jp_line", 54, 42, "支払明細　照合用サンプル", 34, True)
    place(0, "date", 737, 49, "2026/10/31", 28)
    for j, (x, label) in enumerate([(54, "摘要"), (490, "伝票番号"), (782, "金額")]):
        place(f"header{j}", "jp_line", x, 123, label, 24, True)
    draw.line((40, 161, 946, 161), fill=48, width=2)
    for i, (name, code, total) in enumerate(rows, 1):
        y = 187 + 75 * (i - 1)
        place(i, "jp_line", 54, y, name)
        place(i, "id", 490, y, code, 32)
        place(i, "amount", 915 - 16 * len(total), y, total, 32)
        draw.line((40, y + 49, 946, y + 49), fill=162, width=1)
    return np.array(sheet), fields, refs


def make(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    root = Path(__file__).resolve().parent
    bank = load_bank(root / "material_bank", read_json(root / "paper.lock.json")["sha256"])
    clean, fields, truth = render()
    copy, _ = simulate(clean, "camera", 28311, bank[6])
    docs = []
    for key, a in [("print", clean), ("photo", copy)]:
        path = out / (key + ".png")
        if not cv2.imwrite(str(path), a):
            raise OSError(path)
        page = dict(
            number=1,
            width=a.shape[1],
            height=a.shape[0],
            fields=fields,
            expected_rows=[
                dict(id=i, fields=[f["id"] for f in fields if f["row"] == i])
                for i in dict.fromkeys(f["row"] for f in fields)
            ],
        )
        docs.append(dict(id=key, file=path.name, sha256=digest(path), pages=[page]))
    dump(out / "manifest.json", dict(documents=docs))
    dump(out / "expected.json", truth)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    make(cli.parse_args().out)
