"""Open-set regression on separate fonts, glyphs and contexts."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

import cv2
from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from checks import OcrPlus


def pages(chars):
    for name in ("KosugiMaru-Regular", "ShipporiMincho-Regular", "ZenKakuGothicNew-Regular"):
        path = Path(os.environ["FONT_DIR"]) / (name + ".ttf")
        with TTFont(path) as f:
            cmap = set(map(chr, f.getBestCmap()))
        rng = random.Random(137)
        unknown = sorted(
            set(
                "☂☀♣♥♨☎♬♦☞✿♪★☆♩♤◈◯▣⊗◐◎∇≪∮⊥≠≒∞∂√∝⊿∴㊗㊥㈱㌢㍻㍍㍑㋑㋒㊧㊨〠〒卍螺蟻麟鴎鯨驚薔薇髙龍髪辻贔屓賜煉錬鷺隼"
            )
            & (cmap - set(chars))
        )
        known = sorted(
            set("△▲●○◎※÷恒告青条憑日と「」①⑦⑱＋－％◆★☆×＝！￥？：・。『』、（）、〒→")
            & cmap
            & set(chars)
        )
        known += rng.sample(sorted(c for c in set(chars) & cmap if "一" <= c <= "鿿"), 65)
        cases = unknown + known
        for j in range(0, len(cases), 20):
            im = Image.new("RGB", (600, 1500), "white")
            draw = ImageDraw.Draw(im)
            rows = []
            for i, c in enumerate(cases[j : j + 20]):
                font = ImageFont.truetype(str(path), rng.choice([26, 30, 34]))
                left, right = rng.choice(
                    [("管理", "台帳"), ("支払", "金額合計"), ("申請書", "受付済"), ("計算", "結果")]
                )
                draw.text((50, 22 + 72 * i), left + c + right, fill="black", font=font)
                rows.append((left, c, right, c in unknown))
            yield im, rows


def mixed_pages(chars):
    """Check that narrow letters and digits inside Japanese text survive verification."""
    for name in ("ZenKurenaido-Regular", "SawarabiMincho-Regular", "BIZUDMincho-Bold"):
        path = Path(os.environ["FONT_DIR"]) / (name + ".ttf")
        with TTFont(path) as face:
            cmap = set(map(chr, face.getBestCmap()))
        font = ImageFont.truetype(str(path), 30)
        for cases in ("0123456789ABCFHMNOPX", "※×÷★"):
            image = Image.new("RGB", (560, 1480), "white")
            draw = ImageDraw.Draw(image)
            rows = []
            for c in cases:
                if c in chars and c in cmap:
                    draw.text(
                        (44, 24 + 72 * len(rows)), "決裁第" + c + "号申請", font=font, fill="black"
                    )
                    rows.append(("決裁第", c, "号申請", False))
            yield image, rows


def score(outputs, samples):
    total = hits = known = correct = flagged = 0
    for lines, (_, rows) in zip(outputs, samples, strict=True):
        for i, (left, char, right, unknown) in enumerate(rows):
            row = [
                line
                for line in lines
                if abs(np.mean([p[1] for p in line["box"]]) - (45 + 72 * i)) < 36
            ]
            if unknown:
                total += 1
                hits += any(
                    a["text"] == left + "■" + right
                    and a["has_unknown"]
                    and a["check"]
                    and a["unknown_spans"] == [[len(left), len(left) + 1]]
                    for a in row
                )
            else:
                known += 1
                correct += any(
                    a["text"] == left + char + right and not a["has_unknown"] for a in row
                )
                flagged += any(a["has_unknown"] for a in row)
    unknown_score = f"unknown={hits}/{total} " if total else ""
    return f"{unknown_score}known={correct}/{known} false_unknown={flagged}/{known}"


def predictions(outputs, samples):
    rows = {}
    for page, (lines, (_, cases)) in enumerate(zip(outputs, samples, strict=True)):
        for i, (left, char, right, unknown) in enumerate(cases):
            rows[page, i, left + char + right, unknown] = sorted(
                (a["text"], a["has_unknown"], a["unknown_spans"], a["check"])
                for a in lines
                if abs(np.mean([p[1] for p in a["box"]]) - (45 + 72 * i)) < 36
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="commercial",
        choices=("commercial", "commercial_lite", "commercial_lite_int8"),
    )
    parser.add_argument("--rust-bin", type=Path)
    parser.add_argument("--strict-parity", action="store_true")
    parser.add_argument("--mixed", action="store_true", help="Use the mixed alphanumeric controls")
    args = parser.parse_args()
    if args.strict_parity and not args.rust_bin:
        parser.error("--strict-parity requires --rust-bin")
    cv2.setNumThreads(1)
    pipe = OcrPlus(
        None,
        None,
        None,
        profile=args.profile,
        threads=4,
        second="models/g1_clean/line_body.onnx" if args.profile == "commercial" else None,
        second_skip=0.72,
    )
    samples = list((mixed_pages if args.mixed else pages)(pipe.read.chars))
    py = [pipe(np.asarray(im)) for im, _ in samples]
    print("Python", args.profile, score(py, samples), flush=True)
    if args.rust_bin:
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, (im, _) in enumerate(samples):
                paths.append(str(Path(tmp) / f"{i:03}.png"))
                im.save(paths[-1])
            result = Path(tmp) / "result.json"
            subprocess.run(
                [
                    str(args.rust_bin.resolve()),
                    "run",
                    "--ocr-dir",
                    str(Path(__file__).resolve().parent),
                    "--workers",
                    "1",
                    "--profile",
                    args.profile,
                    "--json",
                    str(result),
                    *paths,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            outputs = json.loads(result.read_text(encoding="utf8"))
            rs = [page["lines"] for page in outputs]
            print("Rust", args.profile, score(rs, samples))
            a, b = predictions(py, samples), predictions(rs, samples)
            differences = [key for key in a if a[key] != b[key]]
            for key in differences:
                print("DIFF", key, a[key], b[key])
            print("Different rows:", len(differences))
            if differences and args.strict_parity:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
