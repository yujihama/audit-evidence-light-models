"""Small open-set OCR probe. Requires Pillow, fontTools and Noto Sans JP."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from checks import OcrPlus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="commercial",
                        choices=("commercial", "commercial_lite", "commercial_lite_int8"))
    parser.add_argument("--font-dir", default=os.getenv("FONT_DIR") or Path(__file__).resolve().parents[1] / "data/fonts_free")
    parser.add_argument("--save-image", type=Path, help="Save the exact RGB input for Rust parity tests")
    parser.add_argument("--rust-bin", type=Path, help="Also evaluate ocr-rs on the same PNG")
    parser.add_argument("--strict-parity", action="store_true", help="Fail on mismatching OCR results")
    args = parser.parse_args()
    if args.strict_parity and not args.rust_bin:
        parser.error("--strict-parity requires --rust-bin")
    path = Path(args.font_dir) / "NotoSansJP_wght.ttf"
    with TTFont(path) as face:
        cmap = face.getBestCmap()
    font = ImageFont.truetype(str(path), 32)
    cv2.setNumThreads(1)
    pipe = OcrPlus(None, None, None, profile=args.profile, threads=4,
                   second="models/g1_clean/line_body.onnx" if args.profile == "commercial" else None,
                   second_skip=0.72)
    # Never score a missing font glyph (tofu) as an unknown symbol.
    unknown = [c for c in "𠮷麒靑∑☃㊙∫♫♠♧◉∆㋐㌔⚠" if ord(c) in cmap and c not in pipe.read.chars]
    controls = [c for c in "恒※÷" if ord(c) in cmap and c in pipe.read.chars]
    if not unknown or not controls:
        parser.error("No usable unknown or control glyphs for this vocabulary and font")
    cases = unknown + controls
    image = Image.new("RGB", (680, 1600), "white")
    draw = ImageDraw.Draw(image)
    for i, glyph in enumerate(cases):
        draw.text((48, 25 + 70*i), f"確認{glyph}承認済", fill="black", font=font)
    if args.save_image:
        image.save(args.save_image)
    py_rows = score("Python", args.profile, pipe(np.asarray(image)), unknown, controls)
    if args.rust_bin:
        with tempfile.TemporaryDirectory() as tmp:
            png, result = Path(tmp) / "probe.png", Path(tmp) / "result.json"
            image.save(png)
            subprocess.run([str(args.rust_bin.resolve()), "run", "--ocr-dir", str(Path(__file__).resolve().parent),
                            "--workers", "1", "--profile", args.profile, "--json", str(result), str(png)],
                           check=True)
            lines = json.loads(result.read_text(encoding="utf8"))[0]["lines"]
            rs_rows = score("Rust", args.profile, lines, unknown, controls)
            different = [c for c, a, b in zip(cases, py_rows, rs_rows) if a != b]
            print("Python/Rust differences (text, unknown, spans, check):", different)
            if args.strict_parity and different:
                raise SystemExit(1)


def score(engine, profile, lines, unknown, controls):
    cases = unknown + controls
    marked = correct = 0
    outputs = []
    for i, glyph in enumerate(cases):
        row = [line for line in lines if abs(np.mean([p[1] for p in line["box"]]) - (48 + 70*i)) < 35]
        outputs.append(sorted((l["text"], l["has_unknown"], l["unknown_spans"], l["check"]) for l in row))
        if glyph in unknown:
            hit = any(line["text"] == "確認■承認済" and line["has_unknown"] and line["check"]
                      and line["unknown_spans"] == [[2, 3]] for line in row)
            marked += hit
        else:
            hit = any(line["text"] == f"確認{glyph}承認済" and not line["has_unknown"] for line in row)
            correct += hit
        print(glyph, "OK" if hit else "MISS", [line["text"] for line in row])
    print(f"{engine} {profile} unknown={marked}/{len(unknown)} known={correct}/{len(controls)}")
    return outputs


if __name__ == "__main__":
    main()
