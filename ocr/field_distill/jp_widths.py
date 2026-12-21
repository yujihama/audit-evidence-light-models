"""Independent variable-width audit. Render whole native lines and pass the saved crops to the public reader."""

import argparse
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

from field_audit.line_review import prepare_line, read_lines
from .japanese import HOLD, PARENT, PINS, faces, parent, phrase
from .jp_eval import extra_training, check_reader, validate_extension
from .sources import checked, digest, dump, read_json

SIZES = {"dev": 384, "exam": 1536}
SEEDS = {"dev": 96312637, "exam": 93098011}
STYLES = ("native", "tilt", "dither", "shadow")


@lru_cache(maxsize=128)
def get_font(path, size):
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def render(text, path, size, rng):
    font = get_font(path, size)
    left, top, right, bottom = font.getbbox(text)
    x, y = rng.randint(1, 7), rng.randint(1, 6)
    canvas = Image.new("L", (right - left + 2 * x, bottom - top + 2 * y), 255)
    ImageDraw.Draw(canvas).text((x - left, y - top), text, font=font, fill=rng.randint(0, 32))
    return np.array(canvas)


def variants(a, seed):
    rng = np.random.default_rng(seed)
    h, w = a.shape
    yield a
    angle = rng.choice([-1, 1]) * rng.uniform(0.35, 1.25)
    pad = int(np.ceil(0.5 * w * abs(np.sin(np.deg2rad(angle)))))
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    mat[:, 2] += (1, pad)
    yield cv2.warpAffine(a, mat, (w + 2, h + 2 * pad), borderValue=255)
    v = cv2.GaussianBlur(a, (3, 3), rng.uniform(0.2, 0.6))
    cutoff = rng.uniform(132, 183)
    yield np.uint8(v + rng.normal(0, 5, (h, w)) >= cutoff) * 255
    # Held-out geometry, exposure and JPEG. No code from the training distortions is used.
    y, x = np.ogrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    z = x + rng.uniform(-0.55, 0.55) * y + rng.uniform(-0.55, 0.55)
    gain = 0.96 - rng.uniform(0.23, 0.42) * np.exp(-z * z / 0.23)
    gray = cv2.GaussianBlur(a, (5, 5), rng.uniform(0.30, 0.9)) * gain + rng.normal(0, 3, (h, w))
    ok, buf = cv2.imencode(
        ".jpg", gray.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 79))]
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    yield cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def generate(root, name):
    path = root / ("widths_" + name)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(path)
    path.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    training = read_json(root / "train" / "originals.json") + extra_training(root / "extra")
    previous = read_json(root / "dev" / "manifest.json")["rows"]
    if name == "exam":
        training.extend(extra_training(root / "context"))
        previous += read_json(root / "exam" / "manifest.json")["rows"]
        previous += read_json(root / "widths_dev" / "manifest.json")["rows"]
    used = {r["text"] for r in training + previous}
    table = faces(name)
    docs = []
    for i in range(SIZES[name] + SIZES[name] // 8):
        rng = random.Random(SEEDS[name] + i)
        held = bool(i % 2)
        size = rng.choice((13, 15, 17, 19, 21, 23, 25, 29, 32, 36))
        family = rng.choice([k for k in table if (k in HOLD[name]) == held])
        font, chars = table[family]
        if i < SIZES[name]:
            for _ in range(128):
                text, kind = phrase(name, rng, chars, random_text=i % 6 >= 4)
                if text not in used and set(text).issubset(chars):
                    used.add(text)
                    break
            else:
                raise ValueError("Repeated evaluation line")
            source = render(text, font, size, rng)
        else:
            kind, text = "blank", ""
            source = np.full((size, rng.randint(52, 385)), 255, np.uint8)
            if i % 2:
                source[:1] = 0
                source[-1:] = 0
        for view, img in zip(STYLES, variants(source, SEEDS[name] + 5 * i), strict=True):
            filename = f"{i:05}-{view}.png"
            ok, buf = cv2.imencode(".png", img)
            if not ok:
                raise RuntimeError("PNG encoding failed")
            dest = path / filename
            dest.write_bytes(buf.tobytes())
            docs.append(
                dict(
                    index=i,
                    text=text,
                    mode=view,
                    path=filename,
                    sha256=digest(dest),
                    face=family,
                    style="held" if held else "seen",
                    kind=kind,
                    size=size,
                    width=prepare_line(img).shape[1],
                )
            )
    dump(path / "manifest.json", dict(seed=SEEDS[name], parent=PINS, rows=docs))


def evaluate(root, name, model, threads, retry):
    parent()
    path = root / ("widths_" + name)
    manifest = read_json(path / "manifest.json")
    docs = manifest["rows"]
    if (
        manifest["parent"] != PINS
        or manifest["seed"] != SEEDS[name]
        or len(docs) != len(STYLES) * (SIZES[name] + SIZES[name] // 8)
    ):
        raise ValueError("Wrong evaluation manifest")
    measure(root, path, docs, STYLES, model, threads, retry)


def measure(root, path, docs, styles, model, threads, retry):
    from ocr_pipe import LineReader

    cv2.setNumThreads(1)
    crops = []
    for i, r in enumerate(docs):
        if r["index"] != i // len(styles) or r["mode"] != styles[i % len(styles)]:
            raise ValueError("Missing test view")
        data = checked(path / r["path"], r["sha256"]).read_bytes()
        crops.append(prepare_line(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)))
    body = model / "line_body.onnx"
    metadata = check_reader(model)
    if metadata is not None:
        validate_extension(root, docs, metadata)
    reader = LineReader(str(body), threads=threads, fix=False)
    if reader.fixes or reader.sess.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Expected an uncorrected CPU reader")
    reader(crops[:32])
    output = []
    start, cpu = time.perf_counter(), time.process_time()
    for off in range(0, len(docs), 64):
        values, conf, views = read_lines(reader, crops[off : off + 64], retry)
        output.extend(zip(values, conf, views, strict=True))
    elapsed, cpu = time.perf_counter() - start, time.process_time() - cpu
    rows = []
    totals = defaultdict(Counter)
    for r, (s, conf, records) in zip(docs, output, strict=True):
        t = r["text"]
        err = Counter(
            {"insert": "I", "delete": "D", "replace": "S"}[op] for op, *_ in Levenshtein.editops(t, s)
        )
        groups = (
            ["all", r["style"], r["mode"], r["kind"], "small" if r["size"] <= 17 else "regular"]
            if t
            else ["blank", "blank_" + r["mode"]]
        )
        for group in groups:
            totals[group].update(n=1, exact=int(s == t), chars=len(t), edits=sum(err.values()), **err)
        rows.append([r["index"], r["mode"], s, round(conf, 7), sum(err.values())])
    for c in totals.values():
        if c["chars"]:
            c["cer"] = round(c["edits"] / c["chars"], 7)
    dump(
        path / (model.name + ("_retry.json" if retry else ".json")),
        dict(
            body=digest(body),
            labels=digest(path / "manifest.json"),
            count=len(docs),
            metrics=totals,
            rows=rows,
            seconds=elapsed,
            cpu=cpu,
            threads=threads,
            retry=retry,
        ),
    )
    print(
        model.name,
        *[f"{k} {totals[k]['exact']}/{totals[k]['n']}" for k in ("all", *styles, "blank")],
        "CER",
        totals["all"]["cer"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=tuple(SIZES))
    p.add_argument("--generate", action="store_true")
    p.add_argument("--retry", action="store_true")
    p.add_argument("--model", type=Path, default=PARENT)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.generate:
        generate(args.root, args.name)
    evaluate(args.root, args.name, args.model, args.threads, args.retry)
