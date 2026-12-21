"""Build paired clean/hard training strips from the 448 pinned risk originals, never a test image."""

import argparse
import hashlib
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from field_audit.image import CHARS, HEIGHT, STRIDE, WIDTH
from field_audit.observe import rule_mask
from field_audit.vision import make_strip, prepare

from .degrade import MODES, SEED, lost_glyphs, simulate
from .paper import load_bank
from .sources import FONTS_SHA, RISK_SHA, checked, digest, dump, pixels, read_json, risk_sources

ROOT = Path(__file__).resolve().parent
GLYPHS = {ch: i + 1 for i, ch in enumerate(CHARS)}
# Unlabelled, ambiguous crops get no character, transfer or length loss.
DTYPE = np.dtype(
    [
        ("image", "u1", (HEIGHT, WIDTH)),
        ("reference", "u1", (HEIGHT, WIDTH)),
        ("label", "u1", 24),
        ("length", "i1"),
        ("reject", "u1"),
        ("center", "<f4", 24),
    ]
)


def pair(sample, ink, original, text, boxes, bad, mode):
    """Map the teacher to the EXACT geometry selected from the degraded crop (including padding)."""
    strip, (ox, oy, sx, sy) = make_strip(ink, mode)
    sample["image"] = strip
    sample["reject"] = int(bad or any(ch not in GLYPHS for ch in text))
    if bad:
        sample["length"] = -1
        return
    # Pixel centres in cv2.resize are (x + 1/2) * scale - 1/2.
    matrix = np.array(((sx, 0, ox + (sx - 1) / 2), (0, sy, oy + (sy - 1) / 2)), np.float32)
    sample["reference"] = cv2.warpAffine(original, matrix, (WIDTH, HEIGHT))
    if text:
        if len(text) > 24 or len(text) != len(boxes):
            raise ValueError("Unexpected text or bounds")
        n = len(text)
        sample["length"] = n
        sample["label"][:n] = [GLYPHS.get(ch, GLYPHS["□"]) for ch in text]
        sample["center"][:n] = (boxes[:, [0, 2]].mean(1) * sx + ox) / STRIDE - 0.5


def visible(ink, signal, mode):
    """Intersection of counterfactual ink with what the actual resized reader can still see."""
    strip, (ox, oy, sx, sy) = make_strip(ink, mode)
    x = ((np.arange(ink.shape[1]) + 0.5) * sx + ox).astype(int)
    y = ((np.arange(ink.shape[0]) + 0.5) * sy + oy).astype(int)
    # Dilate by one input pixel to allow for the resize kernel, without padding the original mask.
    supported = cv2.dilate(strip, np.ones((3, 3), np.uint8))
    back = supported[y.clip(0, HEIGHT - 1)[:, None], x.clip(0, WIDTH - 1)]
    back[(y < 0) | (y >= HEIGHT), :] = 0
    back[:, (x < 0) | (x >= WIDTH)] = 0
    if mode == "binary":
        ink = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    return cv2.min(cv2.min(signal, ink), back)


def setup(risk, paper, dest, keep):
    global _sources, _bank, _dest, _keep, _risk, _samples
    cv2.setNumThreads(1)
    _sources = risk_sources(risk)
    _bank = paper
    _dest, _keep, _risk = dest, keep, risk
    _samples = np.load(dest / "strips.npy", mmap_mode="r+", allow_pickle=False)


def convert(spec):
    k, start = spec
    i, j = divmod(k, len(MODES))
    doc, gt = _sources[i]
    gray = pixels(_risk, doc)
    fields = doc["pages"][0]["fields"]
    mode, seed = MODES[j], SEED + 13 * i + j
    mat = (i * 47 + 17 * j) % len(_bank) if _bank is not None else None
    scan, delta = simulate(gray, mode, seed, None if mat is None else _bank[mat])
    binary = scan < 200
    if scan.shape != gray.shape or not np.any(scan != gray):
        raise ValueError("Unchanged or misaligned page")
    name = f"{doc['id'][:-5]}{mode}.png"
    data = cv2.imencode(".png", scan, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
    if _keep or i < 3:
        (_dest / "pages" / name).write_bytes(data)
    rows = _samples[start : start + len(fields)]
    rows[:] = np.zeros((), DTYPE)
    lost, stats = {}, Counter()
    for idx, f in enumerate(fields):
        key, box = f["id"], f["box"]
        x, y, r, b = box
        target = gt[key]
        text = target["text"]
        raw = gray[y:b, x:r]
        clean = 255 - raw
        clean[:2, :] = clean[-2:, :] = 0
        clean[:, :2] = clean[:, -2:] = 0
        boxes = np.asarray(target["glyphs"], dtype=np.int32).reshape(-1, 4) - [x, y, x, y]
        meta, ink, _ = prepare(scan[y:b, x:r], 0, rule_mask(binary, box))
        # Signal must survive the actual inference preprocessing, not just the paper simulation.
        view = ("original", "original", "original", "padded", "binary")[(k + idx) % 5]
        diff = visible(ink, delta[y:b, x:r], view)
        gone = lost_glyphs(raw, diff, boxes)
        bad = bool(gone or target["control"] == "obscured")
        if gone:
            lost[key] = gone
            stats["absent_chars"] += len(gone)
            stats["absent_marks"] += sum(text[n] in ",.-+" for n in gone)
            stats["absent_signs"] += int(0 in gone and text[0] in "+-")
        if not text and not meta["blank"]:
            bad = True
            stats["noisy_blank"] += 1
        pair(rows[idx], ink, clean, text, boxes, bad, view)
        stats["fields"] += 1
        stats["masked"] += int(bad)
        stats["eligible"] += int(not bad and bool(text) and not rows[idx]["reject"])
    return dict(
        source=doc["id"],
        mode=mode,
        seed=seed,
        material=mat,
        sha256=hashlib.sha256(data).hexdigest(),
        start=start,
        file=name,
        stats=dict(stats),
        missing=lost,
    )


def build(risk, dest, paper, workers, keep):
    start = time.monotonic()
    originals = risk_sources(risk)
    if dest.resolve() == risk.resolve():
        raise ValueError("Do not write to training originals")
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "cache.json").exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    (dest / "pages").mkdir(exist_ok=True)
    bank = load_bank(paper, read_json(ROOT / "paper.lock.json")["sha256"]) if paper else None
    jobs, n = [], 0
    for _, gt in originals:
        for _ in MODES:
            jobs.append((len(jobs), n))
            n += len(gt)
    store = np.lib.format.open_memmap(dest / "strips.npy", mode="w+", dtype=DTYPE, shape=(n,))
    del store
    records, totals = [], Counter()
    with mp.get_context("spawn").Pool(workers, initializer=setup, initargs=(risk, bank, dest, keep)) as pool:
        for item in pool.imap(convert, jobs, chunksize=6):
            records.append(item)
            totals.update(item["stats"])
            if len(records) % 240 == 0:
                print(len(records), f"{time.monotonic() - start:.1f}s", flush=True)
    if len(records) != len(jobs) or len({r["sha256"] for r in records}) != len(jobs):
        raise ValueError("Missing or duplicate variants")
    meta = dict(
        algorithm="paper-v2",
        source=RISK_SHA,
        fonts=FONTS_SHA,
        seed=SEED,
        modes=list(MODES),
        originals=len(originals),
        paper=digest(paper / "paper.json") if paper else None,
        archive=digest(dest / "strips.npy"),
        totals=dict(totals),
        pages=records,
    )
    dump(dest / "cache.json", meta)
    print(dict(totals), digest(dest / "cache.json"), f"{time.monotonic() - start:.1f}s", flush=True)


def load(path):
    pin = read_json(ROOT / "cache.lock.json")
    data = read_json(path / "cache.json")
    key = "paper" if data["paper"] else "uniform"
    checked(path / "cache.json", pin[key])
    if data["source"] != RISK_SHA or data["fonts"] != FONTS_SHA:
        raise ValueError("Unapproved source")
    if data["paper"] and data["paper"] != read_json(ROOT / "paper.lock.json")["sha256"]:
        raise ValueError("Wrong paper references")
    a = np.load(checked(path / "strips.npy", data["archive"]), mmap_mode="r", allow_pickle=False)
    if a.dtype != DTYPE or len(a) != data["totals"]["fields"]:
        raise ValueError("Unexpected augmented corpus")
    return a, key, data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("risk", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--paper", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--keep", action="store_true")
    args = cli.parse_args()
    build(args.risk, args.dest, args.paper, args.workers, args.keep)
