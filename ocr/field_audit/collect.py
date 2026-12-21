"""Collect observations from synthetic manifests only. No decision can see truth here."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .observe import observe
from .provenance import PROFILES, check_engine, fingerprint, optional_heads
from .vision import FieldReader


def by_filename(raw, docs):
    found = {}
    for name, result in raw:
        key = Path(name.replace("\\", "/")).name
        if key in found:
            raise ValueError(f"Duplicate output: {key}")
        found[key] = result
    if len(found) != len(docs) or set(found) != {d["file"] for d in docs}:
        raise ValueError("Missing or unexpected page IDs")
    return found


def collect(root, split, raw, output, model=None, profile="commercial_int8", recheck=False, lighting=False):
    data = root / split
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    docs = manifest["documents"]
    results = by_filename(json.loads(raw.read_text(encoding="utf-8")), docs)
    if [d["file"] for d in docs] != sorted(p.name for p in data.glob("*.png")):
        raise ValueError("Manifest does not match fixture directory")
    source = fingerprint(profile, True)
    heads = optional_heads(profile)
    from .image import MODEL

    risk = None
    if recheck:
        from .risk import Risk

        directory = model.parent if model else MODEL
        risk = Risk.load(directory / f"risk_{profile}.json")
    reader = FieldReader(
        model or MODEL / "field.onnx",
        recheck=recheck,
        lighting=lighting,
        guards=risk.config if risk and risk.config.get("pairs") else None,
    )
    if recheck:
        if (
            risk.config["visual_sha256"] != reader.sha256
            or risk.config.get("preprocessing") != reader.preprocessing
            or source != risk.config["source"]
            or heads != risk.config["optional_heads"]
            or risk.config["stroke_sha256"] != reader.stroke_sha256
            or risk.config["phase_sha256"] != reader.phase_sha256
        ):
            raise ValueError("Wrong first-stage model")
    start = time.perf_counter()
    cv2.setNumThreads(1)
    with output.open("w", encoding="utf-8") as out:
        for doc in docs:
            result = results[doc["file"]]
            check_engine(result, profile, True)
            encoded = (data / doc["file"]).read_bytes()
            if hashlib.sha256(encoded).hexdigest() != doc["sha256"]:
                raise ValueError("Changed fixture")
            image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            t = time.perf_counter()
            rows, extra = observe(image, doc["pages"][0], result, reader, risk=risk)
            elapsed = time.perf_counter() - t
            page = dict(
                id=doc["id"],
                split=split,
                sha256=doc["sha256"],
                model=reader.sha256,
                preprocessing=reader.preprocessing,
                recheck=reader.verifier.sha256 if reader.verifier else None,
                shape=reader.shape_guard.sha256 if reader.shape_guard else None,
                pairs=reader.pair_guard.sha256 if reader.pair_guard else None,
                stroke=reader.stroke_sha256,
                phase=reader.phase_sha256,
                source=source,
                optional_heads=heads,
                engine_ms=result.get("ms", {}),
                fields=rows,
                outside=extra,
                ms=elapsed * 1000,
            )
            out.write(json.dumps(page, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    print(split, len(results), f"{time.perf_counter() - start:.2f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("split")
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--profile", choices=PROFILES, default="commercial_int8")
    ap.add_argument("--recheck", action="store_true")
    ap.add_argument("--lighting", action="store_true")
    a = ap.parse_args()
    collect(
        a.root,
        a.split,
        a.raw or a.root / (a.split + ".raw.json"),
        a.output or a.root / (a.split + ".obs.jsonl"),
        a.model,
        a.profile,
        a.recheck,
        a.lighting,
    )
