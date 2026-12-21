"""Run one isolated Linux/WSL CPU benchmark per invocation on synthetic pages.

Use taskset for CPU placement. End-to-end wall time includes engine start and
document reconciliation, excluding evaluation and saving the diagnostic report.
"""

import argparse
import csv
import io
import json
import os
import platform
import resource
import subprocess
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .__main__ import run_documents, validate
from .bundle import load_bundle
from .engine import PythonEngine, RustEngine
from .evaluate import evaluate, report_candidate, score_candidate
from .evidence import bounds, norm
from .image import ROOT
from .ledger import reconcile_intake
from .observe import original_fields, slots
from .provenance import PROFILES, digest, fingerprint, optional_heads


def cpu_usage():
    own = resource.getrusage(resource.RUSAGE_SELF)
    sub = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + sub.ru_utime + sub.ru_stime


def percentiles(values):
    return dict(p50=round(float(np.median(values)), 2), p95=round(float(np.percentile(values, 95)), 2))


def table_metrics(stats, tables, spec, source, truth):
    """Report display, CSV and cell agreement separately. Never repair the audit values here."""
    stats.update(tables=len(tables), pages_with_table=int(bool(tables)))
    cell_map = {}
    for tb in tables:
        grid = tb["grid"]
        saved = list(csv.reader(io.StringIO(tb["csv"])))
        stats["csv_grid_diffs"] += int(saved != grid)
        for c in tb["cells"]:
            val = c["text"]
            stats.update(cells=1, cell_grid_diffs=int(grid[c["r0"]][c["c0"]] != val))
            left, top, right, bottom = bounds(c["poly"])
            for f in spec["fields"]:
                x, y, r, b = f["box"]
                area = max(0, min(r, right) - max(x, left)) * max(0, min(b, bottom) - max(y, top))
                if area >= 0.60 * max((right - left) * (bottom - top), (r - x) * (b - y)):
                    cell_map.setdefault(f["id"], []).append(val)
    for key, values in cell_map.items():
        if len(values) != 1:
            stats.update(multiple_grid_matches=1)
            continue
        actual = norm(values[0])
        stats.update(
            aligned=1,
            grid_text_exact=int(actual == norm(truth[key]["text"])),
            grid_vs_line_diff=int(actual != norm(source[key])),
        )


def legacy(args, docs, paths):
    """Old run --json returned an array only. Check its stdout IDs as an independent ordering guard."""
    raw = args.out / "legacy.raw.json"
    command = [
        str(args.legacy_bin.resolve()),
        "run",
        "--ocr-dir",
        str(args.legacy_ocr.resolve()),
        "--profile",
        args.profile,
        "--workers",
        str(args.workers),
        "--table",
        "--json",
        str(raw),
    ]
    env = os.environ.copy()
    env.pop("OCR_EVIDENCE", None)
    log = subprocess.run(
        command + list(map(str, paths)),
        check=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=3600,
    )
    times = (time.perf_counter(), cpu_usage())
    (args.out / "engine.log").write_text(log.stdout + log.stderr, encoding="utf-8")
    ids = [line[3:].split(": ", 1)[0] for line in log.stdout.splitlines() if line.startswith("== ")]
    if ids != list(map(str, paths)) or "table_compiled=true" not in log.stdout:
        raise ValueError("Legacy page order or engine configuration mismatch")
    results = json.loads(raw.read_text(encoding="utf-8"))
    if len(results) != len(docs):
        raise ValueError("Legacy page count mismatch")
    return results, times


def run(args):
    folder = args.root / args.split
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    validate(manifest)
    docs = manifest["documents"]
    paths = [folder / d["file"] for d in docs]
    if not docs or any(
        len(d["pages"]) != 1 or d["sha256"] != digest(path) or not d["id"].startswith(args.split + "-")
        for d, path in zip(docs, paths)
    ):
        raise ValueError("Expected unmodified synthetic documents")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    table = Counter()
    ocr_ms, audit_ms, total_ms = [], [], []
    t0, cpu0 = time.perf_counter(), cpu_usage()
    if args.legacy_bin:
        engine_name = "legacy_rust"
        pages, (t1, cpu1) = legacy(args, docs, paths)
        source = dict(binary=digest(args.legacy_bin))
    else:
        source = fingerprint(args.profile, True)
        heads = optional_heads(args.profile)
        reader, risk, cfg_file = load_bundle(
            args.profile, source, heads, args.field_threads, args.recheck, args.distilled
        )
        if args.rust_bin:
            engine_name = "rust"
            engine = RustEngine(args.rust_bin, args.profile, workers=args.workers)
        else:
            engine_name = "python"
            if args.workers != 1:
                raise ValueError("Python worker count is one. Use --threads for ONNX intra-op threads.")
            engine = PythonEngine(args.profile, threads=args.threads)
        records = run_documents(
            docs, folder, engine, reader, risk, dpi=216, batch=max(8, args.workers * 4) if args.rust_bin else 1
        )
        report = reconcile_intake(manifest, records)
        t1, cpu1 = time.perf_counter(), cpu_usage()
        if report["statuses"].get("処理失敗"):
            raise RuntimeError(
                next(
                    p
                    for d in report["documents"]
                    for p in d["pages"]
                    if any(f["status"] == "処理失敗" for f in p["fields"])
                )
            )
        pages = [d["pages"][0] for d in report["documents"]]
    # Snapshot RSS before offline scoring allocations.
    own_rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    child_rss = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1)
    # Only the scorer sees truth.
    gt = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    observed = out / "observations.jsonl"
    counts = Counter()
    with observed.open("w", encoding="utf-8") as stream:
        for doc, result in zip(docs, pages):
            key = doc["id"]
            spec = doc["pages"][0]
            labels = gt[key]["fields"]
            if args.legacy_bin:
                if result["profile"] != args.profile or result["models_used"].get("seal"):
                    raise ValueError("Incorrect legacy profile")
                original = original_fields(result["lines"], spec["fields"], spec["rotation"])
                values = {}
                for f in spec["fields"]:
                    value, flagged = original.get(f["id"], ("", False))
                    values[f["id"]] = value
                    score_candidate(counts, labels[f["id"]]["text"], value, flagged, f["kind"])
                outside = sum(not slots(line, spec["fields"])[0] for line in result["lines"])
                table.update(outside=outside)
                ms = result["ms"]
                ocr_ms.append(ms["OCR 合計"] + ms["表の構造"])
                record = dict(id=key, sha256=doc["sha256"], original=original)
            else:
                ms = result["times"]
                ocr_ms.append(ms["ページ全体"])
                audit_ms.append(ms["欄照合"])
                total_ms.append(ocr_ms[-1] + audit_ms[-1])
                values = {f["id"]: f["source_text"] for f in result["fields"]}
                record = dict(
                    id=key,
                    split=args.split,
                    sha256=doc["sha256"],
                    model=reader.sha256,
                    preprocessing=reader.preprocessing,
                    stroke=reader.stroke_sha256,
                    phase=reader.phase_sha256,
                    source=source,
                    optional_heads=heads,
                    recheck=reader.verifier.sha256 if reader.verifier else None,
                    shape=reader.shape_guard.sha256 if reader.shape_guard else None,
                    pairs=reader.pair_guard.sha256 if reader.pair_guard else None,
                    engine_ms=ms,
                    fields=result["fields"],
                    outside=result["outside"],
                )
            table_metrics(table, result["tables"], spec, values, labels)
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    n = len(pages)
    timing = dict(
        engine=engine_name,
        profile=args.profile,
        split=args.split,
        pages=n,
        workers=args.workers,
        python_ort_threads=args.threads if engine_name == "python" else None,
        field_threads=args.field_threads if not args.legacy_bin else None,
        affinity=sorted(os.sched_getaffinity(0)),
        kernel=platform.release(),
        ort=ort.__version__,
        manifest=digest(folder / "manifest.json"),
        truth=digest(folder / "truth.json"),
        table=dict(table),
        total_wall_s=round(t1 - t0, 3),
        total_cpu_s=round(cpu1 - cpu0, 3),
        cpu_ms_page=round((cpu1 - cpu0) * 1000 / n, 2),
        wall_ms_page=round((t1 - t0) * 1000 / n, 2),
        pages_per_second=round(n / (t1 - t0), 4),
        parent_peak_mib=own_rss,
        child_peak_mib=child_rss,
        ocr_ms=percentiles(ocr_ms),
        source=source,
        seal=False,
    )
    if args.legacy_bin:
        metrics = dict(before=report_candidate(counts))
    else:
        timing.update(
            field_ms=percentiles(audit_ms),
            page_stages_ms=percentiles(total_ms),
            policy=digest(cfg_file),
            model=reader.sha256,
            preprocessing=reader.preprocessing,
            stroke=reader.stroke_sha256,
            phase=reader.phase_sha256,
            recheck=reader.verifier.sha256 if reader.verifier else None,
            shape=reader.shape_guard.sha256 if reader.shape_guard else None,
            shape_config=digest(cfg_file.parent / "marks.json") if reader.shape_guard else None,
            pairs=reader.pair_guard.sha256 if reader.pair_guard else None,
            optional_heads=heads,
        )
        metrics = evaluate(folder, observed, risk, out / "fields.json")
    for file, obj in [("timing", timing), ("metrics", metrics)]:
        (out / (file + ".json")).write_text(
            json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8"
        )
    print(
        {
            k: timing[k]
            for k in (
                "engine",
                "profile",
                "workers",
                "pages",
                "cpu_ms_page",
                "wall_ms_page",
                "pages_per_second",
                "ocr_ms",
            )
        },
        flush=True,
    )
    if "all" in metrics:
        print(
            {
                k: metrics["all"][k]
                for k in (
                    "accepted",
                    "accepted_correct",
                    "accepted_D_or_amount",
                    "automatic_rate",
                    "accepted_accuracy",
                )
            },
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "split", choices=["tune", "test", "stress", "novel", "confirm", "unseen", "drill", "exam", "symbols", "formatcheck", "formatdev", "shapedev", "punctdev", "punct"]
    )
    p.add_argument("out", type=Path)
    p.add_argument("--profile", choices=PROFILES, default="commercial_int8")
    p.add_argument("--workers", type=int, choices=[1, 4], default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--field-threads", type=int, choices=range(1, 5), default=4)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--rust-bin", type=Path)
    group.add_argument("--legacy-bin", type=Path)
    p.add_argument("--legacy-ocr", type=Path, default=ROOT)
    p.add_argument("--recheck", action="store_true")
    p.add_argument("--distilled", action="store_true")
    a = p.parse_args()
    if a.legacy_bin and a.distilled:
        p.error("The legacy engine cannot load the field reader")
    a.root, a.out = a.root.resolve(), a.out.resolve()
    run(a)
