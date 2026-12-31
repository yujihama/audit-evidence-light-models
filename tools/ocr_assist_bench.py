"""Blind, paired CPU runs of demo_app.run. This executable never opens the answer file."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OCR = ROOT / "ocr"
ARMS = ("off", "auto", "declared")


def orders(arms):
    # Each arm is measured first, second and last on every page over three rounds.
    return tuple(
        order[i:] + order[:i] for order in (arms, arms[::-1]) for i in range(3)
    )


ORDERS = orders(ARMS)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(data):
    return sha(json.dumps(data, sort_keys=True, ensure_ascii=False).encode())


def fingerprint():
    names = [
        "ocr/" + name
        for name in (
            "demo_app.py",
            "demo_regions.py",
            "demo_columns.py",
            "demo_assist.py",
            "demo_autofill.py",
            "demo_app.css",
            "demo_output.mjs",
            "demo_app.js",
            "demo_app.html",
            "table_pipe.py",
            "examples/field_audit/manifest.json",
            "examples/field_distill/manifest.json",
            "demo_fields.py",
            "page_pool.py",
            "domain.py",
            "checks.py",
            "ocr_pipe.py",
            "pin.py",
            "profiles/commercial_int8.json",
            "field_audit/printed.py",
            "field_audit/crop_only.lock.json",
            "field_audit/print_only.lock.json",
            "field_audit/evidence.py",
            "field_audit/observe.py",
            "field_audit/line_review.py",
            "field_audit/crop_reader.py",
            "field_audit/recheck.py",
            "field_audit/vision.py",
            "models/field_clean/verify.json",
            "models/field_clean/verify.onnx",
        )
    ] + [
        "tools/" + name
        for name in (
            "ocr_assist_cases.py",
            "ocr_assist_transfer.py",
            "ocr_autofill_cases.py",
            "ocr_assist_bench.py",
            "ocr_assist_score.py",
            "ocr_assist_exports.mjs",
        )
    ]
    return {n: sha((ROOT / n).read_bytes()) for n in names}


def base_output(result):
    return {
        k: result[k]
        for k in (
            "w",
            "h",
            "lines",
            "tables",
            "seals",
            "icons",
            "side",
            "up",
            "profile",
        )
    }


def run(data, directory, rounds, table, verify_edits=False):
    arms = ("review", "auto", "declared") if verify_edits else ARMS
    sequences = orders(arms)
    decisions = {
        arm: dict(
            assist=arm != "off", auto_apply=verify_edits and arm in ("auto", "declared")
        )
        for arm in arms
    }
    meta = json.loads((data / "generation.json").read_bytes())
    files = sorted(data.glob("*.png"))
    if len(files) != meta["count"] or rounds < 1:
        raise ValueError("Invalid page or run count")
    directory.mkdir(exist_ok=False, parents=True)
    if any(os.getenv(k) for k in ["OCR_RUST_URL", "OCR_ASSIST_MANIFEST", "LITE"]):
        raise ValueError("Use the local Python CPU demo without external overrides")
    sys.argv = [str(OCR / "demo_app.py"), "8765", "commercial_int8", "1"]
    sys.path.insert(0, str(OCR))
    import demo_app as demo
    import cv2
    import onnxruntime as ort
    import psutil

    affinity = psutil.Process().cpu_affinity()
    if len(affinity) < demo.LOGICAL_CPUS:
        raise RuntimeError("Unexpected CPU affinity for this demo")

    # All three arms warm up on a bundled example, never on the evaluation pages.
    manifest = str(data / "inventory.json")
    options = dict(force="commercial_int8", do_table=table, do_seal=True, workers_tag=1)
    if table and not demo.TABLE_AVAILABLE:
        raise ValueError("The requested table model is disabled")
    for mode in arms:
        if mode == "declared":
            os.environ["OCR_ASSIST_MANIFEST"] = manifest
            demo.DA.catalog(manifest)
        warm = demo.run(demo.DA.SAMPLES[0].read_bytes(), **decisions[mode], **options)
        if "error" in warm or (mode != "off" and warm["assist"]["state"] != "done"):
            raise ValueError("Model warm-up failed")
    os.environ.pop("OCR_ASSIST_MANIFEST", None)
    config = dict(
        cpu=platform.processor(),
        platform=platform.system(),
        python=platform.python_version(),
        cv=cv2.__version__,
        ort=ort.__version__,
        date_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        available_logic=demo.LOGICAL_CPUS,
        affinity=affinity,
        physical=demo.PHYS_CORES,
        det_threads=demo._DET_TH,
        read_threads=demo._READ_TH,
        seal_threads=demo._SEAL_TH,
        assist_threads=demo._DET_TH,
        batch_parallel=demo._BATCH_PAR,
        sub_parallel=demo._SUB_PAR,
        cv_threads=cv2.getNumThreads(),
        options=options,
        rounds=rounds,
        orders=sequences,
        decisions=decisions,
        dataset=meta,
        fingerprint=fingerprint(),
        weight_hashes={
            name: sha((OCR / name).read_bytes())
            for value in warm["models_used"].values()
            for name in value.split(", ")
        },
        readers=demo.DA._reader(demo._DET_TH).readers.fingerprints,
        jp=demo.DA._reader(demo._DET_TH).reviewer.models,
    )
    (directory / "freeze.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(
        "Frozen",
        directory,
        digest(config),
        len(files),
        "pages",
        rounds,
        "rounds",
        flush=True,
    )
    with (directory / "results.jsonl").open(
        "x", encoding="utf8", newline="\n"
    ) as stream:
        for cycle in range(rounds):
            for index, path in enumerate(files):
                raw = path.read_bytes()
                file_sha = sha(raw)
                order = sequences[(index % 2) * 3 + (index // 2 + cycle) % 3]
                for arm in order:
                    if arm == "declared":
                        os.environ["OCR_ASSIST_MANIFEST"] = manifest
                    else:
                        os.environ.pop("OCR_ASSIST_MANIFEST", None)
                    cpu = time.process_time_ns()
                    wall = time.perf_counter_ns()
                    r = demo.run(raw, **decisions[arm], **options)
                    elapsed = time.perf_counter_ns() - wall
                    busy = time.process_time_ns() - cpu
                    if "error" in r:
                        raise RuntimeError(r["error"])
                    base = base_output(r)
                    assist = r.get("assist")
                    if arm == "off":
                        assert assist is None
                    else:
                        assert assist["state"] in ("done", "empty"), assist["errors"]
                        assert assist["inventory"] == (
                            "matched" if arm == "declared" else "automatic"
                        )
                        assert not assist["coverage_verified"]
                        assert assist["auto_enabled"] == decisions[arm]["auto_apply"]
                        assert assist["auto_applied"] == sum(
                            f["auto_value"] is not None for f in assist["items"]
                        )
                        if not decisions[arm]["auto_apply"]:
                            assert not assist["auto_applied"]
                            assert assist["text"] == "\n".join(
                                line["text"] for line in r["lines"]
                            )
                    stable = {k: v for k, v in (assist or {}).items() if k != "ms"}
                    record = dict(
                        file=path.name,
                        sha256=file_sha,
                        arm=arm,
                        cycle=cycle,
                        base=digest(base),
                        review=digest(stable),
                        wall_ms=elapsed / 1e6,
                        cpu_ms=busy / 1e6,
                        stage_ms=r["ms"],
                        assist_ms=(assist or {}).get("ms", 0),
                    )
                    if cycle == 0:
                        record["result"] = {
                            k: r[k]
                            for k in (
                                "w",
                                "h",
                                "lines",
                                "side",
                                "up",
                                "profile",
                                "assist",
                            )
                            if k in r
                        }
                    stream.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                stream.flush()
                if (index + 1) % 10 == 0 or index == len(files) - 1:
                    print(cycle + 1, index + 1, flush=True)
    if psutil.Process().cpu_affinity() != affinity:
        raise RuntimeError("CPU affinity changed during the run")
    if fingerprint() != config["fingerprint"]:
        raise ValueError("Source changed during the measurement")
    print("Results", sha((directory / "results.jsonl").read_bytes()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("new_results", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--table", action="store_true")
    p.add_argument(
        "--verify-edits",
        action="store_true",
        help="Compare review-only with actual auto-apply, then repeat with declared fields",
    )
    args = p.parse_args()
    run(
        args.data.resolve(),
        args.new_results.resolve(),
        args.rounds,
        args.table,
        args.verify_edits,
    )
