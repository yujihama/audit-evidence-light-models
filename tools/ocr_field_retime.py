"""Time the deployed runtime again on the locked pages without refitting or changing the decisions."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from field_audit.compare import compare
from field_audit.experiment import freeze, write
from field_audit.image import ROOT
from field_audit.provenance import digest
from field_audit.shape_guard import ShapeGuard


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def plan(args):
    lock = args.reference / "frozen.json"
    if digest(lock) != read(args.reference / "finished.json")["frozen"]:
        raise ValueError("Reference experiment is incomplete")
    current = freeze(args)
    previous = read(lock)["state"]
    for key in (
        "affinity",
        "corpus",
        "recheck",
        "primary",
        "files",
        "versions",
        "rust_binary",
        "system",
    ):
        if current[key] != previous[key]:
            raise ValueError("Incomparable runs: " + key)
    code = current["code"]
    modified = {k: v for k, v in code.items() if previous["code"].get(k) != v}
    opts = ShapeGuard(threads=4).net.get_session_options()
    spin = opts.get_session_config_entry("session.intra_op.allow_spinning")
    if spin != "0":
        raise ValueError("Shape detector still permits spinning")
    return dict(
        reference=digest(lock),
        driver=digest(__file__),
        modified=modified,
        affinity=current["affinity"],
        corpus=current["corpus"]["confirm"],
        shape_spin=spin,
    )


def timings(record):
    return {k: v for k, v in record.items() if k not in ("source", "optional_heads")}


def rerun(args):
    state = plan(args)
    args.dest.mkdir(parents=True, exist_ok=True)
    lock = args.dest / "plan.json"
    if lock.exists():
        if not args.resume or read(lock)["state"] != state:
            raise ValueError("Use a new destination or resume the same locked run")
    elif any(args.dest.iterdir()):
        raise ValueError("Use an empty directory")
    else:
        write(lock, dict(state=state, utc=datetime.now(timezone.utc).isoformat()))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("OCR_EVIDENCE", None)
    runs = {}
    for engine in ("python1", "rust1", "rust4"):
        for name in ("int8", "std"):
            key = f"confirm-{name}-{engine}"
            before, after = args.reference / key, args.dest / key
            previous = read(before / "timing.json")
            if not (args.resume and (after / "metrics.json").exists()):
                cmd = [
                    sys.executable,
                    "-m",
                    "field_audit.benchmark",
                    args.root,
                    "confirm",
                    after,
                    "--profile",
                    previous["profile"],
                    "--workers",
                    str(previous["workers"]),
                    "--recheck",
                ]
                if engine.startswith("rust"):
                    cmd += ["--rust-bin", args.rust_bin]
                print(datetime.now(timezone.utc).isoformat(), key, flush=True)
                subprocess.run(cmd, check=True, cwd=ROOT, env=env)
            current = read(after / "timing.json")
            if set(previous) != set(current):
                raise ValueError("Inconsistent timing metadata")
            for key2 in previous:
                if key2.startswith(
                    ("total_", "wall_", "cpu_", "parent_", "child_", "pages_per_")
                ) or key2.endswith("_ms"):
                    continue
                if previous[key2] != current[key2]:
                    raise ValueError(f"Changed inputs for {key}: {key2}")
            diff = compare(
                args.root / "confirm/truth.json",
                before / "observations.jsonl",
                after / "observations.jsonl",
                args.dest / (key + ".diff.jsonl"),
            )
            runs[key] = dict(
                previous=timings(previous),
                current=timings(current),
                metrics_equal=read(before / "metrics.json") == read(after / "metrics.json"),
                reference_fields=digest(before / "fields.json"),
                new_fields=digest(after / "fields.json"),
                differences=diff,
            )
            print(key, "differences", diff, flush=True)
    if plan(args) != state:
        raise ValueError("Inputs changed during measurement")
    write(
        args.dest / "runtime.json",
        dict(**read(lock), runs=runs, finished=datetime.now(timezone.utc).isoformat()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--rust-bin", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.set_defaults(legacy_bin=None, confirm=True)
    args = parser.parse_args()
    args.root, args.reference, args.dest = (
        args.root.resolve(),
        args.reference.resolve(),
        args.dest.resolve(),
    )
    args.rust_bin = args.rust_bin.resolve(strict=True)
    rerun(args)
