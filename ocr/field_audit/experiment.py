"""One-at-a-time CPU comparisons on held-out fixtures only (Linux/WSL, use taskset)."""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .image import ROOT
from .provenance import digest
from .verify import inventory


def freeze(args):
    state = inventory(args.root, args.rust_bin, check_fonts=True)
    state.update(
        affinity=sorted(os.sched_getaffinity(0)),
        system=platform.platform(),
        selection="Fixed prior to evaluation. No fitting on test, stress, novel, confirm or unseen.",
        primary="confirm" if args.confirm else "test",
        recheck=args.confirm,
        objectives=dict(automatic_rate_min=0.85, accepted_accuracy_min=0.995, accepted_D_or_amount_max=0),
    )
    paths = [
        *Path(__file__).parent.glob("*.py"),
        *(ROOT / p for p in ("checks.py", "domain.py", "ocr_pipe.py", "page_pool.py", "table_pipe.py")),
        *(ROOT.parent / "rust" / "src").glob("*.rs"),
    ]
    state["code"] = {p.relative_to(ROOT.parent).as_posix(): digest(p) for p in sorted(paths)}
    if args.legacy_bin:
        state["legacy"] = digest(args.legacy_bin)
        profiles = args.legacy_ocr / "profiles"
        state["legacy_profiles"] = {
            p: digest(profiles / (p + ".json")) for p in ("commercial_int8", "commercial")
        }
    return state


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rust-bin", required=True, type=Path)
    ap.add_argument("--legacy-bin", type=Path)
    ap.add_argument("--legacy-ocr", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--confirm",
        action="store_true",
        help="Use the fresh confirmation set and compare independent verification on/off",
    )
    args = ap.parse_args()
    if bool(args.legacy_bin) != bool(args.legacy_ocr):
        ap.error("Provide the pre-change reader and its profiles together")
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "frozen.json"
    state = freeze(args)
    if lock.exists():
        if not args.resume or json.loads(lock.read_text(encoding="utf-8"))["state"] != state:
            raise ValueError("Existing run. Resume only with the original code, inputs and weights")
    else:
        if any(out.iterdir()):
            raise ValueError("Use an empty results directory")
        write(lock, dict(utc=datetime.now(timezone.utc).isoformat(), state=state))
    print("Frozen", digest(lock), state["affinity"], flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("OCR_EVIDENCE", None)

    def execute(task, *arguments):
        subprocess.run([sys.executable, "-m", "field_audit." + task, *map(str, arguments)], check=True, env=env)

    def bench(split, short, engine, workers=1):
        name = f"{split}-{short}-{engine}{workers}"
        dest = out / name
        if args.resume and (dest / "metrics.json").is_file() and (dest / "timing.json").is_file():
            return dest
        opts = ["--profile", "commercial_int8" if short == "int8" else "commercial", "--workers", workers]
        if args.confirm and engine in ("rust", "python"):
            opts.append("--recheck")
        if engine in ("rust", "plain"):
            opts.extend(["--rust-bin", args.rust_bin])
        elif engine == "old":
            opts.extend(["--legacy-bin", args.legacy_bin, "--legacy-ocr", args.legacy_ocr])
        else:
            opts.extend(["--threads", 4])
        print(datetime.now(timezone.utc).isoformat(), name, flush=True)
        execute("benchmark", root, split, dest, *opts)
        return dest

    def compare(split, first, second, name):
        execute(
            "compare",
            root / split / "truth.json",
            first / "observations.jsonl",
            second / "observations.jsonl",
            out / (name + ".json"),
        )

    # Keep the two serial Rust comparisons adjacent. Change order for the second profile.
    single = {}
    primary = state["primary"]
    for short in ("int8", "std"):
        if args.legacy_bin and short == "int8":
            bench(primary, short, "old")
        if args.confirm and short == "int8":
            bench(primary, short, "plain")
        single[short] = bench(primary, short, "rust")
        if args.confirm:
            plain = bench(primary, short, "plain") if short == "std" else out / f"{primary}-{short}-plain1"
            compare(primary, plain, single[short], f"{primary}-{short}-recheck")
        if args.legacy_bin and short == "std":
            bench(primary, short, "old")
        if args.legacy_bin:
            execute(
                "compare",
                root / primary / "truth.json",
                out / f"{primary}-{short}-old1" / "observations.jsonl",
                single[short] / "observations.jsonl",
                out / f"{primary}-{short}-history.json",
                "--historical",
            )
    compare(primary, single["int8"], single["std"], primary + "-profiles")
    for short in ("int8", "std"):
        py = bench(primary, short, "python")
        compare(primary, single[short], py, f"{primary}-{short}-parity")
    for short in ("int8", "std"):
        many = bench(primary, short, "rust", 4)
        compare(primary, single[short], many, f"{primary}-{short}-workers")
    challenges = ("stress", "novel", "unseen") if args.confirm else ("stress", "novel")
    for split in challenges:
        for short in ("int8", "std"):
            if split == "unseen":
                plain = bench(split, short, "plain")
            rust = bench(split, short, "rust")
            if split == "unseen":
                compare(split, plain, rust, f"{split}-{short}-recheck")
            py = bench(split, short, "python")
            compare(split, rust, py, f"{split}-{short}-parity")
    for engine in ("rust", "python"):
        opt = ["--rust-bin", args.rust_bin] if engine == "rust" else []
        if args.confirm:
            opt.append("--recheck")
        execute("intervene", root / primary, out / ("drop-" + engine + ".json"), "--count", 16, *opt)
    if freeze(args) != state:
        raise RuntimeError("Evaluation inputs, code or weights changed during execution")
    write(out / "finished.json", dict(utc=datetime.now(timezone.utc).isoformat(), frozen=digest(lock)))


if __name__ == "__main__":
    main()
