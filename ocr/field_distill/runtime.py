"""Replay all five views of the first 32 evaluation originals on one and four page workers.

The same four logical processors serve the Python or Rust page engine and the CPU field readers.
Save differences even when both systems abstain. Never use these results for model selection.
"""

import os
from collections import Counter

from field_audit.compare import compare
from field_audit.provenance import PROFILES
from .fixtures import MODES, ORDERS
from .sources import checked, digest, read_json, dump

N = 32
ENGINES = ("python1", "rust1", "rust4")
NAMES = ("current", "student")


def sample(folder, dest, split="exam", count=N):
    docs = read_json(folder / "manifest.json")["documents"]
    labels = read_json(folder / "truth.json")
    ids = {f"{split}-{i:04}-{mode}" for i in range(count) for mode in MODES}
    selected = [d for d in docs if d["id"] in ids]
    if len(selected) != len(ids) or {d["id"] for d in selected} != ids:
        raise ValueError("Missing replay image")
    truth = {d["id"]: labels[d["id"]] for d in selected}
    histogram = Counter(d["template"] for d in truth.values())
    if len(histogram) != len(ORDERS[split]) or len(set(histogram.values())) != 1:
        raise ValueError("Unbalanced template counts")
    dest.mkdir(exist_ok=True, parents=True)
    for d in selected:
        source = checked(folder / d["file"], d["sha256"])
        target = dest / d["file"]
        if not target.exists():
            os.link(source, target)
        checked(target, d["sha256"])
    for name, values in (("truth", truth), ("manifest", dict(documents=selected))):
        path = dest / (name + ".json")
        if path.exists():
            if read_json(path) != values:
                raise ValueError("A different replay split already exists")
        else:
            dump(path, values)
    return len(selected)


def validate(path, folder, frozen, profile, name, engine, pages, split):
    t = read_json(path / "timing.json")
    new = name == "student"
    pins = frozen["deploy"]["distilled"]["student"] if new else frozen["deploy"]["files"]
    if (
        t["pages"] != pages
        or t["profile"] != profile
        or t["workers"] != int(engine[-1])
        or t["engine"] != engine[:-1]
        or t["split"] != split
        or t["python_ort_threads"] != (4 if engine == "python1" else None)
        or t["field_threads"] != 4
        or t["model"] != pins["field.onnx"]
        or t["policy"] != pins[f"risk_{profile}.json"]
        or t["manifest"] != digest(folder / "manifest.json")
        or t["truth"] != digest(folder / "truth.json")
        or t["affinity"] != sorted(os.sched_getaffinity(0))
        or t["recheck"] != frozen["deploy"]["files"]["verify.onnx"]
        or t["shape"] != pins["marks.onnx"]
        or t["pairs"] != (pins["pairs.onnx"] if new else None)
    ):
        raise ValueError("Mismatched replay metadata")
    m = read_json(path / "metrics.json")["all"]
    proposed = m["stages"]["proposed"]
    return dict(
        **{k: v for k, v in t.items() if k not in {"source", "optional_heads"}},
        fields=proposed["fields"],
        exact=proposed["exact"],
        accepted=m["accepted"],
        wrong_auto=proposed["wrong_accepted"],
        silent_D=proposed["silent_D"],
        amount_wrong_auto=proposed["silent_amount_full"],
    )


def replay(root, binary, invoke, *, split="exam", count=N):
    home = root / "bench"
    frozen = read_json(home / "frozen.json")
    checked(binary, frozen["deploy"]["rust_binary"])
    out = home / "replay"
    folder = out / split
    pages = sample(root / "fit" / split, folder, split, count)
    results = dict(
        frozen=digest(home / "frozen.json"),
        sample=digest(folder / "manifest.json"),
        originals=count,
        pages=pages,
        runs={},
        parity={},
    )
    for i, profile in enumerate(PROFILES):
        by_name = {name: {} for name in NAMES}
        for j, engine in enumerate(ENGINES):
            for name in NAMES if (i + j) % 2 == 0 else reversed(NAMES):
                path = out / profile / name / engine
                if not (path / "metrics.json").exists():
                    invoke(
                        home / "logs" / f"replay-{profile}-{name}-{engine}.log",
                        "field_audit.benchmark",
                        out,
                        split,
                        path,
                        "--profile",
                        profile,
                        "--workers",
                        engine[-1],
                        "--threads",
                        4,
                        "--field-threads",
                        4,
                        "--recheck",
                        *(["--rust-bin", binary] if engine.startswith("rust") else []),
                        *(["--distilled"] if name == "student" else []),
                    )
                by_name[name][engine] = validate(path, folder, frozen, profile, name, engine, pages, split)
        results["runs"][profile] = by_name
        parity = {}
        for name in NAMES:
            base = out / profile / name
            parity[name] = {}
            for a, b in (("python1", "rust1"), ("rust1", "rust4")):
                parity[name][a + "_" + b] = compare(
                    folder / "truth.json",
                    base / a / "observations.jsonl",
                    base / b / "observations.jsonl",
                    base / f"{a}-{b}.jsonl",
                )
        results["parity"][profile] = parity
        print(
            "Replay",
            profile,
            "pages",
            pages,
            "values differing",
            parity["student"]["python1_rust1"]["values"],
            flush=True,
        )
    dump(out / "results.json", results)
