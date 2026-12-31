"""Time the independent, review-only reader on the exact same manifest as the page reader.

Ground truth is opened only after the last prediction is written. The two
source transcripts, optional vote and selector all see the same input boxes.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import cv2
from rapidfuzz.distance import Levenshtein

from field_audit.__main__ import run_documents, validate
from field_audit.crop_reader import withholding
from field_audit.printed import Regions
from .sources import read_json, digest, dump


def record(field):
    if (
        field["auto_value"] is not None
        or field["coverage_verified"]
        or field.get("line_review", {}).get("auto_value") is not None
        or field.get("error")
        or field["status"] == "処理失敗"
    ):
        raise ValueError("Failed, unaccounted, or independently accepted crop")
    common = dict(id=field["id"], kind=field["kind"], status=field["status"])
    if field["kind"] == "jp_line":
        info = field.get("line_review", {})
        return dict(
            common,
            candidate=info.get("candidate", ""),
            primary=info.get("first_candidate", ""),
            layout=info.get("layout_candidate", info.get("candidate", "")),
        )
    reads = field["readings"]
    votes = Counter(r["text"] for r in reads)
    source = {r.get("reader", 0): r["text"] for r in reads if r["mode"] == "original"}
    if field["candidate"] and field["candidate"] not in votes:
        raise ValueError("Unobserved transcript")
    return dict(
        common,
        candidate=field["candidate"],
        primary=source.get(0, ""),
        specialist=source.get(1, ""),
        vote=max(votes, key=votes.get, default=""),
        observed=list(votes),
        attempts=len(reads),
        held_noise=withholding(field),
    )


def measure(folder, out, threads=4):
    manifest = read_json(folder / "manifest.json")
    validate(manifest)
    docs = manifest["documents"]
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    pred = out / (folder.name + ".jsonl")
    if pred.exists() or pred.with_suffix(".part").exists():
        raise FileExistsError(pred)
    before = time.perf_counter()
    has_lines = any(
        row["kind"] == "jp_line" for doc in docs for page in doc["pages"] for row in page["fields"]
    )
    engine = Regions(threads=threads, lines=has_lines, retry=True, fast=True)
    load = time.perf_counter() - before
    wall, cpu = [], []
    with pred.with_suffix(".part").open("x", encoding="utf8", newline="\n") as f:
        for i in range(0, len(docs), 8):
            group = docs[i : i + 8]
            t = time.perf_counter()
            c = time.process_time()
            records = run_documents(group, folder, None, None, None, dpi=216, batch=1, regions=engine)
            cpu.append(time.process_time() - c)
            wall.append(time.perf_counter() - t)
            for doc, r in zip(group, records, strict=True):
                if r["id"] != doc["id"] or len(r["pages"]) != 1 or r["pages"][0]["complete"]:
                    raise ValueError("Lost an expected page or certified a review-only page")
                fields = [record(o) for o in r["pages"][0]["fields"]]
                if [a["id"] for a in fields] != [a["id"] for a in doc["pages"][0]["fields"]]:
                    raise ValueError("Dropped a field")
                f.write(
                    json.dumps(
                        dict(id=doc["id"], sha256=doc["sha256"], fields=fields),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
    pred.with_suffix(".part").replace(pred)
    return dict(
        manifest=digest(folder / "manifest.json"),
        observations=digest(pred),
        threads=threads,
        pages=len(docs),
        startup=load,
        wall=sum(wall),
        cpu=sum(cpu),
        wall_batches=wall,
        cpu_batches=cpu,
    )


def metrics(field, truth):
    jp = field["kind"] == "jp_line"
    if jp:
        exact = field["layout"] == truth
        truth = "".join(truth.split())
        candidate = "".join(field["candidate"].split())
        primary = "".join(field["primary"].split())
    else:
        candidate = field["candidate"]
        primary = field["primary"]
    a = truth == candidate
    b = truth == primary
    c = Counter(
        n=1,
        chars=len(truth),
        wrong=int(not a),
        exact=int(a),
        primary=int(b),
        fix=int(a and not b),
        damage=int(b and not a),
        reviewed=1,
        blank=int(not truth),
        empty=int(not candidate),
        spurious=int(not truth and bool(candidate)),
        lost=int(bool(truth) and not candidate),
        equal_length_wrong=int(not a and len(truth) == len(candidate)),
    )
    c["edits"] = 0
    for op in Levenshtein.editops(truth, candidate):
        c[op.tag] += 1
        c["edits"] += 1
    if jp:
        c["literal_layout"] = int(exact)
    else:
        c.update(
            dict(
                specialist=int(field["specialist"] == truth),
                vote=int(field["vote"] == truth),
                attempts=field["attempts"],
                alternate=int(field["attempts"] > 2),
                withheld=int(field["held_noise"]),
                disputed=int(len(field["observed"]) > 1),
                observed_match=int(truth in field["observed"] or not (truth or field["observed"])),
            )
        )
    return c


def score(folder, out, *, clusters=None):
    hashes = {d["id"]: d["sha256"] for d in read_json(folder / "manifest.json")["documents"]}
    labels = read_json(folder / "truth.json")
    seen = set()
    groups = defaultdict(Counter)
    with (out / (folder.name + ".jsonl")).open(encoding="utf8") as f:
        for line in f:
            doc = json.loads(line)
            name = doc["id"]
            target = labels[name]
            if (
                name in seen
                or hashes[name] != doc["sha256"]
                or len(doc["fields"]) != len(target["fields"])
                or set(target["fields"]) != {s["id"] for s in doc["fields"]}
            ):
                raise ValueError("Pairing failed")
            seen.add(name)
            mode = target.get("version", target.get("mode"))
            for field in doc["fields"]:
                ref = target["fields"][field["id"]]
                jp = field["kind"] == "jp_line"
                text = ref if isinstance(ref, str) else ref["text"]
                control = ref.get("control") if isinstance(ref, dict) else None
                kind = "jp" if jp else "numeric"
                keys = [kind, kind + "/" + str(mode), kind + ("/nonempty" if text else "/blank")]
                if control:
                    keys.append("control/" + control)
                if not jp:
                    keys.append("field/" + field["kind"])
                if text and control not in ("obscured", "unknown"):
                    keys.append(kind + "/ordinary")
                    keys.append(kind + "/ordinary/" + str(mode))
                score_row = metrics(field, text)
                for group in keys:
                    groups[group].update(score_row)
                    if clusters is not None and "/" not in group:
                        source = target["pair"] if "pair" in target else target["source"]
                        clusters[group][source].update(score_row)
    if seen != set(labels) or seen != set(hashes):
        raise ValueError("Unscored page")
    return dict(groups)


def run(base, dev=False):
    from .benchmark import EVAL, DEV

    dest = base / ("crop_development" if dev else "bench/crops")
    for name in (*DEV, "forms_dev") if dev else (*EVAL, "forms_exam", "inputs"):
        folder = base / ("jp" if name.startswith("forms_") else "fit") / name
        if name == "inputs":
            folder = base / "bench" / "typeset" / name
            inputs = read_json(folder / "inputs.json")
            from .typeset import SEED

            if inputs["seed"] != SEED or any(
                digest(folder / (k + ".json")) != inputs[k] for k in ("manifest", "truth")
            ):
                raise ValueError("Expected the registered PDF study")
        receipt = dest / (name + ".json")
        if receipt.is_file():
            old = read_json(receipt)
            if (
                old["manifest"] != digest(folder / "manifest.json")
                or old["truth"] != digest(folder / "truth.json")
                or old["observations"] != digest(receipt.with_suffix(".jsonl"))
                or old["arm"] != digest_lock()
            ):
                raise ValueError("Mismatched crop receipt")
            continue
        result = measure(folder, dest)
        result.update(truth=digest(folder / "truth.json"), groups=score(folder, dest), arm=digest_lock())
        dump(receipt, result)
        print(
            "crops",
            name,
            result["pages"],
            round(result["wall"], 2),
            {k: g["exact"] for k, g in result["groups"].items() if "/" not in k},
            flush=True,
        )


def digest_lock():
    from field_audit import printed, print_only

    return [digest(printed.LOCK), digest(print_only.LOCK)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    run(args.root, dev=True)
