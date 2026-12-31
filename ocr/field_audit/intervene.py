"""Drop real OCR results on purpose; exercise propagation separately from image damage.

Only fixture manifests are read. Ground truth is unnecessary for this mechanism test.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .__main__ import validate
from .engine import PythonEngine, RustEngine
from .image import MODEL
from .ledger import process_page, reconcile_document, reconcile_intake
from .observe import slots
from .provenance import PROFILES, check_engine, digest, fingerprint, optional_heads
from .risk import Risk
from .vision import FieldReader


def without(result, spec, targets):
    """Withhold whole lines, including their archived alternatives. Leave table objects intact."""
    keep = []
    removed_alt = 0
    for line in result["lines"]:
        inside, _ = slots(line, spec["fields"])
        if not targets.intersection(inside):
            if line.get("alternatives"):
                kept_alt = [
                    o for o in line["alternatives"] if not targets.intersection(slots(o, spec["fields"])[0])
                ]
                removed_alt += len(line["alternatives"]) - len(kept_alt)
                line = dict(line, alternatives=kept_alt)
            keep.append(line)
    if len(keep) == len(result["lines"]) and not removed_alt:
        raise ValueError("The intervention removed nothing")
    return dict(result, lines=keep)


def assert_held(record):
    if record["complete"] or record["match_values"] is not None:
        raise AssertionError(f"A damaged document escaped: {record['id']}")


def inspect(doc, image, raw, reader, risk):
    spec = doc["pages"][0]
    original = process_page(image, spec, raw, reader, risk)
    field_ids = [s["id"] for s in spec["fields"]]
    fields = {f["id"]: f for f in original["fields"]}
    if list(fields) != field_ids:
        raise ValueError("Unmatched expected population")
    rows = defaultdict(list)
    for s in spec["fields"]:
        rows[s["row"]].append(s["id"])
    # Pick a populated row from the inventory; never count an existing miss as injected.
    targets = next(
        group
        for group in rows.values()
        if all(
            fields[key]["required"] and fields[key]["source_text"] and fields[key]["image"]["ink_pixels"]
            for key in group
        )
    )
    amount = next(key for key in targets if fields[key]["kind"] == "amount")
    kwargs = dict(actual_count=1, source_hash=doc["sha256"])
    counts = Counter(documents=1, initially_complete=int(original["complete"]))
    for name, keys in (("field", [amount]), ("row", targets), ("all_lines", field_ids)):
        changed = without(raw, spec, set(keys)) if name != "all_lines" else dict(raw, lines=[])
        page = process_page(image, spec, changed, reader, risk)
        assert_held(reconcile_document(doc, [page], **kwargs))
        if [f["id"] for f in page["fields"]] != field_ids:
            raise AssertionError("Lost slots")
        removed = [
            f
            for f in page["fields"]
            if f["id"] in keys
            and f["required"]
            and fields[f["id"]]["source_text"]
            and fields[f["id"]]["image"]["ink_pixels"]
        ]
        if not removed or any(f["status"] != "未検出" or f["auto_value"] is not None for f in removed):
            raise AssertionError("Missing OCR escaped or was filled from another source")
        if name == "row" and not any(row["missing"] and row["fields"] == keys for row in page["rows"]):
            raise AssertionError("The missing row was lost")
        counts.update(
            {
                name + "_held": 1,
                name + "_missing_fields": len(removed),
                name + "_with_recovery_hint": sum(bool(f["candidate"]) for f in removed),
            }
        )
    for name, records in (("missing_page", []), ("duplicate_page", [original, original])):
        held = reconcile_document(doc, records, **kwargs)
        assert_held(held)
        if len(held["pages"][0]["fields"]) != len(field_ids):
            raise AssertionError("Lost expected page fields")
        counts[name + "_held"] += 1
    base = reconcile_document(doc, [original], **kwargs)
    for name, records in (("missing_document", []), ("duplicate_document", [base, base])):
        report = reconcile_intake(dict(documents=[doc]), records)
        assert_held(report["documents"][0])
        if report["statuses"] != {"処理失敗": len(field_ids)}:
            raise AssertionError("Unaccounted document")
        counts[name + "_held"] += 1
    return counts


def run(folder, engine, count, recheck=False):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    validate(manifest)
    docs = manifest["documents"][:count]
    if len(docs) != count or count < 1:
        raise ValueError("Expected a non-empty complete fixture slice")
    profile = engine.profile
    reader, risk = FieldReader(recheck=recheck), Risk.load(MODEL / f"risk_{profile}.json")
    if (
        fingerprint(profile, True) != risk.config["source"]
        or optional_heads(profile) != risk.config["optional_heads"]
    ):
        raise ValueError("Model drift")
    totals, by_doc = Counter(), {}
    for i in range(0, count, 8):
        images = {}
        for d in docs[i : i + 8]:
            name = d["file"]
            if (
                Path(name).name != name
                or len(d["pages"]) != 1
                or d["id"] in images
                or d["id"] in by_doc
                or name != d["id"] + ".png"
                or digest(folder / name) != d["sha256"]
            ):
                raise ValueError("Expected original synthetic fixtures")
            raw = (folder / name).read_bytes()
            images[d["id"]] = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        rows = engine.run(images)
        if set(rows) != set(images):
            raise ValueError("Incomplete source run")
        for d in docs[i : i + 8]:
            key = d["id"]
            check_engine(rows[key], profile, True)
            counts = inspect(d, images[key], rows[key], reader, risk)
            by_doc[key] = dict(counts)
            totals.update(counts)
    return dict(
        profile=profile,
        engine=type(engine).__name__,
        totals=totals,
        details=by_doc,
        recheck=reader.verifier.sha256 if reader.verifier else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--rust-bin", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="commercial_int8")
    parser.add_argument("--recheck", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    ocr = RustEngine(args.rust_bin, args.profile) if args.rust_bin else PythonEngine(args.profile)
    results = run(args.folder, ocr, args.count, args.recheck)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(results["totals"])
