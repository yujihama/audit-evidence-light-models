"""Optional review-only patch suggestions. Requires a separately verified release of the checker."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2

from field_audit import printed, review
from field_audit.__main__ import run_documents, validate, review_csv
from field_audit.ledger import failed_page, reconcile_document, reconcile_intake
from field_audit.provenance import digest
from .reader import Reader
from .optics import LABELS, PAIRS


class Regions(printed.Regions):
    def __init__(self, threads=4, lines=True, retry=True):
        super().__init__(threads, lines, retry)
        here = Path(__file__).resolve().parent
        ref = json.loads((here / "approved.json").read_bytes())
        folder = here.parent / "models/field_lens"
        meta = folder / "training.json"
        if (
            ref.get("passed") is not True
            or ref.get("parent") != digest(printed.LOCK)
            or ref["training"] != digest(meta)
            or set(ref["cutoffs"]) != set(PAIRS)
            or any(v not in (0.75, 0.90, 0.97, 0.99, 0.995, 0.999, 1.0) for v in ref["cutoffs"].values())
        ):
            raise ValueError("Unapproved patch policy")
        record = json.loads(meta.read_bytes())
        if (
            record["labels"] != LABELS
            or record["model"] != ref["model"]
            or record["init"] != "random"
            or record["smoke"]
            or record["arm"] != ref["selected"]
        ):
            raise ValueError("Unexpected patch model")
        self.lens = Reader(folder / "lens.onnx", ref["model"], threads)
        self.policy = ref

    def __call__(self, image, page):
        record = super().__call__(image, page)
        t = time.perf_counter()
        self.lens.review(image, record["fields"], self.policy["cutoffs"])
        if any(f.get("auto_value") is not None or f.get("coverage_verified") for f in record["fields"]):
            raise ValueError("A patch check cannot certify an amount")
        record["times"]["字形再読"] = round((time.perf_counter() - t) * 1000, 3)
        return record


def execute(manifest, root, threads, dpi, retry=True):
    validate(manifest)
    if not 1 <= threads <= 64 or dpi <= 0:
        raise ValueError("Expected valid CPU and PDF settings")
    cv2.setNumThreads(1)
    jobs = manifest["documents"]
    run = dict(profile="合成学習版", engine="指定欄と字形再読", regions_only=True, dpi=dpi, threads=threads)
    lines = any(f.get("kind") == "jp_line" for d in jobs for p in d["pages"] for f in p["fields"])
    start = time.perf_counter()
    try:
        regions = Regions(threads, lines, retry)
        run.update(models=regions.spec, lens=regions.policy)
        if regions.reviewer:
            run.update(line_review=regions.reviewer.models, retry_lines=bool(retry))
    except Exception as exc:
        records = [
            reconcile_document(
                d,
                [failed_page(p, "startup_failed", detail=str(exc)) for p in d["pages"]],
                actual_count=None,
                errors=["startup_failed"],
            )
            for d in jobs
        ]
    else:
        records = run_documents(jobs, root, None, None, None, dpi=dpi, batch=1, regions=regions)
    report = reconcile_intake(manifest, records)
    run["seconds"] = round(time.perf_counter() - start, 5)
    report["run"] = run
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dpi", type=int, default=216)
    p.add_argument("--single-pass-lines", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--csv", type=Path)
    p.add_argument("--review", type=Path)
    a = p.parse_args(argv)
    root = a.manifest.resolve().parent
    raw = a.manifest.read_bytes()
    manifest = json.loads(raw)
    validate(manifest)
    outputs = [f.resolve() for f in (a.out, a.csv, a.review) if f]
    sources = {
        a.manifest.resolve(),
        *((root / d["file"]).resolve() for d in manifest["documents"] if "file" in d),
    }
    if len(outputs) != len(set(outputs)) or sources.intersection(outputs) or any(f.exists() for f in outputs):
        p.error("Use separate new output files")
    report = execute(manifest, root, a.threads, a.dpi, not a.single_pass_lines)
    report["run"]["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    for f in outputs:
        f.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=1)
    if a.csv:
        with a.csv.open("x", encoding="utf-8-sig", newline="") as s:
            review_csv(report, s)
    if a.review:
        review.LABEL["lens_dispute"] = "字形の再読が初回と異なる。原本で照合"
        with a.review.open("x", encoding="utf8") as s:
            review.write_review(report, manifest, root, s)
    print(report["expected_fields"], report["statuses"], report["run"]["seconds"])
    return int(bool(report["statuses"].get("処理失敗") or not report["run"].get("lens")))


if __name__ == "__main__":
    raise SystemExit(main())
