"""Review declared fields using synthetic-only OCR weights without opening any page model."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2

from . import line_review
from .__main__ import run_documents, validate, review_csv
from .crop_reader import Ranker, Readers, VERSION_FEATURES, compact, withholding
from .image import CHARS, MODEL
from .illumination import VERSION
from .ledger import failed_page, failure, reconcile_document, reconcile_intake, summarize
from .observe import KINDS
from .provenance import digest

HERE = Path(__file__).parent
PRIMARY = MODEL.with_name("field_distilled")
SUPPLEMENT = MODEL.with_name("field_crops")
LOCK = HERE / "crop_only.lock.json"
PARTS = ("field.onnx", "train.json")


def verify(primary=PRIMARY, extra=SUPPLEMENT, lock=LOCK):
    spec = json.loads(lock.read_bytes())
    weights = []
    for i, (k, path) in enumerate((("primary", primary), ("micro", extra))):
        desc = spec[k]
        if set(desc) != set(PARTS) or any(digest(path / name) != h for name, h in desc.items()):
            raise ValueError("Changed crop-only reader")
        train = json.loads((path / "train.json").read_bytes())
        if (
            train["sha256"] != desc["field.onnx"]
            or train["alphabet"] != CHARS
            or train["init_checkpoint_sha256"] != spec["parent"]
            or train["distillation"]["teacher_checkpoint_sha256"] != spec["parent"]
            or train["distillation"]["aligned"] <= 0
            or train["data"]["paper"] != spec["paper"]
            or train["data"]["arm"] != "paper"
            or train["data"]["risk"] != spec["originals"]
            or train["fonts_sha256"] != spec["fonts"]
            or bool(train.get("microprint")) != bool(i)
            or (i and train["microprint"]["input"] != spec["microprint"])
        ):
            raise ValueError("Unexpected print model provenance")
        weights.append(desc["field.onnx"])
    rank = extra / "rank.json"
    if digest(rank) != spec["selector"]:
        raise ValueError("Unregistered print field selector")
    cfg = json.loads(rank.read_bytes())
    meta = cfg["sources"]["risk.json"]
    if (
        len(set(weights)) != 2
        or cfg["models"] != weights
        or cfg["features"] != VERSION_FEATURES
        or cfg["preprocess"] != VERSION
        or cfg["init"] != "random"
        or cfg["arm"] != spec["arm"]
        or cfg.get("policy") != "hide_unobserved_v2"
        or cfg["sources"].get("cropvar.json") != spec.get("varied")
        or meta["manifest"] != spec["risk"]
        or meta["manifest"] == spec["originals"]["manifest.json"]
        or any(
            m["models"] != weights
            or (name != "cropvar.json" and (m["manifest"] != meta["manifest"] or m["truth"] != meta["truth"]))
            for name, m in cfg["sources"].items()
        )
    ):
        raise ValueError("Selector fitted on different readers or ledger")
    return spec, cfg


def suggestion(obs, ranker):
    if obs.get("error"):
        return failure(obs, obs["error"])
    reads = obs["readings"]
    ranked = ranker.rank(compact(obs)) if reads else []
    candidate = ranked[0]["text"] if ranked and not withholding(obs) else ""
    reasons = ["crop_review_only"]
    status = "要確認"
    if obs["image"]["blank"]:
        reasons.append("crop_blank")
    elif obs["kind"] not in KINDS and obs["kind"] != "jp_line":
        reasons.append("crop_unsupported")
    elif obs["kind"] != "jp_line" and not candidate:
        status = "未検出"
        reasons.append("crop_unread")
    if len({r["text"] for r in reads}) > 1:
        reasons.append("crop_dispute")
    if "□" in candidate:
        reasons.append("crop_unread")
        status = "部分不明"
    if obs["kind"] == "amount" and obs["image"]["binary"]:
        reasons.append("binary_amount_review")
    if obs["image"]["binary"] and obs["image"]["effective_rows"] < 8:
        reasons.append("undersampled_binary")
    return dict(
        obs,
        status=status,
        reasons=reasons,
        ranked=ranked,
        candidate=candidate,
        display=candidate,
        recognized=len(candidate.replace("□", "")),
        count_range=None,
        auto_value=None,
        coverage_verified=False,
        reread=len(reads) > 1,
    )


class Regions:
    def __init__(self, threads=4, lines=True, retry=True, fast=True):
        self.fast = fast
        self.spec, cfg = verify()
        self.ranker = Ranker(cfg)
        self.readers = Readers([PRIMARY / "field.onnx", SUPPLEMENT / "field.onnx"], threads)
        self.reviewer = line_review.create_reviewer(threads, retry, True) if lines else None

    def __call__(self, image, page):
        start = time.perf_counter()
        observations = self.readers.read(image, page, fast=self.fast)
        fields = [suggestion(o, self.ranker) for o in observations]
        if self.reviewer:
            line_review.attach(image, fields, self.reviewer)
        for field in fields:
            if field["kind"] == "jp_line" and not field.get("error") and field["status"] != "処理失敗":
                if not field["image"]["blank"] and not field.get("line_review", {}).get("candidate"):
                    field["status"] = "未検出"
                    field["reasons"].append("crop_unread")
            if (
                field["auto_value"] is not None
                or field["coverage_verified"]
                or field.get("line_review", {}).get("auto_value") is not None
            ):
                raise ValueError("A visual suggestion cannot certify a field")
        return summarize(
            page,
            fields,
            reason="crop_review_only",
            pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            times={"指定欄": round((time.perf_counter() - start) * 1000, 3)},
        )


def execute(manifest, directory, threads=4, dpi=216, retry=True):
    validate(manifest)
    cv2.setNumThreads(1)
    if not 1 <= threads <= 64 or dpi <= 0:
        raise ValueError("Invalid CPU thread count or resolution")
    t = time.perf_counter()
    jobs = manifest["documents"]
    lines = any(f.get("kind") == "jp_line" for d in jobs for p in d["pages"] for f in p["fields"])
    run = dict(profile="合成学習版", engine="指定欄", regions_only=True, dpi=dpi, threads=threads)
    try:
        regions = Regions(threads, lines, retry)
        run["models"] = regions.spec
        if regions.reviewer:
            run["line_review"] = regions.reviewer.models
            run["retry_lines"] = bool(retry)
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
        records = run_documents(jobs, directory, None, None, None, dpi=dpi, batch=1, regions=regions)
    report = reconcile_intake(manifest, records)
    run["seconds"] = round(time.perf_counter() - t, 5)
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
    inputs = {
        a.manifest.resolve(),
        *((root / d["file"]).resolve() for d in manifest["documents"] if "file" in d),
    }
    if len(set(outputs)) != len(outputs) or inputs.intersection(outputs) or any(f.exists() for f in outputs):
        p.error("Use separate, new output files")
    report = execute(manifest, root, a.threads, a.dpi, not a.single_pass_lines)
    report["run"]["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    for f in outputs:
        f.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=1)
    if a.csv:
        with a.csv.open("x", encoding="utf-8-sig", newline="") as stream:
            review_csv(report, stream)
    if a.review:
        from .review import write_review

        with a.review.open("x", encoding="utf-8") as stream:
            write_review(report, manifest, root, stream)
    print(report["expected_fields"], report["statuses"], run_time(report))
    if report["statuses"].get("処理失敗") or not report["run"].get("models"):
        return 1
    return 0


def run_time(report):
    return str(report["run"]["seconds"]) + " s"


if __name__ == "__main__":
    raise SystemExit(main())
