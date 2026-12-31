"""Run a local, ledger-driven field audit. See docs/ocr_field_audit.md."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2

from .bundle import DISTILLED, load_bundle
from .engine import PythonEngine, RustEngine, source_pages
from .image import MODEL
from .ledger import failed_page, process_page, reconcile_document, reconcile_intake
from .provenance import PROFILES, check_engine, fingerprint, optional_heads


def validate(manifest):
    if not isinstance(manifest.get("documents"), list):
        raise ValueError("Expected a documents array")
    for doc in manifest["documents"]:
        if not isinstance(doc["id"], str) or not doc["id"].strip() or not isinstance(doc["pages"], list):
            raise ValueError("Document ID and page definitions are required")
        count = doc.get("page_count", len(doc["pages"]))
        if type(count) is not int or count < 0:
            raise ValueError("Invalid page count")
        for p in doc["pages"]:
            if type(p["number"]) is not int or p["number"] < 1 or not isinstance(p["fields"], list):
                raise ValueError("Expected a 1-based page and fields list")
            if "expected_rows" in p and (
                not isinstance(p["expected_rows"], list)
                or any(
                    not isinstance(row, dict)
                    or type(row.get("id")) not in (str, int)
                    or not isinstance(row.get("fields"), list)
                    or any(not isinstance(key, str) or not key.strip() for key in row["fields"])
                    for row in p["expected_rows"]
                )
            ):
                raise ValueError("Expected a row ID and field IDs for every ledger row")
            for s in p["fields"]:
                if (
                    not isinstance(s["id"], str)
                    or not s["id"].strip()
                    or type(s.get("required", True)) is not bool
                    or type(s.get("row", "")) not in (str, int)
                    or not isinstance(s.get("kind", "text"), str)
                    or ("length" in s and (type(s["length"]) is not int or s["length"] < 1))
                    or (
                        "allowed_chars" in s
                        and (not isinstance(s["allowed_chars"], str) or not s["allowed_chars"].strip())
                    )
                ):
                    raise ValueError("Invalid expected field definition")


def run_documents(
    docs,
    directory,
    engine,
    reader,
    risk,
    *,
    dpi,
    batch,
    review_amounts=None,
    line_reviewer=None,
    regions=None,
):
    """Keep image memory bounded and amortise engine startup across small documents."""
    if regions is not None and any(
        v is not None for v in (engine, reader, risk, review_amounts, line_reviewer)
    ):
        raise ValueError("Declared regions cannot be mixed with page OCR")
    pages = [[] for _ in docs]
    sources, pending = [], {}

    def flush():
        if not pending:
            return
        if regions is not None:
            for (i, j), image in pending.items():
                spec = docs[i]["pages"][j]
                try:
                    page = regions(image, spec)
                except Exception as exc:
                    page = failed_page(spec, "inference_failed", detail=str(exc))
                pages[i].append(page)
            pending.clear()
            return
        try:
            results = engine.run(pending)
            if set(results) - set(pending):
                raise ValueError("Unexpected page result")
        except Exception as exc:
            results = {key: {"error": str(exc)} for key in pending}
        for key, image in pending.items():
            i, j = key
            spec = docs[i]["pages"][j]
            try:
                result = results.get(key, {"error": "missing_page_result"})
                check_engine(result, engine.profile, True)
                page = process_page(
                    image,
                    spec,
                    result,
                    reader,
                    risk,
                    review_amounts=review_amounts,
                    line_reviewer=line_reviewer,
                )
            except Exception as exc:
                page = failed_page(spec, "inference_failed", detail=str(exc))
            pages[i].append(page)
        pending.clear()

    for i, doc in enumerate(docs):
        src = dict(actual_count=None, source_hash=None, errors=[])
        sources.append(src)
        try:
            path = (directory / doc["file"]).resolve()
            if not path.is_relative_to(directory):
                raise ValueError("Input file outside the manifest directory")
            raw = path.read_bytes()
            src["source_hash"] = hashlib.sha256(raw).hexdigest()
            if doc.get("sha256", src["source_hash"]) != src["source_hash"]:
                raise ValueError("Source hash mismatch")
            with source_pages(raw, dpi) as (count, render):
                src["actual_count"] = count
                for j, p in enumerate(doc["pages"]):
                    if p["number"] > count:
                        continue
                    try:
                        pending[i, j] = render(p["number"])
                    except Exception as exc:
                        pages[i].append(failed_page(p, "render_failed", detail=str(exc)))
                    if len(pending) >= batch or sum(im.nbytes for im in pending.values()) >= 120_000_000:
                        flush()
        except Exception as exc:
            src["errors"].append("source_unavailable")
            for k in [k for k in pending if k[0] == i]:
                pending.pop(k)
            pages[i] = [failed_page(p, "source_unavailable", detail=str(exc)) for p in doc["pages"]]
    flush()
    return [reconcile_document(doc, results, **src) for doc, results, src in zip(docs, pages, sources)]


def review_csv(report, stream):
    # Review export only. The verbatim candidates and machine values are retained in JSON.
    def cell(s):
        return "'" + s if isinstance(s, str) and s.lstrip().startswith(("=", "+", "-", "@")) else s

    out = csv.writer(stream)
    lines = bool(report.get("run", {}).get("line_review"))
    out.writerow(
        [
            "文書ID",
            "ページ",
            "行",
            "欄ID",
            "状態",
            "表示",
            "確認理由",
            "推定文字数",
            "再読",
            "文書完了",
            *(
                [
                    "和文候補（要確認）"
                    if "print_only" not in report["run"]["line_review"]
                    else "合成学習の和文候補（要確認）",
                    "和文の元モデル",
                ]
                if lines
                else []
            ),
        ]
    )
    for doc in report["documents"]:
        for p in doc["pages"]:
            for f in p["fields"]:
                interval = f["count_range"]
                out.writerow(
                    [
                        cell(doc["id"]),
                        p["number"],
                        cell(f["row"]),
                        cell(f["id"]),
                        f["status"],
                        cell(f["display"]),
                        " | ".join(f["reasons"]),
                        "–".join(map(str, interval)) if interval else "",
                        int(f["reread"]),
                        int(doc["complete"]),
                        *(
                            [cell(f.get("line_review", {}).get(k) or "") for k in ("candidate", "original")]
                            if lines
                            else []
                        ),
                    ]
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--review",
        type=Path,
        help="Optional offline HTML including original field crops",
    )
    parser.add_argument("--profile", choices=PROFILES, default="commercial_int8")
    parser.add_argument(
        "--distilled",
        action="store_true",
        help="Use the separately calibrated illumination-aware reader. Implies --recheck.",
    )
    parser.add_argument("--rust-bin", type=Path, help="Use the local Rust full build instead of Python")
    parser.add_argument(
        "--retry-lines",
        action="store_true",
        help="Retry low-confidence jp_line suggestions in --distilled mode",
    )
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    parser.add_argument(
        "--field-threads",
        type=int,
        default=1,
        choices=range(1, 5),
        help="CPU threads for the field reader after page OCR",
    )
    parser.add_argument("--dpi", type=int, default=216)
    parser.add_argument("--strict", action="store_true", help="Exit 2 if any document is on hold")
    parser.add_argument(
        "--review-amounts",
        choices=("binary", "degraded", "all"),
        help="Review binary amounts, binary plus suspected reprocessed scans, or all monetary values",
    )
    parser.add_argument(
        "--recheck",
        action="store_true",
        help="Screen unfamiliar symbols and independently verify disputed field geometry",
    )
    parser.add_argument(
        "--printed-lines",
        action="store_true",
        help="Use the synthetic-only reviewer for jp_line crops in --distilled mode. Page OCR is unchanged.",
    )
    args = parser.parse_args(argv)
    if args.printed_lines and not args.distilled:
        parser.error("--printed-lines needs --distilled")
    if args.retry_lines and not args.distilled:
        parser.error("--retry-lines needs --distilled")
    args.recheck = args.recheck or args.distilled
    import domain

    cv2.setNumThreads(1)
    path = args.manifest.resolve()
    buf = path.read_bytes()
    manifest = json.loads(buf)
    validate(manifest)
    sources = {
        path,
        *((path.parent / doc["file"]).resolve() for doc in manifest["documents"] if "file" in doc),
    }
    outputs = [f.resolve() for f in (args.out, args.csv, args.review) if f]
    if len(set(outputs)) != len(outputs) or sources.intersection(outputs):
        parser.error("Output paths must be distinct from the manifest and sources")
    if args.dpi <= 0:
        parser.error("DPI must be positive")
    t0 = time.perf_counter()
    opts = dict(profile=args.profile, table=True)
    risk_file = f"risk_{args.profile}.json"
    directory = DISTILLED if args.distilled else MODEL
    source = heads = None
    reviewer = None
    rm = {}
    try:
        rm = domain.load(args.profile)["read"]["models"]
        if args.review_amounts == "degraded":
            from .scan import load_scan

            load_scan.cache_clear()
            load_scan()
        source = fingerprint(args.profile, True)
        heads = optional_heads(args.profile)
        reader, risk, _ = load_bundle(
            args.profile, source, heads, args.field_threads, args.recheck, args.distilled
        )
        if args.distilled and any(
            f.get("kind") == "jp_line" for d in manifest["documents"] for p in d["pages"] for f in p["fields"]
        ):
            from .line_review import create_reviewer

            reviewer = create_reviewer(args.field_threads, args.retry_lines, args.printed_lines)
        if args.rust_bin:
            engine = RustEngine(args.rust_bin, workers=args.workers, **opts)
        else:
            engine = PythonEngine(threads=args.workers, **opts)
    except Exception as exc:
        records = [
            reconcile_document(
                d,
                [failed_page(p, "startup_failed", detail=str(exc)) for p in d["pages"]],
                actual_count=None,
                errors=["startup_failed"],
            )
            for d in manifest["documents"]
        ]
    else:
        records = run_documents(
            manifest["documents"],
            path.parent,
            engine,
            reader,
            risk,
            dpi=args.dpi,
            batch=max(8, args.workers * 4) if args.rust_bin else 1,
            review_amounts=args.review_amounts,
            line_reviewer=reviewer,
        )
    report = reconcile_intake(manifest, records)
    used = {
        "field.onnx": directory / "field.onnx",
        risk_file: directory / risk_file,
        **{name: MODEL / name for name in ("stroke.onnx", "phase.onnx", "grid.onnx")},
    }
    if args.distilled:
        used["train.json"] = directory / "train.json"
        used.update({f: directory / f for f in ("pairs.onnx", "pairs.json")})
    if args.review_amounts == "degraded" or args.distilled:
        used["scan.json"] = MODEL / "scan.json"
    if args.recheck:
        used.update({f: MODEL / f for f in ("verify.onnx", "verify.json")})
        used.update({f: directory / f for f in ("marks.onnx", "marks.json")})
    report["run"] = dict(
        engine="rust" if args.rust_bin else "python",
        **opts,
        seal=False,
        dpi=args.dpi,
        source=source,
        optional_heads=heads,
        manifest_sha256=hashlib.sha256(buf).hexdigest(),
        models={name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in used.items() if p.is_file()},
        field_model=directory.name,
        distilled=args.distilled,
        line_review=reviewer.models if reviewer else None,
        retry_lines=args.retry_lines,
        ctc_temp=rm.get("ctc_temp"),
        rescore_alpha=rm.get("rescore_alpha"),
        seconds=round(time.perf_counter() - t0, 4),
        workers=args.workers,
        review_amounts=args.review_amounts,
        recheck=args.recheck,
        field_threads=args.field_threads,
    )
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf-8",
    )
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as stream:
            review_csv(report, stream)
    if args.review:
        from .review import write_review

        with args.review.open("w", encoding="utf-8", newline="\n") as stream:
            write_review(report, manifest, path.parent, stream)
    print(
        json.dumps(
            dict(
                complete=report["complete"],
                fields=report["expected_fields"],
                statuses=report["statuses"],
                seconds=report["run"]["seconds"],
            ),
            ensure_ascii=False,
        )
    )
    if report["statuses"].get("処理失敗"):
        return 1
    return 2 if args.strict and not report["complete"] else 0


if __name__ == "__main__":
    sys.exit(main())
