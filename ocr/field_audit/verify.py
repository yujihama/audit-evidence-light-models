"""Verify the deployment bundle and optionally the reproducibility inputs without looking at labels."""

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

from .image import CHARS, MODEL
from .provenance import PROFILES, digest, fingerprint, optional_heads
from .risk import Risk


def check_bundle():
    files = {p.name: digest(p) for p in sorted(MODEL.iterdir()) if p.suffix in (".json", ".onnx")}
    font_meta = json.loads((MODEL / "fonts.json").read_text(encoding="utf-8"))
    if not font_meta or any(f["license"] != "OFL-1.1" for f in font_meta.values()):
        raise ValueError("Unknown font source")
    for name, filename in (("train", "field"), ("stroke", "stroke"), ("phase", "phase"), ("grid", "grid")):
        meta = json.loads((MODEL / f"{name}.json").read_text(encoding="utf-8"))
        if meta["sha256"] != files[filename + ".onnx"] or meta["fonts_sha256"] != files["fonts.json"]:
            raise ValueError(f"Unmatched provenance for {name}")
        if name == "train":
            while meta:
                if meta["fonts_sha256"] != files["fonts.json"] or meta["alphabet"] != CHARS:
                    raise ValueError("Parent reader mismatch")
                meta = meta.get("parent")
    from .recheck import load_recheck

    if load_recheck().sha256 == files["field.onnx"]:
        raise ValueError("The secondary reader must have independent weights")
    from .shape_guard import ShapeGuard

    ShapeGuard()
    from .scan import load_scan

    if load_scan()[1] != files["scan.json"]:
        raise ValueError("Scan classifier changed")
    fitted = {}
    for profile in PROFILES:
        config = Risk.load(MODEL / f"risk_{profile}.json").config
        if (
            config["source"] != fingerprint(profile, True)
            or optional_heads(profile) != config["optional_heads"]
            or config["phase_sha256"] != files["phase.onnx"]
            or config["visual_sha256"] != files["field.onnx"]
            or config["stroke_sha256"] != files["stroke.onnx"]
        ):
            raise ValueError(f"Inconsistent profile {profile}")
        if set(config["partitions"]) != {"risk", "calibrate", "tune"}:
            raise ValueError("Invalid fitting partition")
        if fitted and fitted != config["partitions"]:
            raise ValueError("Different fitting sets across profiles")
        fitted = config["partitions"]
    rule = json.loads((MODEL / "marks.json").read_text(encoding="utf8"))["calibration"]
    if any(rule[k] != fitted["calibrate"][k] for k in ("manifest_sha256", "truth_sha256")):
        raise ValueError("Unregistered calibration input")
    return dict(files=files, fonts=len(font_meta), fitted=fitted)


def verify_corpus(root, fitted):
    from .corpus import DEFAULT_DOCS, LAYOUTS, template
    from .synth import SEEDS

    info, all_images, layouts = {}, set(), set()
    if len(set(SEEDS.values())) != len(SEEDS):
        raise ValueError("Reused dataset seed")
    for split in LAYOUTS:
        path = root / split
        docs = json.loads((path / "manifest.json").read_text(encoding="utf-8"))["documents"]
        if len(docs) != 2 * DEFAULT_DOCS[split]:
            raise ValueError(f"Incomplete split: {split}")
        templates = {template(split, i)["name"] for i in range(len(LAYOUTS[split]))}
        if templates & layouts:
            raise ValueError("Repeated template family")
        layouts.update(templates)
        count = 0
        for i, d in enumerate(docs):
            name = f"{split}-{i // 2:04}-" + ("clean" if i % 2 == 0 else "fax")
            if (
                name != d["id"]
                or d["file"] != name + ".png"
                or len(d["pages"]) != 1
                or digest(path / d["file"]) != d["sha256"]
                or d["sha256"] in all_images
            ):
                raise ValueError(f"Duplicate, missing or altered synthetic input: {name}")
            if i % 2 and d["pages"] != docs[i - 1]["pages"]:
                raise ValueError(f"Broken scan pair: {name}")
            count += len(d["pages"][0]["fields"])
            all_images.add(d["sha256"])
        hashes = dict(
            fields=count,
            manifest_sha256=digest(path / "manifest.json"),
            truth_sha256=digest(path / "truth.json"),
        )
        if split in fitted and hashes != fitted[split]:
            raise ValueError(f"Fitting data drift: {split}")
        info[split] = dict(**hashes, templates=sorted(templates), seed=SEEDS[split], pages=len(docs))
    return info


def inventory(root=None, binary=None, check_fonts=False, distilled=False):
    result = check_bundle()
    if distilled:
        from .bundle import check_student

        result["distilled"] = check_student()
    if root:
        result["corpus"] = verify_corpus(root, result["fitted"])
    if binary:
        result["rust_binary"] = digest(binary)
    if check_fonts:
        from .marks import extra_pool, verify_sets
        from .synth import fonts

        paths = fonts()
        verify_sets(paths)
        extra = json.loads((MODEL / "marks.json").read_text(encoding="utf8")).get("additional", "")
        if extra and "".join(extra_pool(paths)) != extra:
            raise ValueError("Different extra symbol coverage")
        result["additional_training_symbols"] = len(extra)
        result["verified_font_files"] = len(paths)
    versions = dict(python=platform.python_version())
    for pkg in (
        "numpy",
        "onnxruntime",
        "opencv-python-headless",
        "pillow",
        "torch",
        "onnx",
        "fonttools",
        "rapidfuzz",
        "regex",
        "pypdfium2",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    result["versions"] = versions
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--rust-bin", type=Path)
    ap.add_argument("--fonts", action="store_true")
    ap.add_argument("--distilled", action="store_true", help="Also check the separate student bundle")
    ap.add_argument("--lines", action="store_true", help="Also check the Japanese line reader")
    ap.add_argument(
        "--printed-lines", action="store_true", help="Verify the synthetic-only Japanese line reader"
    )
    ap.add_argument(
        "--crop-only", action="store_true", help="Verify the two synthetic field readers and selector"
    )
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = inventory(args.corpus, args.rust_bin, args.fonts, args.distilled)
    if args.lines:
        from .line_review import verify

        result["line_review"] = verify()
    if args.printed_lines:
        from .print_only import verify as verify_print

        result["print_only"] = verify_print()
    if args.crop_only:
        from .printed import verify as verify_crops

        result["crop_only"] = verify_crops()[0]
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"OK. {len(result['files'])} bundle files, {len(PROFILES)} profiles, "
        f"{len(result.get('distilled', {}).get('student', {}))} student files, "
        f"{len(result.get('line_review', {}).get('student', {}))} Japanese line files, "
        f"{len(result.get('print_only', {}).get('files', {}))} print-only files, "
        f"{int('crop_only' in result)} crop bundle, "
        f"{len(result.get('corpus', {}))} verified splits, "
        f"{result.get('verified_font_files', 0)} locally checked fonts."
    )
