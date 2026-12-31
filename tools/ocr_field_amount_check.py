"""Independent check of the amount-review switch on fresh, paired image encodings.

Run from the project root with PYTHONPATH=ocr. Only --prepare needs the pinned fonts.
"""

import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from field_audit.evidence import norm
from field_audit.provenance import digest

INITIAL = 926015
FOLLOWUP = 408839
SERIES = {
    INITIAL: (32, 8, ("original", "bilevel", "jpeg"), ("model", "binary", "all")),
    FOLLOWUP: (40, 9, ("original", "direct", "bilevel", "jpeg", "resaved"), ("model", "binary", "degraded")),
}
ROOT = Path(__file__).resolve().parents[1] / "ocr"


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf8",
    )


def prepare(folder, seed):
    import cv2
    import numpy as np
    from field_audit.corpus import render
    from field_audit.synth import fonts

    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Use an empty directory")
    folder.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    faces = fonts()
    rng = random.Random(seed)
    n, rows, views, policies = SERIES[seed]
    fresh = seed == FOLLOWUP
    docs, truth = [], {}
    for index in range(n):
        height, width = (602, 1052) if fresh else (530, 997)
        source = np.full((height, width), 255, np.uint8)
        coords = [46, 383, 672, 1006] if fresh else [44, 294, 626, 953]
        pitch = 57 if fresh else 55
        fields, labels = [], {}
        if index % 2 == 0:
            for i in range(rows + 1):
                cv2.line(source, (coords[0], 45 + i * pitch), (coords[-1], 45 + i * pitch), 105, 1)
        for row in range(rows):
            y = 45 + row * pitch
            for col, (left, right) in enumerate(zip(coords, coords[1:])):
                slot = f"item{row + 1}.{col + 1}"
                kind = "id" if col == int(fresh) else "amount"
                if kind == "amount":
                    sign_index = int(col == 2) if fresh else col
                    prefix = "-" if (row + index + sign_index) % 2 else ""
                    text = prefix + f"{rng.randrange(101, 999999999):,}"
                    if rng.choice([True, False]):
                        text += f".{rng.randrange(100):02}"
                else:
                    text = ("RN-" if fresh else "TX/") + f"{rng.randrange(10**7):07}"
                tile, _ = render(
                    text,
                    rng.choice(faces),
                    rng.randint(19, 32),
                    right - left - 30,
                    pitch,
                )
                h, w = tile.shape
                x = right - w - rng.randint(10, 20) if kind == "amount" else left + 12
                top = y + (pitch - h) // 2 + rng.randint(-3, 3)
                source[top : top + h, x : x + w] = tile
                fields.append(dict(id=slot, row=row + 1, kind=kind, box=[left, y, right, y + pitch]))
                labels[slot] = text
        # Same binary pixels go into the lossless and lossy encoders.
        target = (827, rng.randint(208, 377)) if fresh else (789, rng.randint(189, 308))
        low = cv2.resize(source, target, interpolation=cv2.INTER_AREA)
        low = cv2.GaussianBlur(low, (3, 3), 0.4)
        low = np.where(low < rng.randint(148, 183), 0, 255).astype(np.uint8)
        mono = cv2.resize(low, (width, height), interpolation=cv2.INTER_NEAREST)
        quality = (45, 60, 75, 90, 96)[index % 5] if fresh else 78
        for view in views:
            doc = ("scan" if fresh else "amounts") + f"-{index:02}-{view}"
            ext = ".jpg" if view in ("jpeg", "direct") else ".png"
            opts = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
            img = source if view in ("original", "direct") else mono
            if view == "resaved":
                # No JPEG file marker remains. The doubled interpolation simulates a preview exported as PNG.
                ok, compressed = cv2.imencode(".jpg", mono, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    raise ValueError("Could not encode scan")
                decoded = cv2.imdecode(compressed, cv2.IMREAD_GRAYSCALE)
                small = cv2.resize(decoded, (929, 544), interpolation=cv2.INTER_AREA)
                img = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
            ok, buf = cv2.imencode(ext, img, opts)
            if not ok:
                raise ValueError("Encoding failed")
            p = folder / (doc + ext)
            p.write_bytes(buf.tobytes())
            page = dict(number=1, width=width, height=height, fields=fields)
            docs.append(dict(id=doc, file=p.name, sha256=digest(p), pages=[page]))
            truth[doc] = labels
    save(folder / "manifest.json", dict(documents=docs))
    save(folder / "truth.json", truth)
    lock = dict(
        seed=seed,
        originals=n,
        views=views,
        policies=policies,
        manifest=digest(folder / "manifest.json"),
        truth=digest(folder / "truth.json"),
        fonts=digest(ROOT / "models/field_clean/fonts.json"),
    )
    save(folder / "plan.json", lock)
    print(
        "Prepared",
        len(docs),
        "images",
        sum(map(len, truth.values())),
        "fields",
        digest(folder / "plan.json"),
    )


def check(folder, output):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf8"))
    n, rows, views, policies = SERIES[plan["seed"]]
    if (
        plan["manifest"] != digest(folder / "manifest.json")
        or plan["truth"] != digest(folder / "truth.json")
        or plan["fonts"] != digest(ROOT / "models/field_clean/fonts.json")
        or (plan["originals"], tuple(plan["views"]), tuple(plan["policies"])) != (n, views, policies)
    ):
        raise ValueError("Changed inputs")
    # Run the published CLI without any answer key on its command line.
    result = dict(
        plan=plan,
        script=digest(__file__),
        platform=sys.platform,
        python=sys.version.split()[0],
    )
    baseline = {}
    for policy in policies:
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "audit.json"
            args = [
                sys.executable,
                "-m",
                "field_audit",
                folder / "manifest.json",
                "--recheck",
                "--workers",
                "4",
                "--field-threads",
                "4",
                "--out",
                path,
            ]
            if policy != "model":
                args.extend(["--review-amounts", policy])
            env = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            )
            subprocess.run(args, cwd=ROOT, check=True, env=env)
            report = json.loads(path.read_text(encoding="utf8"))
        run = report["run"]
        if (
            run["manifest_sha256"] != plan["manifest"]
            or (run.get("review_amounts") or "model") != policy
            or not run["recheck"]
            or run["profile"] != "commercial_int8"
            or report["statuses"].get("処理失敗")
            or report["expected_fields"] != n * 3 * rows * len(views)
            or report["unexpected_documents"]
        ):
            raise ValueError("Incorrect deployment or failed input")
        if policy == "model":
            result["models"] = run["models"]
        if policy == "degraded":
            result["scan"] = digest(ROOT / "models/field_clean/scan.json")
            if run["models"].get("scan.json") != result["scan"]:
                raise ValueError("Wrong scan detector")
        if result["models"] != {k: v for k, v in run["models"].items() if k != "scan.json"}:
            raise ValueError("Different models")
        truth = json.loads((folder / "truth.json").read_text(encoding="utf8"))
        counts = defaultdict(Counter)
        if [d["id"] for d in report["documents"]] != list(truth):
            raise ValueError("Missing document")
        for doc in report["documents"]:
            key = doc["id"]
            group = counts[key.rsplit("-", 1)[1]]
            fields = doc["pages"][0]["fields"]
            if [f["id"] for f in fields] != list(truth[key]) or len(doc["pages"]) != 1:
                raise ValueError("Missing field")
            done, wrong = True, False
            for f in fields:
                fid = f["id"]
                accepted = f["auto_value"] is not None
                amount = f["kind"] == "amount"
                binary = f.get("image", {}).get("binary")
                proposed = f["candidate"]
                if policy == "model":
                    baseline[key, fid] = (proposed, accepted, binary, f["status"])
                old, was_accepted, was_binary, status = baseline[key, fid]
                hold = (
                    was_accepted
                    and amount
                    and (policy == "all" or (policy == "binary" and was_binary is not False))
                )
                if policy == "degraded" and was_accepted and amount:
                    scan = f["scan_check"]
                    if scan["model"] != result["scan"]:
                        raise ValueError("Incorrect scan model")
                    hold = (
                        was_binary is not False or scan["score"] is None or scan["score"] >= scan["threshold"]
                    )
                if (
                    old != proposed
                    or binary != was_binary
                    or (accepted and f["auto_value"] != proposed)
                    or accepted != (was_accepted and not hold)
                    or f["status"] != ("要確認" if hold else status)
                ):
                    raise ValueError("The veto must only suppress an otherwise accepted amount")
                done &= accepted
                target = truth[key][fid]
                error = accepted and norm(proposed) != norm(target)
                wrong |= error
                group.update(
                    fields=1,
                    accepted=int(accepted),
                    wrong=int(error),
                    amounts=int(amount),
                    binary_amounts=int(amount and binary is True),
                    accepted_amounts=int(amount and accepted),
                    amount_wrong=int(amount and error),
                    new_holds=int(hold),
                    sign_wrong=int(amount and error and target.startswith("-") != proposed.startswith("-")),
                )
            if doc["complete"] != done or (doc["match_values"] is not None) != done:
                raise ValueError("Incorrect document decision")
            group.update(documents=1, complete=int(done), complete_wrong=int(done and wrong))
        result[policy] = counts
        del report
    save(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--prepare-scan", action="store_true")
    action.add_argument("--out", type=Path)
    opts = parser.parse_args()
    if opts.prepare or opts.prepare_scan:
        prepare(opts.folder.resolve(), FOLLOWUP if opts.prepare_scan else INITIAL)
    else:
        check(opts.folder.resolve(), opts.out)
