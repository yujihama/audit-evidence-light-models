"""One fresh trial of the single candidate chosen at development time. No selection on proof results."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random

import cv2

from field_audit.__main__ import validate
from field_audit.synth import fonts
from field_distill.sources import checked, digest, dump, read_json
from field_lens import proof as layout
from field_lens.evaluate import bootstrap, gate
from field_lens.optics import disagreement
from field_rescan.proof import fonts as reserved
from .decision import allowed
from .study import frozen, predict

OFFSET = 44720
SCAN_SEED = 351727913


def reset_matched(image, spec, truth, paths, seed):
    """Render the matched pairs with whole-string kerning, preserving the original cell rules."""
    lookup = {Path(p).name: p for p in paths}
    sizes = {}
    r = random.Random(seed)
    for field in spec["fields"]:
        answer = truth["fields"][field["id"]]
        if answer["section"] != "matched":
            continue
        left, top, right, bottom = field["box"]
        if spec["rotation"] == 90:
            left, top, right, bottom = top, image.shape[0] - right, bottom, image.shape[0] - left
        if spec["rotation"] not in (0, 90):
            raise ValueError("Unexpected print rotation")
        size = sizes.setdefault(answer["group"], r.randint(19, 30))
        scan = layout.draw(answer["text"], lookup[answer["face"]], size, right - left - 26)
        h, w = scan.shape
        x = right - w - 12 if field["kind"] == "amount" else left + 12
        y = top + (bottom - top - h) // 2
        if not (left < x < x + w < right and top < y < y + h < bottom):
            raise ValueError("Reflow outside the assigned cell")
        image[top + 1 : bottom, left + 1 : right] = 255
        image[y : y + h, x : x + w] = scan
    if len(sizes) != 8:
        raise ValueError("Expected eight pairs")


def render(i, paths, held):
    if not 0 <= i < layout.COUNT:
        raise ValueError("Unregistered origin")
    # Disjoint random streams relative to field_lens. Split both the familiar and
    # held-out fonts evenly between the fixed and variable advance conditions.
    a, spec, ref = layout.document(OFFSET + i, paths, held)
    new = bool((i // 2 + i // 8) % 2)
    if new:
        reset_matched(a, spec, ref, paths, SCAN_SEED + 10000 + i)
    ref["placement"] = "native" if new else "fixed"
    return a, spec, ref


def generate(work):
    root = work / "spacing"
    choice = frozen(work)
    if choice["selected"] is None:
        raise ValueError("No development winner. Do not open a new trial")
    folder = root / "proof"
    folder.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    familiar = fonts()
    held = tuple(str(v[0]) for v in reserved(work / "separate/proof_fonts").values())
    if {Path(p).name for p in familiar} & {Path(p).name for p in held}:
        raise ValueError("Held face reused")
    rows = []
    truth = {}
    hashes = set()
    for i in range(layout.COUNT):
        is_held = bool(i % 2)
        image, spec, ref = render(i, held if is_held else familiar, is_held)
        for k, scan in layout.exposures(image, SCAN_SEED + i):
            key = ref["pair"] + "-" + k
            if spec["rotation"]:
                scan = cv2.rotate(scan, cv2.ROTATE_90_CLOCKWISE)
            path = folder / (key + ".png")
            sha = hashlib.sha256(scan.tobytes()).hexdigest()
            if sha in hashes or not cv2.imwrite(str(path), scan):
                raise ValueError("Duplicate or missing image")
            hashes.add(sha)
            rows.append(dict(id=key, file=path.name, sha256=digest(path), pages=[spec]))
            truth[key] = dict(ref, mode=k)
    manifest = dict(documents=rows)
    validate(manifest)
    dump(folder / "manifest.json", manifest)
    dump(folder / "truth.json", truth)
    pin = dict(
        choice=digest(root / "choice.json"),
        manifest=digest(folder / "manifest.json"),
        truth=digest(folder / "truth.json"),
        pages=len(rows),
        offset=OFFSET,
        scan_seed=SCAN_SEED,
    )
    dump(folder / "sealed.json", pin)
    print("Sealed", pin, flush=True)


def summarize(folder, choice, log):
    """Only apply the selected policy. A paired comparison includes the blank and outside-alphabet controls."""
    pin = read_json(folder / "sealed.json")
    manifest = read_json(checked(folder / "manifest.json", pin["manifest"]))
    answers = read_json(checked(folder / "truth.json", pin["truth"]))
    sel = choice["selected"]
    model, rule = sel.split("/")
    cuts = choice["candidates"][sel]["cutoffs"]
    seen = set()
    stats = defaultdict(Counter)
    docs = defaultdict(Counter)
    changed = []
    if (
        log["models"] != {model: choice["models"][model]}
        or log["manifest"] != pin["manifest"]
        or log["sources"] != choice["sources"]
        or digest(folder.parent / "choice.json") != pin["choice"]
        or pin["offset"] != OFFSET
        or pin["scan_seed"] != SCAN_SEED
    ):
        raise ValueError("Trial provenance changed")
    with checked(folder / "outputs.jsonl", log["predictions"]).open(encoding="utf8") as f:
        for line, row in zip(f, manifest["documents"], strict=True):
            d = json.loads(line)
            key = row["id"]
            ref = answers[key]
            if d["id"] != key or key in seen or len(d["fields"]) != 52:
                raise ValueError("Incomplete page")
            seen.add(key)
            groups = defaultdict(list)
            unit = ref["pair"]
            face = "held" if ref["held"] else "familiar"
            for b, field in zip(d["fields"], row["pages"][0]["fields"], strict=True):
                if (
                    b["id"] != field["id"]
                    or b["kind"] != field["kind"]
                    or b["status"] not in ("要確認", "部分不明", "未検出")
                ):
                    raise ValueError("Invalid ledger alignment")
                gold = ref["fields"][b["id"]]
                target = gold["text"]
                old = b["candidate"]
                slots = b["slots"][model]
                new = disagreement(old, allowed(slots, rule), cuts)
                if old != new:
                    if sum(a != c for a, c in zip(old, new, strict=True)) != 1 or b["status"] != "要確認":
                        raise ValueError("More than one change or wrong review state")
                    changed.append(
                        dict(
                            document=key,
                            field=b["id"],
                            original=old,
                            proposed=new,
                            truth=target,
                            evidence=slots,
                        )
                    )
                tally = dict(
                    n=1,
                    base=int(old == target),
                    proposed=int(new == target),
                    changed=int(old != new),
                    fixes=int(old != target and new == target),
                    harm=int(new != target and old == target),
                    changed_error=int(old != target and new != target and old != new),
                )
                for k in ("all", ref["mode"], face, b["kind"], gold["section"]):
                    stats[k].update(tally)
                docs[unit].update(tally)
                if gold["group"] is not None:
                    stats[ref["placement"]].update(tally)
                    groups[gold["group"]].append((old == target, new == target, target))
            if len(groups) != 8:
                raise ValueError("Missing sibling")
            for g in groups.values():
                if len(g) != 2 or g[0][2] == g[1][2]:
                    raise ValueError("Incomplete sibling set")
                inc = dict(
                    pairs=1, base_both=int(all(r[0] for r in g)), proposed_both=int(all(r[1] for r in g))
                )
                for name in ("all", "matched", ref["placement"], face, ref["mode"]):
                    stats[name].update(inc)
                docs[unit].update(inc)
    if (
        seen != set(answers)
        or len(seen) != layout.COUNT * len(layout.CONDITIONS)
        or log["n"] != stats["all"]["n"]
        or any(stats[k]["pairs"] != 2048 for k in ("native", "fixed", "held", "familiar"))
    ):
        raise ValueError("Unpaired controls")
    summary = dict(
        all=dict(stats.pop("all")),
        by={k: dict(v) for k, v in stats.items()},
        bootstrap=bootstrap(docs),
        changes=changed,
    )
    checks = gate(summary)
    for k in ("native", "fixed", "outside"):
        a = summary["by"][k]
        checks[k] = a["proposed"] >= a["base"] and a.get("proposed_both", 0) >= a.get("base_both", 0)
    return dict(
        selected=sel,
        checks=checks,
        passed=all(checks.values()),
        result=summary,
        sealed=digest(folder / "sealed.json"),
        outputs=digest(folder / "outputs.json"),
    )


def evaluate(work):
    root = work / "spacing"
    choice = frozen(work)
    folder = root / "proof"
    if (folder / "results.json").exists():
        raise FileExistsError("Trial closed")
    pin = read_json(folder / "sealed.json")
    for f in ("manifest", "truth"):
        checked(folder / (f + ".json"), pin[f])
    checked(root / "choice.json", pin["choice"])
    model = choice["selected"].split("/")[0]
    record = predict(folder, root, folder / "outputs.json", {model: choice["models"][model]})
    trial = summarize(folder, choice, record)
    dump(folder / "results.json", trial)
    print(trial["result"]["all"], trial["result"]["bootstrap"], flush=True)
    print(trial["selected"], trial["checks"], trial["passed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("phase", choices=("generate", "evaluate"))
    args = p.parse_args()
    (generate if args.phase == "generate" else evaluate)(args.work)
