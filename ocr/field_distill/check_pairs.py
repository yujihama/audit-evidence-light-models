"""Development diagnostics for ambiguous glyphs. Does not train on or auto-correct transcripts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

from field_audit.illumination import compensate
from field_audit.observe import rule_mask
from field_audit.pair_check import LABELS, PairCheck, groups
from field_audit.vision import prepare

from .sources import digest, dump, pixels, read_json

DEVELOPMENT = {"drill", "tune", "formatdev"}


def validate(split):
    if split not in DEVELOPMENT:
        raise ValueError("Only development pages may be used to select a rule")


def extract(data, folder, model, split):
    validate(split)
    cv2.setNumThreads(1)
    docs = {d["id"]: d for d in read_json(data / split / "manifest.json")["documents"]}
    values = {p["id"]: p["fields"] for p in read_json(folder / f"{split}.fields.json")}
    guard = PairCheck(model)
    output = []
    with (folder / f"{split}.jsonl").open(encoding="utf8") as src:
        for line in src:
            page = json.loads(line)
            key = page["id"]
            doc = docs.pop(key)
            if page["sha256"] != doc["sha256"]:
                raise ValueError("Unmatched input")
            raw = pixels(data / split, doc)
            dark = raw < 200
            jobs = []
            for obs in page["fields"]:
                if not obs["readings"] or not groups(obs["kind"], guard.alphabet):
                    continue
                box = obs["box"]
                x, y, r, b = box
                border = rule_mask(dark, box)
                crop = raw[y:b, x:r]
                meta, ink, _ = prepare(crop, obs["rotation"], border)
                if obs["image"].get("read_view"):
                    ink = compensate(crop, obs["rotation"], border, meta, ink)
                jobs.append((obs, ink))
            guard.run(jobs)
            for obs, f in zip(page["fields"], values.pop(key), strict=True):
                if obs["id"] != f["id"]:
                    raise ValueError("Wrong field")
                if groups(obs["kind"], guard.alphabet):
                    output.append(
                        [
                            key,
                            f["id"],
                            obs["kind"],
                            f["candidate"],
                            f["auto_value"] is not None,
                            obs.get("pair_check", {}).get("slots", []),
                            obs["readings"][0]["text"] if obs["readings"] else "",
                        ]
                    )
    if docs or values:
        raise ValueError("Missing development pages")
    return dict(
        guard=guard.sha256, alphabet=guard.alphabet, observed=digest(folder / f"{split}.jsonl"), rows=output
    )


def describe(data, split, result):
    validate(split)
    truth = read_json(data / split / "truth.json")
    labels = result.get("alphabet", LABELS)
    counts = {pair: Counter() for kind in ("id", "amount", "account") for pair in groups(kind, labels)}
    cuts = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98]
    for key, field, kind, candidate, auto, slots, visual in result["rows"]:
        target = truth[key]["fields"][field]["text"]
        for pair in groups(kind, labels):
            indexes = [i for i, ch in enumerate(candidate) if ch in pair]
            if not indexes:
                continue
            stats = counts[pair]
            evidence = {v["index"]: v["p"] for v in slots} if len(visual) == len(candidate) else {}
            q = min((evidence[i][labels.index(candidate[i])] if i in evidence else 0.0) for i in indexes)
            alt = list(candidate)
            for i in indexes:
                if i in evidence:
                    for other in pair:
                        if evidence[i][labels.index(other)] > 0.95:
                            alt[i] = other
                            break
            alt = "".join(alt)
            if alt != candidate:
                stats["alternative"] += 1
                stats["wrong_to_right"] += int(candidate != target and alt == target)
                stats["right_to_wrong"] += int(candidate == target)
            if auto:
                stats["accepted"] += 1
                stats["errors"] += int(candidate != target)
                for cut in cuts:
                    if q < cut:
                        stats[(cut, "held")] += 1
                        stats[(cut, "caught")] += int(candidate != target)
    for k, c in counts.items():
        print(
            split,
            k,
            c["wrong_to_right"],
            c["right_to_wrong"],
            c["accepted"],
            c["errors"],
            " ".join(f"{v}:{c[v, 'held']}/{c[v, 'caught']}" for v in cuts),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("splits", nargs="+", choices=sorted(DEVELOPMENT))
    args = p.parse_args()
    for s in args.splits:
        res = extract(args.data, args.folder, args.model, s)
        dump(args.folder / f"{s}.pairs.json", res)
        describe(args.data, s, res)
