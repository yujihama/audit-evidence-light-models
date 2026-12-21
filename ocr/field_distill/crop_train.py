"""Fit a small, independent visual selector on complete strings only. The ranking never certifies a field."""

import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np

from field_audit.crop_reader import (
    Ranker,
    VERSION_FEATURES,
    candidate_matrix,
    strip_format,
    withholding,
    decisive,
)
from field_audit.illumination import VERSION
from field_audit.bundle import LOCK
from .crop_fit import DEV, SEEDS
from .visibility import blocked
from .sources import checked, digest, dump, read_json

ARMS = (
    "base",
    "flat",
    "paper",
    "visual_base",
    "visual_flat",
    "visual_paper",
    "varied",
    "broad",
    "visual_broad",
)
TARGET_POLICY = "hide_unobserved_v2"


def inputs_for(arm):
    if arm not in ARMS:
        raise ValueError("Unknown selector")
    style = arm.removeprefix("visual_")
    result = ["risk"]
    if style in ("flat", "paper", "broad"):
        result.append("rescans")
    if style in ("varied", "broad"):
        result.append("cropvar")
    return result


EPOCHS = 14


def samples(root, split, arm=None):
    # Resolve source identity before using a single answer. The fit caller has no split argument.
    risk = read_json(LOCK)["partitions"]["risk"]
    fit = root / "fit" / split
    folder = root / "cropfit"
    file = folder / ("rescans.json" if arm else split + ".json")
    meta = read_json(file)
    if split not in ("risk", "cropvar", *DEV) or (arm and (split != "risk" or arm not in ("flat", "paper"))):
        raise ValueError("Unexpected observations")
    if split == "risk" and (
        meta["truth"] != risk["truth_sha256"] or meta["manifest"] != risk["manifest_sha256"]
    ):
        raise ValueError("A different ledger cannot supply training labels")
    if meta["features"] != VERSION_FEATURES or meta["preprocess"] != VERSION:
        raise ValueError("Mismatched feature schema")
    truth = read_json(checked(fit / "truth.json", meta["truth"]))
    wanted = read_json(checked(fit / "manifest.json", meta["manifest"]))["documents"]
    if split == "cropvar":
        from .crop_variety import check_source

        check_source(meta)
    docs = {d["id"] for d in wanted}
    if len(docs) != len(wanted) or docs != set(truth):
        raise ValueError("Unpaired selector training data")
    hidden = blocked(fit, wanted, truth) if split in ("risk", "cropvar") else set()
    seen = set()
    count = 0
    reference = read_json(folder / "risk.json")
    if meta["models"] != reference["models"]:
        raise ValueError("The two readers have changed")
    if arm:
        from .crop_press import SEED, COPIES

        ordered = [d["id"] for d in wanted if d["id"].endswith("-clean")]
        docs = set(ordered)
        if (meta["seed"], meta["copies"], meta["originals"], meta["paper"]) != (
            SEED,
            COPIES,
            len(docs),
            read_json(LOCK)["paper"],
        ):
            raise ValueError("Changed hard-example data")
    else:
        if meta["split"] != split:
            raise ValueError("Mismatched sample split")
    with checked(file.with_suffix(".jsonl"), meta["observations"]).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("arm") != arm:
                continue
            key = row["id"]
            ix = row.get("index", 0)
            ref = truth[key]["fields"]
            skip = set(row.get("skip", []))
            if (
                key not in docs
                or (
                    arm
                    and (
                        type(ix) is not int
                        or not 0 <= ix < len(docs) * COPIES
                        or key != ordered[ix % len(docs)]
                    )
                )
                or (not arm and (ix or skip))
                or (key, ix) in seen
                or not skip <= set(ref)
                or set(row["fields"]) != set(ref) - skip
            ):
                raise ValueError("Unmatched print instances")
            seen.add((key, ix))
            for field, obs in row["fields"].items():
                count += 1
                yield (key, field, ix), obs, (None if (key, field) in hidden else ref[field]["text"])
    if count != meta["fields"] or len(seen) != len(docs) * (COPIES if arm else 1):
        raise ValueError("Incomplete exposures")


def arrays(root, arm):
    if arm not in ARMS:
        raise ValueError("Unknown crop ranking arm")
    inputs, labels, pairs = [], [], []
    stats = Counter()
    style = arm.removeprefix("visual_")
    for name in inputs_for(arm):
        split = "cropvar" if name == "cropvar" else "risk"
        exposure = ("flat" if style == "flat" else "paper") if name == "rescans" else None
        for _, obs, truth in samples(root, split, exposure):
            stats["observations"] += 1
            stats["negative_only"] += truth is None
            texts, rows = candidate_matrix(obs)
            start = len(inputs)
            inputs.extend(rows)
            labels.extend(t == truth for t in texts)
            stats["candidates"] += len(texts)
            stats["matched"] += truth in texts
            stats["disputed"] += len(rows) > 1
            if len(rows) > 1 and truth in texts:
                right = texts.index(truth)
                for j, t in enumerate(texts):
                    if t != truth:
                        pairs.append((start + right, start + j))
    stats["ordered_pairs"] = len(pairs)
    if not pairs:
        raise ValueError("No candidate disagreements")
    return np.asarray(inputs, np.float32), np.asarray(labels, np.float32), np.asarray(pairs, np.int64), stats


def learn(root, arm):
    import torch
    from torch import nn
    from torch.nn import functional as F

    dest = root / "cropfit" / (arm + ".rank.json")
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    x, y, positions, stats = arrays(root, arm)
    a = torch.from_numpy(strip_format(x) if arm.startswith("visual_") else x)
    t = torch.from_numpy(y)
    pair = torch.from_numpy(positions)
    mu = a.mean(0)
    std = a.std(0).clamp_min(0.12)
    z = ((a - mu) / std).clamp(-6, 6)
    layers = []
    probe = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(z.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.015)
        for _ in range(EPOCHS):
            for j in torch.randperm(len(z)).split(512):
                p = pair[torch.randint(len(pair), (96,))]
                logits = net(z[j]).squeeze(1)
                # For genuine disagreements prefer the observed correct string.
                # If every view is wrong the binary term can penalize all of them.
                correct, rival = net(z[p]).squeeze(-1).unbind(1)
                loss = (
                    F.binary_cross_entropy_with_logits(logits, t[j])
                    + 0.35 * F.softplus(rival - correct).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        layers.append([v.detach().tolist() for v in net.parameters()])
        probe.append(net(z[:512]).detach().numpy().ravel())
    inputs = [key + ".json" for key in inputs_for(arm)]
    cfg = dict(
        features=VERSION_FEATURES,
        preprocess=VERSION,
        arm=arm,
        init="random",
        policy=TARGET_POLICY,
        seeds=list(SEEDS),
        epochs=EPOCHS,
        models=read_json(dest.parent / "risk.json")["models"],
        sources={k: read_json(dest.parent / k) for k in inputs},
        stats=stats,
        mean=mu.tolist(),
        scale=std.tolist(),
        weights=layers,
    )
    score = Ranker(cfg).score(x[:512])
    np.testing.assert_allclose(score, np.mean(probe, axis=0), atol=2e-5, rtol=1e-5)
    dump(dest, cfg)
    print("trained", arm, stats, digest(dest), flush=True)


def score_set(root, split):
    """Report primary, specialist, mode vote and ranking on exactly the same development fields."""
    cfg = {arm: read_json(root / "cropfit" / (arm + ".rank.json")) for arm in ARMS}
    models = {name: Ranker(d) for name, d in cfg.items()}
    rows = []
    entries = []
    for key, obs, truth in samples(root, split):
        texts, features = candidate_matrix(obs)
        first = {r["reader"]: r["text"] for r in obs["readings"] if r["mode"] == "original"}
        votes = Counter(r["text"] for r in obs["readings"])
        choices = dict(
            primary=first.get(0, ""), specialist=first.get(1, ""), vote=max(votes, key=votes.get, default="")
        )
        sources = [r for r in obs["readings"] if r["mode"] == "original"]
        fixed = bool(sources) and decisive(*sources)
        start = len(rows)
        rows.extend(features)
        entries.append(
            (
                key,
                truth,
                choices,
                texts,
                start,
                len(rows),
                withholding(obs),
                fixed,
                truth in votes or not (truth or votes),
            )
        )
    columns = {arm: model.score(rows) for arm, model in models.items()}
    counts = Counter()
    for key, t, z, texts, a, b, hold, fixed, recoverable in entries:
        counts["n"] += 1
        counts["disputed"] += len(texts) > 1
        counts["oracle"] += int(recoverable)
        counts["skip_extra_views"] += int(fixed)
        counts["withheld_noise"] += int(hold and not t and bool(texts))
        counts["withheld_visible"] += int(hold and bool(t))
        counts["blank"] += not bool(t)
        for k, v in columns.items():
            pick = texts[int(np.argmax(v[a:b]))] if b > a and not hold else ""
            z[k] = pick
            z[k + "_fast"] = z["primary"] if fixed else pick
        for k, v in z.items():
            counts[k] += int(v == t)
            counts[k + "_regressed"] += int(v != t and z["primary"] == t)
            counts[k + "_blank_noise"] += int(not t and bool(v))
    print(
        split,
        counts["n"],
        " ".join(k + "=" + str(counts[k]) for k in ("primary", "specialist", "vote", *ARMS, "oracle")),
        flush=True,
    )
    return dict(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("jobs", nargs="+", choices=(*ARMS, "dev"))
    a = p.parse_args()
    for job in a.jobs:
        if job == "dev":
            dump(a.root / "cropfit" / "dev.json", {split: score_set(a.root, split) for split in DEV})
        else:
            learn(a.root, job)
