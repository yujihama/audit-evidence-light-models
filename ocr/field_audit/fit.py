"""Fit on risk pages, calibrate on separate templates, choose policy on tune only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from torch import nn

from .corpus import DEFAULT_DOCS, template
from .decision import decide
from .evidence import norm
from .illumination import VERSION
from .image import MODEL
from .provenance import PROFILES, digest, fingerprint, optional_heads
from .risk import Risk, distinct, features, image_count

FIT_SPLITS = ("risk", "calibrate", "tune")


def dataset(
    root, split, tag, visual_hash, stroke_hash, phase_hash, source, preprocessing=None, visibility=None
):
    if split not in FIT_SPLITS:
        raise ValueError("Not a fitting partition")
    data = root / split
    gt = json.loads((data / "truth.json").read_text(encoding="utf-8"))
    docs = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["documents"]
    examples = []
    hidden = None
    if visibility and split == "risk":
        if not preprocessing or visibility not in ("control", "ink"):
            raise ValueError("Visibility training is reserved for paired lighting data")
        from field_distill.visibility import blocked

        hidden = blocked(data, docs, gt, check_fax=visibility == "ink")
    heads = optional_heads(source["profile"])
    ids = set()
    with (root / f"{split}.{tag}.jsonl").open(encoding="utf-8") as observations:
        for k, line in enumerate(observations):
            page = json.loads(line)
            doc = docs[k]
            key = page["id"]
            if (
                page.get("recheck") is not None
                or page.get("shape") is not None
                or page["model"] != visual_hash
                or page.get("preprocessing") != preprocessing
                or split != page["split"]
                or page["sha256"] != doc["sha256"]
                or page["source"] != source
                or page["stroke"] != stroke_hash
                or page["optional_heads"] != heads
                or page["phase"] != phase_hash
                or not key.startswith(split + "-")
                or key in ids
                or key != doc["id"]
                or gt[key]["template"] != template(split, k // 2)["name"]
                or [s["id"] for s in doc["pages"][0]["fields"]] != [r["id"] for r in page["fields"]]
            ):
                raise ValueError(f"Contaminated or misaligned sample: {key}")
            ids.add(key)
            for row in page["fields"]:
                truth = gt[key]["fields"][row["id"]]["text"]
                item = (row, norm(truth))
                if hidden is not None:
                    # Keep this target separate from the feature dictionary.
                    item += ((key, row["id"]) in hidden,)
                examples.append(item)
    if ids != set(gt) or len(ids) != len(docs) or len(ids) != DEFAULT_DOCS[split] * 2:
        raise ValueError("Incomplete fitting data")
    return examples


def target(truth, value, unobservable=False):
    pred = norm(value)
    return [
        int(unobservable or truth != pred),
        int(any(op.tag == "delete" for op in Levenshtein.editops(truth, pred))),
    ]


def tensors(examples):
    rows, labels = [], []
    for obs, truth, *unsafe in examples:
        if not obs["readings"]:
            continue
        for value in distinct(obs):
            row = features(obs, value)
            rows.append(list(row.values()))
            labels.append(target(truth, value, *unsafe))
    return torch.tensor(rows, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32), list(row)


def train_replica(z, y, seed, n_epochs):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(z.shape[1], 24), nn.Tanh(), nn.Linear(24, 12), nn.Tanh(), nn.Linear(12, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.003)
    for epoch in range(n_epochs):
        for idx in torch.randperm(len(z)).split(256):
            opt.zero_grad(set_to_none=True)
            pred = net(z[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(pred, y[idx])
            loss.backward()
            opt.step()
        if epoch in (27, 42):
            opt.param_groups[0]["lr"] *= 0.4
    return net


def fit(examples):
    torch.set_num_threads(1)
    x, y, names = tensors(examples)
    shift, scale = x.mean(0), x.std(0).clamp_min(0.12)
    z = (x - shift) / scale
    n_epochs, seeds = 54, [301958, 395731, 911483, 574129, 843371]
    nets = [train_replica(z, y, seed, n_epochs) for seed in seeds]
    layers = [
        [[layer.weight.tolist(), layer.bias.tolist()] for layer in net if isinstance(layer, nn.Linear)]
        for net in nets
    ]
    cfg = dict(
        features=names,
        shift=shift.tolist(),
        scale=scale.tolist(),
        layers=layers[0],
        replicas=layers[1:],
        kinds=["amount", "date", "id", "account"],
        stroke_limit=0.05,
        phase_limit=0.02,
        mark_confidence=0.90,
        fax_mark_confidence=0.99,
        fax_mark_risk=0.03,
        fitting=dict(
            n=len(y), errors=int(y[:, 0].sum()), deletions=int(y[:, 1].sum()), epochs=n_epochs, seeds=seeds
        ),
    )
    ref = torch.stack([net(z[:64]) for net in nets]).mean(0).detach().numpy()
    np.testing.assert_allclose(Risk(cfg).logits(x[:64].numpy()), ref, atol=0.00002)
    return cfg


def calibrate(cfg, examples):
    x, y, names = tensors(examples)
    if names != cfg["features"]:
        raise ValueError("Calibration feature mismatch")
    logits = torch.from_numpy(Risk(cfg).logits(x.numpy()))
    slope = torch.ones(2, dtype=torch.double, requires_grad=True)
    bias = torch.zeros(2, dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([slope, bias], lr=0.5, line_search_fn="strong_wolfe", max_iter=60)

    def closure():
        opt.zero_grad()
        y_hat = logits * slope + bias
        loss = nn.functional.binary_cross_entropy_with_logits(y_hat, y.double())
        loss.backward()
        return loss

    opt.step(closure)
    if not (slope > 0).all():
        raise RuntimeError("No usable risk signal")
    cfg["slope"], cfg["bias"] = slope.tolist(), bias.tolist()
    with torch.no_grad():
        cfg["calibration"] = dict(
            n=len(y),
            brier_before=((logits.sigmoid() - y) ** 2).mean(0).tolist(),
            brier_after=(((logits * slope + bias).sigmoid() - y) ** 2).mean(0).tolist(),
        )
    radii = {}
    for edge, category in [(False, "normal"), (True, "boundary")]:
        errors = [
            abs(image_count(o) - len(g))
            for o, g in examples
            if g and o["readings"] and o["image"]["edge"] == edge
        ]
        radii[category] = max(0.5, float(np.quantile(errors, 0.95, method="higher"))) if errors else 20.0
    cfg["count_radii"] = radii


def choose_threshold(cfg, examples):
    model = Risk(cfg)
    rows, total = [], len(examples)
    for obs, g in examples:
        d = decide(obs, model, threshold=2.0)
        if d["auto_value"] is not None:
            err, delete = target(g, d["auto_value"])
            severe = bool(delete or (obs["kind"] == "amount" and err))
            rows.append((d["acceptance_score"], err, severe))
    rows.sort()
    errors = severe = 0
    best = (-1.0, 0, 0)
    for i, (s, e, dangerous) in enumerate(rows):
        errors += e
        severe += dangerous
        if i + 1 < len(rows) and s == rows[i + 1][0]:
            continue
        # Allow an empirical safety margin on the selection partition.
        if not severe and errors / (i + 1) <= 0.003 and s <= 0.10:
            best = (s, i + 1, errors)
    if best[1] == 0:
        raise ValueError("No acceptable operating point")
    cfg["threshold"] = best[0]
    cfg["selection"] = dict(
        total=total,
        eligible=len(rows),
        accepted=best[1],
        errors=best[2],
        criterion="max coverage at <=0.003 errors, no observed deletion or amount errors, score <=0.10",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--tag", default="obs")
    p.add_argument("--profile", choices=PROFILES, default="commercial_int8")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument(
        "--lighting", action="store_true", help="Use the illumination-corrected training observations"
    )
    p.add_argument(
        "--visibility", choices=("control", "ink"), help="Treat unreadable controls as unsafe during fitting"
    )
    args = p.parse_args()
    source = fingerprint(args.profile, True)
    visual = digest(args.model_dir / "field.onnx")
    probes = MODEL if args.lighting else args.model_dir
    preprocessing = VERSION if args.lighting else None
    stroke = digest(probes / "stroke.onnx")
    phase = digest(probes / "phase.onnx")
    sets = {
        s: dataset(args.root, s, args.tag, visual, stroke, phase, source, preprocessing, args.visibility)
        for s in FIT_SPLITS
    }
    cfg = fit(sets["risk"])
    if args.visibility:
        cfg["fitting"]["unsafe_policy"] = args.visibility
        cfg["fitting"]["unsafe_fields"] = sum(int(unsafe) for _, _, unsafe in sets["risk"])
    calibrate(cfg, sets["calibrate"])
    choose_threshold(cfg, sets["tune"])
    if preprocessing:
        from .scan import load_scan

        cfg["preprocessing"] = preprocessing
        meta, sha = load_scan()
        cfg["rescan"] = dict(model=sha, threshold=meta["threshold"])
    cfg.update(
        visual_sha256=visual,
        stroke_sha256=stroke,
        phase_sha256=phase,
        source=source,
        optional_heads=optional_heads(args.profile),
        partitions={
            s: dict(
                fields=len(rows),
                manifest_sha256=hashlib.sha256((args.root / s / "manifest.json").read_bytes()).hexdigest(),
                truth_sha256=hashlib.sha256((args.root / s / "truth.json").read_bytes()).hexdigest(),
            )
            for s, rows in sets.items()
        },
    )
    print(
        {
            k: v
            for k, v in cfg.items()
            if k not in ("layers", "replicas", "source", "features", "scale", "shift", "partitions")
        }
    )
    out = args.model_dir / f"risk_{args.profile}.json"
    out.write_text(
        json.dumps(cfg, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
