"""Paired evaluation of the frozen policies. No threshold or selection is fitted on these pages."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from field_distill.sources import checked, digest, read_json, dump
from .optics import PAIRS, disagreement
from .proof import COUNT, CONDITIONS
from .study import ARMS, frozen, predict

REFERENCE_FLOOR = {g: 0.97 for g in PAIRS}
CONTROLS = {
    "clear": (),
    "flat": ("clear",),
    "paper": ("clear", "flat"),
    "flat_kd": ("flat",),
    "paper_kd": ("flat_kd", "paper"),
}
SAMPLES = 5000
SEED = 13329373


def bootstrap(stats):
    """Resample the entire original print, including its four scans and related one-slot pairs."""
    if len(stats) != COUNT or any(x["n"] != 52 * len(CONDITIONS) for x in stats.values()):
        raise ValueError("Incomplete original print")
    order = sorted(stats)
    labels = ("n", "base", "proposed", "pairs", "base_both", "proposed_both")
    values = np.asarray([[stats[k][u] for u in labels] for k in order], dtype=np.int64)
    random = np.random.default_rng(SEED)
    samples = random.integers(len(values), size=(SAMPLES, len(values)))
    counts = values[samples].sum(axis=1)

    def calc(nums, ix):
        n, a, b = nums.T
        return dict(
            delta=int((values[:, ix + 2] - values[:, ix + 1]).sum()),
            ci95=np.round(np.quantile((b - a) / n, [0.025, 0.975]), 7).tolist(),
        )

    return dict(
        originals=len(order),
        samples=SAMPLES,
        seed=SEED,
        fields=calc(counts[:, :3], 0),
        pairs=calc(counts[:, 3:], 3),
    )


def common_comparison(docs, arm):
    """The same acceptance score for all visual proposals. Only development can choose a release."""
    v = docs[arm]
    order = sorted(v)
    g = np.random.default_rng(SEED)
    idx = g.integers(len(order), size=(SAMPLES, len(order)))
    totals = np.array([v[k]["n"] for k in order])
    hits = np.array([v[k]["shared_exact"] for k in order])
    contrasts = {}
    for name in CONTROLS[arm]:
        delta = hits - np.array([docs[name][k]["shared_exact"] for k in order])
        contrasts[name] = dict(
            total=int(delta.sum()),
            rate=round(float(delta.sum() / totals.sum()), 7),
            ci95=np.round(
                np.quantile(delta[idx].sum(axis=1) / totals[idx].sum(axis=1), [0.025, 0.975]), 7
            ).tolist(),
        )
    return dict(threshold=REFERENCE_FLOOR, exact=int(hits.sum()), n=int(totals.sum()), versus=contrasts)


def summarize(folder, record, policies):
    spec = read_json(checked(folder / "manifest.json", record["manifest"]))
    truth = read_json(folder / "truth.json")
    byarm = {key: defaultdict(Counter) for key in policies}
    bydoc = {key: defaultdict(Counter) for key in policies}
    compared = defaultdict(list)
    seen = set()
    with checked(folder / "outputs.jsonl", record["predictions"]).open(encoding="utf8") as stream:
        for spec_doc, line in zip(spec["documents"], stream, strict=True):
            d = json.loads(line)
            key = d["id"]
            if spec_doc["id"] != key or key in seen:
                raise ValueError("Duplicated or unpaired print")
            seen.add(key)
            ref = truth[key]
            page = spec_doc["pages"][0]
            if len(page["fields"]) != 52:
                raise ValueError("Missing expected slots")
            source = ref["pair"]
            checks = {a: defaultdict(list) for a in policies}
            for spec_field, b in zip(page["fields"], d["fields"], strict=True):
                if (
                    b["id"] != spec_field["id"]
                    or b["kind"] != spec_field["kind"]
                    or b["status"] not in ("要確認", "部分不明", "未検出")
                ):
                    raise ValueError("Missing independent field")
                item = ref["fields"][b["id"]]
                g = item["text"]
                base = b["candidate"]
                categories = (
                    "all",
                    ref["mode"],
                    "held" if ref["held"] else "familiar",
                    b["kind"],
                    item["section"],
                )
                for arm, policy in policies.items():
                    guess = disagreement(base, b["slots"][arm], policy)
                    if len(guess) != len(base) or sum(x != y for x, y in zip(guess, base)) > 1:
                        raise ValueError("Only one glyph can be challenged")
                    delta = dict(
                        n=1,
                        base=int(g == base),
                        proposed=int(g == guess),
                        fixes=int(g != base and g == guess),
                        harm=int(g == base and g != guess),
                        changed=int(guess != base),
                        changed_error=int(g != base and g != guess and guess != base),
                        shared_exact=int(g == disagreement(base, b["slots"][arm], REFERENCE_FLOOR)),
                        skipped=int(not b["slots"][arm]),
                        empty=int(not guess),
                    )
                    bydoc[arm][source].update(delta)
                    for category in categories:
                        byarm[arm][category].update(delta)
                    if guess != base:
                        compared[arm].append(
                            dict(
                                document=key,
                                field=b["id"],
                                truth=g,
                                original=base,
                                proposed=guess,
                                evidence=b["slots"][arm],
                            )
                        )
                    if item["group"] is not None:
                        checks[arm][item["group"]].append((base == g, guess == g, g))
            for arm, groups in checks.items():
                if len(groups) != 8:
                    raise ValueError("Missing matched pairs")
                for group in groups.values():
                    if len(group) != 2 or group[0][2] == group[1][2]:
                        raise ValueError("Unpaired controls")
                    change = dict(
                        pairs=1,
                        base_both=int(all(s[0] for s in group)),
                        proposed_both=int(all(s[1] for s in group)),
                    )
                    bydoc[arm][source].update(change)
                    for category in ("all", ref["mode"], "held" if ref["held"] else "familiar", "matched"):
                        byarm[arm][category].update(change)
    if seen != set(truth) or len(seen) != COUNT * len(CONDITIONS):
        raise ValueError("Incomplete challenge")
    summaries = {}
    for a, bygroup in byarm.items():
        summaries[a] = dict(
            all=dict(bygroup["all"]),
            by={k: dict(v) for k, v in bygroup.items() if k != "all"},
            bootstrap=bootstrap(bydoc[a]),
            common=common_comparison(bydoc, a),
            examples=compared[a],
        )
    return summaries


def gate(summary):
    g = summary["by"]
    checks = {
        k: g[k]["proposed"] >= g[k]["base"] for k in ("regular", "amount", "id", "blank", "held", "matched")
    }
    checks.update(
        paired=g["matched"]["proposed_both"] >= g["matched"]["base_both"],
        positive=summary["bootstrap"]["fields"]["ci95"][0] > 0,
        blank_unchanged=g["blank"]["changed"] == 0,
    )
    return checks


def evaluate(work):
    root = work / "lens"
    folder = root / "proof"
    choice = frozen(root)
    pin = read_json(folder / "sealed.json")
    checked(root / "choice.json", pin["choice"])
    for k in ("manifest", "truth"):
        checked(folder / (k + ".json"), pin[k])
    if (folder / "results.json").exists():
        raise FileExistsError("Already evaluated")
    log = predict(folder, root, folder / "outputs.json", choice["models"])
    policies = {a: choice["candidates"][a]["cutoffs"] for a in ARMS}
    summaries = summarize(folder, log, policies)
    best = choice["selected"]
    checks = gate(summaries[best]) if best else {"development": False}
    passed = all(checks.values())
    result = dict(
        sealed=digest(folder / "sealed.json"),
        outputs=digest(folder / "outputs.json"),
        selected=best,
        checks=checks,
        passed=passed,
        models=summaries,
    )
    dump(folder / "results.json", result)
    for name, s in summaries.items():
        print(name, s["all"], s["bootstrap"]["fields"])
    print("Selected", best, checks, "passed", passed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    evaluate(p.parse_args().work)
