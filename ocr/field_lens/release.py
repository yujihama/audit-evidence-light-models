"""Export a review-only overlay only if the preselected model passed the sealed test."""

import argparse
from pathlib import Path
import shutil

from field_audit import printed
from field_distill.sources import checked, digest, dump, read_json
from .evaluate import gate, summarize
from .study import ARMS, frozen


def release(root, out):
    choice = frozen(root)
    proof = root / "proof"
    rec = read_json(proof / "results.json")
    sealed = read_json(checked(proof / "sealed.json", rec["sealed"]))
    checked(root / "choice.json", sealed["choice"])
    for k in ("manifest", "truth"):
        checked(proof / (k + ".json"), sealed[k])
    log = read_json(checked(proof / "outputs.json", rec["outputs"]))
    arm = choice["selected"]
    if (
        not arm
        or rec["selected"] != arm
        or not rec["passed"]
        or log["registry"] != choice["models"]
        or log["source"] != choice["sources"]
        or log["manifest"] != sealed["manifest"]
    ):
        raise ValueError("No reviewed model to export")
    policies = {a: choice["candidates"][a]["cutoffs"] for a in ARMS}
    rows = summarize(proof, log, policies)
    if rows != rec["models"] or gate(rows[arm]) != rec["checks"] or not all(rec["checks"].values()):
        raise ValueError("Different comparison results")
    printed.verify()
    info = choice["models"][arm]
    out.mkdir(parents=True, exist_ok=False)
    models = out / "models/field_lens"
    models.mkdir(parents=True)
    (out / "field_lens").mkdir()
    for name, key in (("training.json", "training"), ("lens.onnx", "model")):
        shutil.copyfile(checked(root / arm / name, info[key]), models / name)
        checked(models / name, info[key])
    target = out / "field_lens/approved.json"
    dump(
        target,
        dict(
            selected=arm,
            model=info["model"],
            training=info["training"],
            parent=digest(printed.LOCK),
            choice=sealed["choice"],
            test=digest(proof / "results.json"),
            passed=True,
            cutoffs=policies[arm],
        ),
    )
    print(arm, digest(target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    release(args.folder, args.out)
