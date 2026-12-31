"""Export a separate, review-only package only if its development choice passes the frozen test."""

import argparse
import shutil
from pathlib import Path

from field_audit.print_only import verify, PARTS
from field_distill.print_release import sources
from field_distill.sources import checked, digest, dump, read_json
from .readers import folders
from .proof import frozen


def stage(root, out):
    from .evaluate import measure

    choice = frozen(root)
    home = root / "separate"
    target = home / "proof" / "comparison.json"
    if not target.exists():
        raise ValueError("Independent comparison not yet run")
    measure(root)  # Recompute decisions and paired intervals from the stored predictions.
    result = read_json(target)
    if (
        result["winner"] != choice["chosen"]
        or result["choice"] != digest(home / "choice.json")
        or not result["eligible"]
    ):
        raise ValueError("Retain the original print model")
    source = folders(root)[result["winner"]]
    slot = choice["readers"][result["winner"]]
    train = read_json(checked(source / "training.json", slot["recipe"]))
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "models" / "line_print_only"
    dest.mkdir(parents=True)
    for name in (*PARTS, "training.json"):
        shutil.copyfile(source / name, dest / name)
    file = out / "field_audit" / "print_only.lock.json"
    file.parent.mkdir(exist_ok=False)
    dump(
        file,
        dict(
            files=train["models"],
            teacher="self_ema",
            sources=sources(),
            recipe=slot["recipe"],
            continuation=train["continuation"],
            punctuation=train["punctuation"],
            independent=digest(target),
        ),
    )
    print("Verified independent reader", verify(dest, file)["files"]["line_body.onnx"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    stage(args.root, args.out)
