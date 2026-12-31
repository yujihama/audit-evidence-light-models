"""Recompute the development decision and, if present, the single new test from saved readings."""

import argparse
from pathlib import Path

from field_distill.sources import checked, digest, read_json
from . import study, proof


def replay(work):
    base = work / "spacing"
    choice = read_json(base / "choice.json")
    inputs = study.verify_dev(work)
    if choice["inputs"] != inputs or choice["sources"] != study.sources():
        raise ValueError("Different sources or development inputs")
    if set(choice["models"]) != set(study.ARMS) or set(choice["measurements"]) != set(study.SPLITS):
        raise ValueError("Missing trial material")
    for k in study.SPLITS:
        f = base / "development" / (k + ".json")
        log = read_json(checked(f, choice["measurements"][k]))
        if (
            log["manifest"] != inputs[k]["manifest"]
            or log["models"] != choice["models"]
            or log["sources"] != choice["sources"]
        ):
            raise ValueError("Unpaired measurements")
        checked(f.with_suffix(".jsonl"), log["predictions"])
    new = study.score(work)
    for key, value in new.items():
        if value != choice[key]:
            raise ValueError("Selection differs: " + key)
    print("Reproduced development", choice["selected"], digest(base / "choice.json"), flush=True)
    folder = base / "proof"
    if choice["selected"] is None:
        if folder.exists():
            raise ValueError("Unexpected independent assessment without a winner")
        return
    recorded = read_json(folder / "results.json")
    if recorded != proof.summarize(folder, choice, read_json(folder / "outputs.json")):
        raise ValueError("Failed to reproduce decision, paired interval or selected examples")
    print("Reproduced trial", recorded["result"]["all"], "passed", recorded["passed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    replay(p.parse_args().work)
