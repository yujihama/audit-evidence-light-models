"""Select one print reader on development data. A blank tie is broken by field-weighted accuracy."""

import argparse
from pathlib import Path
from . import jp_forms
from .print_release import PRINT_READERS, check_run
from .sources import read_json, dump, digest

WEIGHTS = {"forms_dev": 50, "dev": 25, "widths_dev": 15, "isolated_dev": 10}


def rank(sets):
    if set(sets) != set(WEIGHTS):
        raise ValueError("Incomplete set of development tests")
    for s in sets.values():
        if not (
            0 <= s["exact"] <= s["n"]
            and s["n"] > 0
            and s["blank"] > 0
            and 0 <= s["false_spots"] <= s["blank"]
        ):
            raise ValueError("Invalid development results")
    return dict(
        blank=sum(s["blank"] for s in sets.values()),
        spurious=sum(s["false_spots"] for s in sets.values()),
        score=sum(sets[k]["exact"] / sets[k]["n"] * weight for k, weight in WEIGHTS.items()),
    )


def select(jp):
    table = {}
    reference = {}
    for key in PRINT_READERS:
        meta = check_run(jp / key)
        arm = {}
        body = meta["models"]["line_body.onnx"]
        for subset in WEIGHTS:
            forms = subset == "forms_dev"
            path = jp / subset / (key + ("_forms.json" if forms else "_retry.json"))
            data = read_json(path)
            label = digest(path.parent / "manifest.json")
            if forms:
                if (
                    data["run"]["reader"] != {"print_only": body}
                    or data["run"]["profile"] != "commercial_int8"
                ):
                    raise ValueError("Unexpected form reader")
                s = jp_forms.score(jp / subset, data)["groups"]
                hit = "exact_retry"
            else:
                if (
                    data["body"] != body
                    or data["labels"] != label
                    or not data.get("retry", data.get("retry_below"))
                    or len(data["rows"]) != data["count"]
                ):
                    raise ValueError("Unexpected print reader")
                s = data["metrics"]
                hit = "exact"
            arm[subset] = dict(
                exact=s["all"][hit],
                n=s["all"]["n"],
                blank=s["blank"]["n"],
                false_spots=s["blank"]["n"] - s["blank"][hit],
                file=digest(path),
                inputs=label,
            )
            counts = (s["all"]["n"], s["blank"]["n"])
            if reference.setdefault(subset, counts) != counts:
                raise ValueError("Unpaired development scores")
        table[key] = dict(sets=arm, **rank(arm), recipe=digest(jp / key / "training.json"))
    key = max(table, key=lambda k: (-table[k]["spurious"], table[k]["score"]))
    return dict(
        method="minimum spurious outputs then weighted nonblank accuracy",
        weights=WEIGHTS,
        readers=table,
        chosen=key,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jp", type=Path)
    root = p.parse_args().jp
    out = root / "selection-frozen.json"
    result = select(root)
    if out.exists() and result != read_json(out):
        raise ValueError("Development results changed since selection")
    if not out.exists():
        dump(out, result)
    for key, arm in result["readers"].items():
        print(key, *[arm["sets"][k]["exact"] for k in WEIGHTS], arm["spurious"], round(arm["score"], 4))
    print("Selected", result["chosen"], digest(out))
