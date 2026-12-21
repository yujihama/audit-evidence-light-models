"""Select using only the four original development sets, before opening the separate examination."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from field_audit.evidence import norm
from field_audit.line_review import prepare_line, read_lines
from field_audit.printed import Regions
from field_distill.print_selection import WEIGHTS, rank
from field_distill.sources import checked, digest, dump, read_json
from . import BASE, HERE
from .readers import Reader, folders, inventory

SELECTION = "f3e85d2486e8d88500d36f8e52b9bd06fa4c627cd0cc874e816ddb97432b66af"
FORM_TRUTH = "a5d13da593180293973896e41a329f97172b4269d8f900154076966e030b8cf7"


def flag(labels, predictions):
    exact = n = blank = false_spots = 0
    for text, value in zip(labels, predictions, strict=True):
        if text:
            n += 1
            exact += int(text == value)
        else:
            blank += 1
            false_spots += int(bool(value))
    return dict(n=n, exact=exact, blank=blank, false_spots=false_spots)


def forms(reviewer, folder, docs):
    engine = Regions(4, lines=False)
    engine.reviewer = reviewer
    truth = read_json(checked(folder / "truth.json", FORM_TRUTH))
    values = []
    labels = []
    if len(docs) != 40 or set(truth) != {d["id"] for d in docs}:
        raise ValueError("Unexpected development forms")
    for doc in docs:
        path = checked(folder / doc["file"], doc["sha256"])
        frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        spec = doc["pages"][0]
        parsed = engine(frame, spec)
        for field, target in zip(parsed["fields"], spec["fields"], strict=True):
            if (
                field["auto_value"] is not None
                or field["status"] == "処理失敗"
                or field["id"] != target["id"]
            ):
                raise ValueError("Incomplete review candidates")
            if field["kind"] == "jp_line":
                labels.append(norm(truth[doc["id"]]["fields"][field["id"]]))
                values.append(norm(field.get("line_review", {}).get("candidate", "")))
    return labels, values


def evaluate(reviewer, folder, ref):
    manifest = read_json(checked(folder / "manifest.json", ref))
    if folder.name == "forms_dev":
        return forms(reviewer, folder, manifest["documents"])
    labels = []
    size = 64
    if folder.name == "dev":
        images = np.load(checked(folder / "views.npy", manifest["sha256"]), mmap_mode="r", allow_pickle=False)
        labels = [row["text"] for row in manifest["rows"] for _ in manifest["modes"]]
        crops = images.reshape(-1, *images.shape[-2:])
        size = 128
    elif folder.name in ("widths_dev", "isolated_dev"):
        crops = []
        for row in manifest["rows"]:
            raw = checked(folder / row["path"], row["sha256"]).read_bytes()
            crops.append(prepare_line(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)))
            labels.append(row["text"])
    else:
        raise ValueError("Development sets only")
    out = []
    for i in range(0, len(crops), size):
        out.extend(read_lines(reviewer.reader, crops[i : i + size], True)[0])
    return labels, out


def compare(rows):
    """Guard the blank and full-form controls. Require a gain over the fixed base."""
    base = rows[BASE]
    ok = []
    for key, r in rows.items():
        for subset in WEIGHTS:
            x, y = r["sets"][subset], base["sets"][subset]
            if (x["n"], x["blank"]) != (y["n"], y["blank"]):
                raise ValueError("Incomparable development scores")
        if (
            r["spurious"] <= base["spurious"]
            and r["sets"]["forms_dev"]["exact"] >= base["sets"]["forms_dev"]["exact"]
            and r["sets"]["isolated_dev"]["exact"] >= base["sets"]["isolated_dev"]["exact"] - 3
        ):
            ok.append(key)
    winner = max(ok, key=lambda k: (-rows[k]["spurious"], rows[k]["score"]))
    return winner if rows[winner]["score"] >= base["score"] + 0.10 else BASE


def choose(root):
    cv2.setNumThreads(1)
    home = root / "separate"
    path = home / "choice.json"
    if path.exists():
        raise FileExistsError("Selection already made")
    readers = inventory(root)
    dev = read_json(checked(root / "jp" / "selection-frozen.json", SELECTION))
    baseline = dev["readers"][BASE]["sets"]
    if dev["chosen"] != BASE or dev["weights"] != WEIGHTS:
        raise ValueError("Base selection changed")
    table = {}
    for arm, folder in folders(root).items():
        reviewer = Reader(folder, readers[arm])
        output = {}
        for k in WEIGHTS:
            inputs = baseline[k]["inputs"]
            labels, values = evaluate(reviewer, root / "jp" / k, inputs)
            result = flag(labels, values)
            if arm == BASE and any(baseline[k][q] != v for q, v in result.items()):
                raise ValueError(f"Baseline did not reproduce {k} {result}")
            output[k] = dict(**result, inputs=inputs)
        table[arm] = dict(sets=output, **rank(output))
        print(
            arm,
            *[output[k]["exact"] for k in WEIGHTS],
            table[arm]["spurious"],
            round(table[arm]["score"], 4),
            flush=True,
        )
    selected = compare(table)
    files = {f.name: digest(f) for f in sorted(HERE.glob("*.py"))}
    dump(path, dict(selection=SELECTION, readers=readers, results=table, chosen=selected, code=files))
    print("Selection", selected, digest(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    choose(p.parse_args().root)
