"""Use one synthetic-only Japanese recognizer on cropped horizontal lines.

This loader never opens page OCR, prior readers, post-corrections or training weights.
"""

import json
from pathlib import Path

from .image import MODEL
from .provenance import digest

MODEL_DIR = MODEL.with_name("line_print_only")
LOCK = Path(__file__).with_name("print_only.lock.json")
SOURCES = ("fonts", "paper", "geometry", "press")
PARTS = ("chars.txt", "line_body.onnx", "line_head.npz")


def verify_average(data):
    """Averaged weights are a new export. Never attribute an optimizer trace to them."""
    ids = ("keep", "flat", "paper", "style", "varied")
    info = data["average"]
    portions = {k: 1 for k in ids}
    if info["rule"] == "anchor":
        portions["kd"] = 5
    elif info["rule"] != "mean":
        raise ValueError("Unknown print average")
    members = info["members"]
    if (
        data.get("continuation")
        or data["teacher"] != "self_ema"
        or data.get("steps") != 0
        or set(members) != {"print_" + i for i in portions}
    ):
        raise ValueError("Unexpected averaged reader combination")
    recipes = set()
    for k, w in portions.items():
        rec = members["print_" + k]
        if (
            rec["parts"] != w
            or rec["steps"] != (48000 if k == "kd" else 20000)
            or not all(
                isinstance(rec[h], str) and len(rec[h]) == 64 for h in ("recipe", "checkpoint", "body")
            )
        ):
            raise ValueError("Invalid parent in print average")
        recipes.add(rec["recipe"])
    if len(recipes) != len(portions):
        raise ValueError("Duplicated print source")


def validate(directory, pins, teacher):
    """Validate a completed training run before freezing it or running the CPU comparison."""
    data = json.loads((directory / "training.json").read_bytes())
    alphabet = (directory / "chars.txt").read_bytes().decode("utf-8")
    if (
        set(data["models"]) != set(PARTS)
        or any(digest(directory / name) != data["models"][name] for name in PARTS)
        or (directory / "line_head_delta.json").exists()
    ):
        raise ValueError("Unexpected print weights or spelling overrides")
    if (
        len(alphabet) != 3352
        or data["characters"] != len(alphabet)
        or alphabet != "".join(sorted(set(alphabet)))
        or "□" in alphabet
        or any(c in alphabet for c in "\r\n\t")
    ):
        raise ValueError("Invalid printable alphabet")
    if (
        set(pins) != set(SOURCES)
        or any(data[k] != pins[k] for k in SOURCES)
        or data["initial"] != "random"
        or teacher not in (None, "self_ema")
        or data["teacher"] != teacher
        or data.get("parent")
    ):
        raise ValueError("Unexpected print training lineage")
    if "average" in data:
        verify_average(data)
    elif (
        bool(data["stats"][-1]["match"]) != bool(teacher)
        or data["stats"][-1]["step"] != data["steps"]
        or sum(data["draws"].values()) != data["steps"] * data["hard"]
    ):
        raise ValueError("Unexpected print training history")
    return data


def verify(directory=MODEL_DIR, lock=LOCK):
    spec = json.loads(lock.read_bytes())
    if digest(directory / "training.json") != spec["recipe"]:
        raise ValueError("Unregistered print recipe")
    data = validate(directory, spec["sources"], spec["teacher"])
    if data.get("continuation") != spec.get("continuation") or data.get("average") != spec.get("average"):
        raise ValueError("Unexpected additional print data")
    if data.get("punctuation") != spec.get("punctuation"):
        raise ValueError("Unexpected mark training data")
    if data["models"] != spec["files"]:
        raise ValueError("Unregistered print reader")
    return spec


class PrintReviewer:
    def __init__(self, threads, retry=False):
        from ocr_pipe import LineReader

        files = verify()["files"]
        self.models = {"print_only": files["line_body.onnx"]}
        self.retry = retry
        self.reader = LineReader(str(MODEL_DIR / "line_body.onnx"), threads=threads, fix=False)
        if self.reader.fixes or self.reader.sess.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("Expected a rule-free CPU reader")

    def __call__(self, crops, reduced=None):
        from .line_review import read_lines, layout_hints

        words, conf, views = read_lines(self.reader, crops, self.retry, reduced)
        out = []
        for word, p, attempt in zip(words, conf, views, strict=True):
            out.append(
                dict(
                    original=None,
                    original_confidence=None,
                    agree=None,
                    first_candidate=attempt[0]["text"] if attempt else word,
                    candidate=word,
                    candidate_confidence=float(p),
                    withheld=attempt[0].get("withheld") if attempt else None,
                    readings=attempt,
                    source="print_only",
                    status="要確認",
                    auto_value=None,
                )
            )
        if self.retry:
            layout_hints(crops, out, self.reader)
        return out
