"""Verify the full training lineage, then construct a text-only, CPU review candidate."""

from field_audit.print_only import PrintReviewer, validate, verify, PARTS
from field_distill.print_release import check_run, sources
from field_distill.sources import checked, digest, read_json
from . import ARMS, BASE, EXPOSURES, LR, RECIPE, SEED, SLOTS, STEPS, WARM_START


def parent(root):
    folder = root / "jp" / BASE
    checked(folder / "training.json", RECIPE)
    checked(folder / "ema.pt", WARM_START)
    if verify()["recipe"] != RECIPE:
        raise ValueError("Base package no longer matches the development selection")
    return check_run(folder)


def inspect(folder, original):
    name = folder.name
    info = validate(folder, sources(), "self_ema")
    length = info["steps"]
    if name == BASE:
        checked(folder / "training.json", RECIPE)
        return info
    if name not in ARMS or set(info["models"]) != set(PARTS):
        raise ValueError("Unregistered rescan variant")
    checked(folder / "ema.pt", info["checkpoint"])
    if info["punctuation"] != dict(original["punctuation"], draws=STEPS * SLOTS):
        raise ValueError("Unexpected punctuation source")
    prior = original["continuation"]
    trial = info["continuation"]
    attempted = 0 if name == "repeat" else STEPS * EXPOSURES
    if (
        info["models"]["chars.txt"] != original["models"]["chars.txt"]
        or any(
            info[k] != original[k] for k in ("input", "batch", "hard", "clean", "singles", "blank", "params")
        )
        or length != STEPS
        or info["lr"] != LR
        or info["seed"] != SEED
        or trial["arm"] != name
        or trial["prior"] != prior
        or trial["recipe"] != RECIPE
        or trial["checkpoint"] != WARM_START
        or trial["base_steps"] != original["steps"] + prior["base_steps"]
        or trial["styles"] != prior["styles"]
        or trial["additional"] != prior["additional"]
        or trial["attempted"] != attempted
        or trial["per_step"] * length != attempted
        or len(trial["by_style"]) != len(trial["styles_in_order"])
        or sum(n for n, _ in trial["by_style"]) != attempted
        or sum(k for _, k in trial["by_style"]) != trial["used"]
        or any(k < 0 or k > n for n, k in trial["by_style"])
        or not (
            0
            <= trial["used"]
            <= min(trial["supported_flat"], trial["supported_paper"])
            <= max(trial["supported_flat"], trial["supported_paper"])
            <= attempted
        )
        or (bool(trial["used"]) != bool(attempted))
    ):
        raise ValueError("Unpaired print continuation")
    return info


def folders(root):
    return {BASE: root / "jp" / BASE, **{k: root / "separate" / k for k in ARMS}}


def inventory(root):
    base = parent(root)
    data = {k: inspect(f, base) for k, f in folders(root).items()}
    counts = data["repeat"]
    for name in ("flat", "paper"):
        if (
            data[name]["draws"] != counts["draws"]
            or data[name]["continuation"]["paired_slots"] != counts["continuation"]["paired_slots"]
        ):
            raise ValueError("Original source draws changed")
    if dict(data["flat"]["continuation"], arm="paper") != data["paper"]["continuation"]:
        raise ValueError("The two arms did not receive matched exposures")
    return {
        k: dict(body=data[k]["models"]["line_body.onnx"], recipe=digest(f / "training.json"))
        for k, f in folders(root).items()
    }


class Reader(PrintReviewer):
    def __init__(self, directory, receipt, threads=4):
        from ocr_pipe import LineReader

        data = read_json(checked(directory / "training.json", receipt["recipe"]))
        validate(directory, sources(), "self_ema")
        path = checked(directory / "line_body.onnx", receipt["body"])
        if data["models"]["line_body.onnx"] != receipt["body"]:
            raise ValueError("Different candidate")
        self.reader = LineReader(str(path), threads=threads, fix=False)
        if self.reader.fixes or self.reader.sess.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("CPU reader without corrections required")
        self.retry = True
        self.models = {"print_only": receipt["body"]}
