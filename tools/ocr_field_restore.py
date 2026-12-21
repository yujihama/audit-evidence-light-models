"""Verify the local OCR evidence archives or restore only what is needed for offline scoring.

Requires the standard library only. Accept only the index received with this experiment and a
fresh destination. Matching hashes check consistency with that index, not its authorship.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

BLOCK = 1024 * 1024
EVALUATION = (
    "numeric-inputs.zip",
    "japanese.zip",
    "decisions.zip",
    "crops.zip",
    "typeset.zip",
    "replay.zip",
    "proof.zip",
    "review-amounts.zip",
    "lens-proof.zip",
)


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as inp:
        while chunk := inp.read(BLOCK):
            h.update(chunk)
    return h.hexdigest()


def relative(name):
    key = PurePosixPath(name)
    if (
        not key.parts
        or key.is_absolute()
        or key.as_posix() != name
        or "\\" in name
        or ":" in name
        or ".." in key.parts
        or any(p.endswith((" ", ".")) or p.casefold() in {"con", "nul", "prn", "aux"} for p in key.parts)
    ):
        raise ValueError("Unexpected archive path")
    return key


def needed(path):
    # Results files accompanying the inputs carry the full aggregate metrics.
    name = path.as_posix()
    if name.startswith(("fit/", "jp/")):
        return path.suffix == ".json"
    if name.startswith("bench/replay/"):
        return name == "bench/replay/results.json"
    if name.startswith("bench/typeset/"):
        return path.suffix == ".json"
    if name.startswith("bench/crops/"):
        return path.suffix in (".json", ".jsonl")
    if name.startswith("bench/"):
        return path.suffix == ".json"
    if name.startswith("review-money/"):
        return name == "review-money/evidence.json"
    if name.startswith("spacing/"):
        return path.suffix in (".json", ".jsonl")
    if name.startswith("lens/"):
        return name in ("lens/choice.json", "lens/proof/outputs.jsonl") or (
            name.startswith("lens/proof/") and path.suffix == ".json"
        )
    if name.startswith("separate/proof/"):
        return path.suffix == ".json"
    return name in ("results.json", "separate/choice.json")


def check(folder, dest=None, images=False, *, spacing=False):
    index = read(folder / "index.json")
    required = ("spacing-evidence.zip",) if spacing else EVALUATION
    if dest is not None:
        if not all(key in index for key in required):
            raise ValueError("Supply the independent evaluation directory")
        dest.mkdir(parents=True, exist_ok=False)
        dest = dest.resolve()
    nbytes = copies = count = 0
    for name, meta in sorted(index.items()):
        key = relative(name)
        if len(key.parts) != 1 or key.suffix != ".zip":
            raise ValueError("Invalid package name")
        if dest is not None and name not in required:
            continue
        path = folder / key
        if path.stat().st_size != meta["bytes"] or file_hash(path) != meta["sha256"]:
            raise ValueError(f"Archive changed: {key}")
        count += 1
        nbytes += meta["bytes"]
        with zipfile.ZipFile(path) as z:
            entries = z.infolist()
            if (
                len(entries) != meta["files"]
                or len({e.filename.casefold() for e in entries}) != len(entries)
                or sum(e.file_size for e in entries) != meta["expanded"]
            ):
                raise ValueError(f"Archive inventory mismatch: {key}")
            for info in entries:
                arc = relative(info.filename)
                if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError("Expected regular files")
                if (
                    dest is None
                    or not needed(arc)
                    and not (images and arc.suffix in (".png", ".npy", ".pdf"))
                ):
                    continue
                target = dest / arc
                if not target.resolve().is_relative_to(dest):
                    raise ValueError("Path outside destination")
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, target.open("xb") as out:
                    while chunk := src.read(BLOCK):
                        out.write(chunk)
                copies += 1
        print("Checked", name, flush=True)
    print(count, "archives", nbytes, "bytes", copies, "files restored")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="directory with index.json and recorded ZIP files")
    p.add_argument("--restore", type=Path, help="extract evaluation scores into a NEW folder")
    p.add_argument("--images", action="store_true", help="include evaluation images for example gallery")
    p.add_argument("--spacing", action="store_true", help="use the separate typography evidence folder")
    a = p.parse_args()
    if a.images and a.restore is None:
        p.error("--images requires --restore")
    check(a.folder, a.restore, a.images, spacing=a.spacing)
