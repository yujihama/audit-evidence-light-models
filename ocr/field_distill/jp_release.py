"""Stage the Japanese review model and its manifest without changing any page-OCR configuration."""

import argparse
import shutil
from pathlib import Path

from field_audit.line_review import STUDENT_FILES, verify

from .japanese import HERE, PINS, parent
from .jp_train import PIN
from .sources import digest, dump, read_json


def package(source, out):
    parent()
    lock = out.parent / "line_review.lock.json"
    if lock.exists() or out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    for f in STUDENT_FILES:
        shutil.copyfile(source / f, out / f)
    info = read_json(out / "transfer.json")
    if digest(source / "ema.pt") != info["checkpoint"]:
        raise ValueError("Unregistered export checkpoint")
    spec = dict(
        student={f: digest(out / f) for f in sorted(STUDENT_FILES)},
        parent=PINS,
        training=PIN,
        components=info.get("components", []),
        paper=read_json(HERE / "paper.lock.json")["sha256"],
        scans=read_json(HERE / "scans.lock.json") if info.get("scans") else None,
        extra=read_json(HERE / "extra.lock.json")["sha256"] if info.get("extra") else None,
        context=read_json(HERE / "context.lock.json")["sha256"] if info.get("context") else None,
        press=read_json(HERE / "press.lock.json")["sha256"] if info.get("press") else None,
        singles=read_json(HERE / "singles.lock.json")["sha256"] if info.get("singles") else None,
    )
    dump(lock, spec)
    verify(out, lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    package(**vars(parser.parse_args()))
