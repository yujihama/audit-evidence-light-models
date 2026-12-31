"""Closed input lists. The visual trainer cannot load evaluation pages or OCR transcripts."""

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from field_audit.image import MODEL

# Derived from the 448 original pairs produced with field_audit.corpus (seed 134807).
# Pin the whole index and transcript, then every file before it can be used.
RISK_SHA = {
    "manifest.json": "9dbaa8afc8bf4626ce31fc3d5718747d2126875f4ba75dd7ae1b216ddd36c651",
    "truth.json": "d81ec2c36773139098c8f4b9d601c73e3cc944a38c93e1b8b54d6daa626d74fc",
}
FONTS_SHA = "b419714d70b2f59215de83ef7da7d088eb2acc6b9da08481b42696e653001678"
TEACHER_SHA = "6911391f1c5ad8c4ff4f8fbe565ab1cd70b9490337402ccefe56583835fe44ac"
COMPACT_SHA = "8c657b575da025b36672a41c640b2f2aa1503560401ff65a0e9e9d3a649f3e7c"


def digest(path):
    out = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            out.update(chunk)
            # Do not keep gigabytes of just-verified generator weights in the WSL page cache.
            if (
                str(path).endswith(".safetensors")
                and hasattr(os, "posix_fadvise")
                and f.tell() % (128 << 20) == 0
            ):
                os.posix_fadvise(f.fileno(), f.tell() - (128 << 20), 128 << 20, os.POSIX_FADV_DONTNEED)
    return out.hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def risk_sources(folder):
    """Return only the synthetic originals in the training split, in a deterministic order."""
    checked(MODEL / "fonts.json", FONTS_SHA)
    data = {}
    for name, sha in RISK_SHA.items():
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Only the approved risk partition is accepted ({name})")
        data[name] = json.loads(raw)
    truth = data["truth.json"]
    sources = []
    for i, doc in enumerate(data["manifest.json"]["documents"][::2]):
        key = f"risk-{i:04}-clean"
        obj = truth[key]
        if (
            doc["id"] != key
            or doc["file"] != key + ".png"
            or obj["version"] != "clean"
            or obj["template"] not in {f"T{n:02}" for n in range(6)}
        ):
            raise ValueError(key)
        sources.append((doc, obj["fields"]))
    if len(sources) != 448:
        raise ValueError("Partial training split")
    return sources


def pixels(folder, doc):
    raw = (folder / doc["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != doc["sha256"]:
        raise ValueError(f"Unexpected page {doc['id']}")
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
