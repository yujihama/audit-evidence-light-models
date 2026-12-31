"""Read declared boxes with two synthetic-only CTC readers. No page detector or automatic approval."""

import itertools
import math
import re
from collections import Counter

import numpy as np

from .illumination import VERSION
from .observe import observe
from .vision import FieldReader

VERSION_FEATURES = "paired-visual-1"
PASSES = ("original", "padded", "binary", "interior")
TYPES = ("id", "amount", "date", "account")
SEPARATORS = ".,-/+()"
GROUPS = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\Z")


class Readers:
    """Both readers see the same strip, preprocessing and zoom. Attach independent evidence by view."""

    preprocessing = VERSION

    def __init__(self, paths, threads):
        if threads <= 0 or len(paths) != 2:
            raise ValueError("Expected a pair of CPU readers")
        self.models = [FieldReader(p, threads, probes=False, lighting=True) for p in paths]
        self.fingerprints = [r.sha256 for r in self.models]
        if len(set(self.fingerprints)) != 2 or any(
            m.session.get_providers() != ["CPUExecutionProvider"] for m in self.models
        ):
            raise ValueError("Expected two different models on CPU")

    def run(self, jobs):
        first, second = (reader.run(jobs) for reader in self.models)
        for a, b in zip(first, second, strict=True):
            a["second"] = b
        return first

    def read(self, image, spec, *, fast=False):
        h, w = image.shape[:2]
        # The box list is the whole inventory. Nothing is inferred about the rest of the page.
        options = {"retry_filter": needs_views} if fast else {}
        obs, _ = observe(image, spec, dict(w=w, h=h, lines=[]), self, **options)
        for o in obs:
            other = [r.pop("second") for r in o["readings"]]
            o["readings"].extend(dict(r, reader=1) for r in other)
        return obs


def decisive(first, second):
    """Skip the optional alternate views only when both primary readings agree strongly."""
    return (
        first["text"] == second["text"]
        and bool(first["text"])
        and "□" not in first["text"]
        and all(
            min(r["confidence"], default=0.0) >= 0.98
            and r["reject"] < 0.05
            and abs(r["count"] - len(r["text"])) < 0.35
            for r in (first, second)
        )
    )


def needs_views(field):
    a = field["readings"][0]

    def evidence(r):
        return dict(
            text=r["text"], count=r["count"], reject=r["reject"], confidence=[p["p"] for p in r["peaks"]]
        )

    return not decisive(evidence(a), evidence(a["second"]))


def withholding(obs):
    """An empty pair on the source cannot be overruled by a few specks on transformed views."""
    reads = obs["readings"]
    return (
        bool(reads)
        and sum(bool(r["text"]) for r in reads) * 2 <= len(reads)
        and not any(r["text"] for r in reads if r["mode"] == "original")
    )


def strip_format(x):
    """Remove field type, string length and character-pattern cues, retaining relative count errors."""
    if x.ndim != 2 or x.shape[1] != 146:
        raise ValueError("Unexpected feature count")
    x = x.copy()
    x[:, :4] = 0
    x[:, 14:34] = 0
    return x


def compact(field):
    """Exclude page transcription, identifiers, expected values, ledger constraints and coordinates."""
    image = field.get("image", {})
    return dict(
        kind=field["kind"],
        image={
            k: image.get(k, 0)
            for k in ("binary", "contrast", "edge", "effective_rows", "band_height", "stamp", "ink_pixels")
        },
        readings=[
            dict(
                text=r["text"],
                reader=r.get("reader", 0),
                mode=r["mode"],
                reject=r["reject"],
                count=r["count"],
                confidence=[p["p"] for p in r["peaks"]],
                gap=r["gap"],
                centers=len(r["centers"]),
            )
            for r in field["readings"]
        ],
    )


def candidate_matrix(obs):
    """Produce one row per *observed* string. A score cannot invent a new digit, sign or letter."""
    img = obs["image"]
    reads = obs["readings"]
    texts = list(dict.fromkeys(r["text"] for r in reads if r["text"]))
    if not texts:
        return [], []
    mapping = {(r["reader"], r["mode"]): r for r in reads}
    if len(mapping) != len(reads) or any((k, "original") not in mapping for k in (0, 1)):
        raise ValueError("Incomplete or duplicated reader views")
    counts = Counter(r["text"] for r in reads)
    kind = {"code": "id", "number": "account"}.get(obs["kind"], obs["kind"])
    if kind not in TYPES:
        raise ValueError("Unsupported field")
    common = [
        *[kind == k for k in TYPES],
        img["binary"],
        img["edge"],
        img["stamp"],
        img["contrast"] / 255,
        min(img["effective_rows"], 40) / 20,
        min(img["band_height"], 60) / 30,
        min(img["effective_rows"] / max(1, img["band_height"]), 1),
        len(texts) / 8,
        max(counts.values()) / len(reads),
        len(reads) == 8,
    ]
    prepared = {}
    for key, r in mapping.items():
        p = r["confidence"]
        if len(p) != len(r["text"]) or any(not 0 <= x <= 1 for x in p):
            raise ValueError("Missing evidence for a CTC symbol")
        certainty = min(p, default=0)
        prepared[key] = [
            r["reject"],
            min(20, -math.log(max(r["reject"], 1e-9))) / 10,
            certainty,
            min(15, -math.log(max(1 - certainty, 1e-8))) / 10,
            sum(p) / max(1, len(p)),
            min(r["gap"], 20) / 10,
        ]
    data = []
    for t in texts:
        n = len(t)
        row = common + [
            n / 12,
            sum(c.isdigit() for c in t) / n,
            sum(c.isalpha() for c in t) / n,
            t.isdigit(),
            t.startswith(("-", "+")),
            t.startswith("-"),
            t.endswith("-"),
            bool(GROUPS.fullmatch(t)),
            "□" in t,
            *[c in t for c in SEPARATORS],
            "0" in t,
            "O" in t,
            "1" in t,
            "I" in t,
            counts[t] / len(reads),
            max(counts.values()) == counts[t],
        ]
        for k in (0, 1):
            same = [r for r in reads if r["reader"] == k and r["text"] == t]
            row.extend(
                (
                    len(same) / 4,
                    max((min(r["confidence"]) for r in same), default=0),
                    min((r["reject"] for r in same), default=1),
                )
            )
        for key in itertools.product((0, 1), PASSES):
            if key not in mapping:
                row.extend([0.0] * 13)
                continue
            r = mapping[key]
            diff = n - r["count"]
            match = t == r["text"]
            row.extend(
                [
                    1,
                    match,
                    min(abs(diff), 3),
                    min(max(diff, -3), 3),
                    min(abs(n - r["centers"]), 3),
                    *prepared[key],
                    prepared[key][2] if match else 0,
                    prepared[key][0] if match else 0,
                ]
            )
        data.append(row)
    return texts, data


class Ranker:
    """Uncalibrated ordering score only. No threshold grants approval."""

    def __init__(self, cfg):
        if cfg["features"] != VERSION_FEATURES:
            raise ValueError("Unknown crop ranking features")
        self.visual = cfg["arm"].startswith("visual_")
        self.mean = np.asarray(cfg["mean"], dtype=np.float32)
        self.scale = np.asarray(cfg["scale"], dtype=np.float32)
        self.layers = [[np.asarray(a, dtype=np.float32) for a in pair] for pair in cfg["weights"]]
        if not self.layers or np.any(self.scale <= 0):
            raise ValueError("Invalid ranker")

    def score(self, rows):
        x = np.asarray(rows, dtype=np.float32)
        z = np.clip(((strip_format(x) if self.visual else x) - self.mean) / self.scale, -6, 6)
        output = []
        for w, b, u, c in self.layers:
            x = z @ w.T + b
            a = x / (1 + np.exp(-np.clip(x, -30, 30)))
            output.append((a @ u.T + c).ravel())
        scores = np.mean(output, axis=0)
        if scores.shape != (len(rows),) or not np.isfinite(scores).all():
            raise ValueError("Invalid ranking scores")
        return scores

    def rank(self, obs):
        texts, rows = candidate_matrix(obs)
        if not rows:
            return []
        return sorted(
            [dict(text=t, score=round(float(s), 6)) for t, s in zip(texts, self.score(rows), strict=True)],
            key=lambda q: -q["score"],
        )
