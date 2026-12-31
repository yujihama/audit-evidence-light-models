"""Score entire, actually observed hypotheses. Neither the ranker nor the risk model emits text."""

import json
import math
from pathlib import Path

import numpy as np

from .evidence import norm
from .image import MODEL
from .observe import UNKNOWN


def distinct(obs):
    # Preserve exact surface forms and never fill a missing digit from the manifest.
    return list(
        dict.fromkeys(s for s in (obs["source_text"], *(r["text"] for r in obs["readings"])) if norm(s))
    )


def image_count(obs):
    readings = obs["readings"]
    if not readings:
        return None
    return float(np.median([r["count"] for r in readings]))


def features(obs, text):
    reads = obs["readings"]
    key = norm(text)
    n = len(key)
    main = norm(obs["source_text"])
    image = obs["image"]
    supporting = [r for r in reads if r["text"] == text]
    rival = [r for r in reads if r["text"] != text]
    visual = reads[0]
    count = image_count(obs)

    def prob_quality(p):
        return -math.log10(max(1.0e-6, 1.0 - float(p))) / 6.0

    def best(rs, feature, fallback=0.0):
        return max((r[feature] for r in rs), default=fallback)

    def worst(rs, feature, fallback=0.0):
        return min((r[feature] for r in rs), default=fallback)

    base_agrees = obs["source_text"] == text
    support = len(supporting)
    resid = obs["residual"]
    thin = image.get("stroke_loss", 0.0)
    probs = [p["p"] for r in supporting for p in r["peaks"]]
    varying = len(set(r["text"] for r in reads))
    symbols = [c for c in key if not c.isalnum()]
    # No literal identifiers, expected values, document IDs or template IDs are features.
    return dict(
        primary=float(base_agrees),
        original=float(visual["text"] == text),
        surface_diff=norm(text) != text,
        has_support=bool(support),
        share=support / len(reads),
        votes=support / 4.0,
        interior=any(r["mode"] == "interior" for r in supporting),
        retry=len(reads) > 1,
        conflict=bool(rival),
        base_min=prob_quality(obs["min_conf"]),
        base_cf=prob_quality(obs["conf"]),
        gap=min(1.0, (obs["primary_gap"] if obs["primary_gap"] is not None else 12.0) / 12),
        prior_flag=obs["original_check"],
        unknown=bool(UNKNOWN.intersection(key)),
        base_unknown=obs["source_unknown"],
        source_conflict=obs["source_conflict"],
        multiple=len(obs["candidates"]) > 1,
        crossing=obs["crossing"],
        second_run=obs["second_agree"] is not None,
        second_diff=obs["second_agree"] is False,
        new_min=prob_quality(worst(supporting, "min_conf")),
        new_max=prob_quality(best(supporting, "min_conf")),
        gap_max=min(1.0, best(supporting, "gap") / 12.0),
        alternative=prob_quality(best(rival, "min_conf")),
        rejected=best(supporting, "reject"),
        best_reject=worst(supporting, "reject", 1.0),
        overall_reject=worst(reads, "reject"),
        reason_reject=visual["reject"],
        shorter=np.clip(count - n, -2.0, 2.0),
        delta=min(abs(count - n), 2.0),
        length_changed=min(abs(n - len(main)), 2),
        original_delta=min(abs(visual["count"] - n), 2.0),
        spread=min(2.0, best(reads, "count") - worst(reads, "count")),
        center_delta=min(2, abs(n - len(visual["centers"]))),
        wrong_length=obs.get("length") not in (None, n),
        length=n / 20.0,
        repeated=any(a == b for a, b in zip(key, key[1:])),
        exterior=min(1.0, 10.0 * resid.get("outside_ratio", 0.0)),
        interior_gap=min(1.0, 10.0 * resid.get("internal_ratio", 0.0)),
        edge=image["edge"],
        border=bool(image["border_pixels"]),
        binary=image["binary"],
        effective_rows=min(2.0, image["effective_rows"] / 18.0),
        repeated_rows=1.0 - image["effective_rows"] / max(1, image["band_height"]),
        symbol_sensitive=image["binary"] and obs["kind"] in ("amount", "date"),
        low_rows=max(0.0, 1.0 - image["effective_rows"] / 13.0),
        strong_base=base_agrees and obs["min_conf"] > 0.90,
        height=min(2.0, image["band_height"] / 24.0),
        contrast=image["contrast"] / 255.0,
        density=image["ink_pixels"] / max(1, image["ink_box"][2] * image["band_height"]),
        stroke_loss=math.sqrt(thin),
        signed=key.startswith(("+", "-")),
        missing_sign_risk=0.0 if key.startswith(("+", "-")) else math.sqrt(thin),
        symbol_share=len(symbols) / max(1, n),
        symbol_kinds=len(set(symbols)) / 4.0,
        mean_uncertainty=sum(1.0 - p for p in probs) / max(1, len(probs)),
        weak_glyphs=sum(p < 0.96 for p in probs) / max(1, len(probs)),
        density_residual=min(1.0, 10.0 * resid.get("density_ratio", 0.0)),
        variations=varying / 4.0,
        digit_fraction=sum(c.isdigit() for c in key) / max(1, n),
        uppercase_fraction=sum(c.isupper() for c in key) / max(1, n),
        source_repeats=any(a == b for a, b in zip(main, main[1:])),
        main_symbol_count_changed=sum(not c.isalnum() for c in main) != len(symbols),
        amount=obs["kind"] == "amount",
        date=obs["kind"] == "date",
        account=obs["kind"] == "account",
        identifier=obs["kind"] == "id",
    )


class Risk:
    """Small two-output MLP trained on held-out OCR runs, with independent logit calibration."""

    def __init__(self, config):
        self.config = config
        self.names = config["features"]
        self.networks = [
            [(np.asarray(w, np.float64), np.asarray(b, np.float64)) for w, b in layers]
            for layers in [config["layers"], *config.get("replicas", [])]
        ]
        self.shift = np.asarray(config["shift"])
        self.scale = np.asarray(config["scale"])
        self.temperature = np.asarray(config.get("slope", [1.0, 1.0]))
        self.intercept = np.asarray(config.get("bias", [0.0, 0.0]))

    @classmethod
    def load(cls, path=MODEL / "risk_commercial_int8.json"):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def logits(self, rows):
        x = (np.asarray(rows, np.float64) - self.shift) / self.scale
        total = 0.0
        for weights in self.networks:
            z = x
            for i, (w, b) in enumerate(weights):
                z = z @ w.T + b
                if i + 1 != len(weights):
                    z = np.tanh(z)
            total = total + z
        return total / len(self.networks)

    def rank(self, obs):
        values = distinct(obs)
        if not obs["readings"] or not values:
            return []
        f = [features(obs, text) for text in values]
        lg = self.logits([[row[name] for name in self.names] for row in f])
        prob = 1.0 / (1.0 + np.exp(-np.clip(lg * self.temperature + self.intercept, -40.0, 40.0)))
        # Preserve the generic OCR on ties. Replacements must be a complete visual reading.
        out = []
        for text, (err, deletion) in zip(values, prob):
            out.append(
                dict(text=text, p_error=float(err), p_delete=float(deletion), score=float(err + deletion))
            )
        return sorted(out, key=lambda p: p["score"])
