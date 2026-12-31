"""Conservative field decisions. Raw alternatives are preserved separately from match values."""

import math

from .evidence import norm
from .observe import UNKNOWN
from .risk import image_count


def count_range(obs, radii):
    m = image_count(obs)
    if m is None:
        return None
    radius = radii["boundary" if obs["image"]["edge"] else "normal"]
    counts = [r["count"] for r in obs["readings"]]
    lo = max(0, math.ceil(min(counts) - radius))
    hi = max(0, math.floor(max(counts) + radius))
    # Halfway between integers, leave both possible counts visible.
    return [lo, hi] if lo <= hi else [max(0, math.floor(m)), max(0, math.ceil(m))]


def decide(obs, risk, *, threshold=None):
    outcome = initial_decision(obs, risk, threshold=threshold)
    if obs.get("shape_check"):
        from .shape_guard import hold_unfamiliar

        outcome = hold_unfamiliar(outcome, risk.config.get("shapes"))
    elif risk.config.get("shapes") and obs.get("readings"):
        raise ValueError("Missing glyph check")
    if obs.get("verification"):
        from .recheck import review

        outcome = review(outcome)
    if risk.config.get("pairs"):
        from .pair_check import hold_ambiguous

        outcome = hold_ambiguous(outcome, risk.config["pairs"])
    if risk.config.get("confirmation"):
        from .confirmation import confirm

        outcome = confirm(outcome, risk.config["confirmation"])
    return outcome


def initial_decision(obs, risk, *, threshold=None):
    if obs.get("error"):
        # An unreadable crop can fail before either reader has produced a record.
        obs = {"source_text": "", "readings": [], **obs}
    out = dict(
        obs,
        status="要確認",
        auto_value=None,
        candidate=obs["source_text"],
        display=obs["source_text"],
        count_range=None,
        recognized=0,
        reasons=[],
        ranked=[],
        coverage_verified=False,
        reread=len(obs["readings"]) > 1 or bool(obs.get("verification")),
        acceptance_score=None,
    )
    reasons = out["reasons"]

    def done(status, reason=None):
        if reason:
            reasons.append(reason)
        out["status"] = status
        text = out["candidate"]
        out["recognized"] = sum(c not in UNKNOWN and not c.isspace() for c in text)
        if status in ("部分不明", "読取不能"):
            # A marker is presentation only. Do not infer the missing position or length.
            interval = out["count_range"]
            fixed = interval and interval[0] == interval[1] == len(norm(text))
            if UNKNOWN.intersection(text):
                out["display"] = "".join(("□" if fixed else "［不明］") if c in UNKNOWN else c for c in text)
            else:
                out["display"] = "［不明］"
        else:
            out["display"] = text
        if status == "確定":
            out["auto_value"] = text
        return out

    if obs.get("error"):
        return done("未検出", obs["error"])
    meta = obs["image"]
    base = obs["source_text"]
    if meta["blank"]:
        if base or obs.get("grid_conflict"):
            return done("要確認", "output_on_blank")
        if obs["crossing"] or obs.get("orientation_mismatch"):
            return done("要確認", "cross_field" if obs["crossing"] else "orientation_mismatch")
        out["count_range"] = [0, 0]
        out["coverage_verified"] = True
        return done("要確認", "required_blank") if obs["required"] else done("確認済み空欄")
    if obs["readings"]:
        ranked = risk.rank(obs)
        out["ranked"] = ranked
        out["count_range"] = count_range(obs, risk.config["count_radii"])
        if ranked:
            out["candidate"] = ranked[0]["text"]
    if not base:
        # A recovery suggestion does not turn a completely missed field into a verified one.
        return done("未検出", "ink_without_detection" if meta["ink_pixels"] else "blank_unverified")
    if obs["crossing"] and not obs.get("isolated_neighbor"):
        reasons.append("cross_field")
    if obs.get("orientation_mismatch"):
        reasons.append("orientation_mismatch")
    if obs["source_conflict"]:
        reasons.append("overlapping_sources")
    if obs.get("grid_conflict"):
        reasons.append("grid_disagreement")
    if meta["stamp"]:
        reasons.append("stamp_interference")
    if meta["low_contrast"]:
        reasons.append("insufficient_contrast")
    if not obs["readings"] or not out["ranked"]:
        return done("部分不明" if UNKNOWN.intersection(base) else "要確認", "no_visual_verification")
    top = out["ranked"][0]
    chosen = norm(top["text"])
    interval = out["count_range"]
    reads = obs["readings"]
    votes = [r for r in reads if r["text"] == top["text"]]
    alphabet = obs.get("allowed_chars")
    if alphabet is not None and set(base + top["text"]) - set(alphabet):
        # A declared alphabet may veto a value, but cannot choose a replacement.
        reasons.append("unexpected_character")
    if obs.get("length") is not None and len(chosen) != obs["length"]:
        reasons.append("specified_length_mismatch")
    if interval[0] != interval[1]:
        reasons.append("count_uncertain")
    elif interval[0] != len(chosen):
        reasons.append("count_mismatch")
    if meta["edge"]:
        reasons.append("boundary_ink")
    if obs["kind"] == "amount" and meta["binary"] and not chosen.startswith(("-", "+")):
        # The sign may have vanished before OCR. This probe never inserts a sign.
        if meta.get("stroke_loss", 1.0) >= risk.config.get("stroke_limit", 0.03):
            reasons.append("fragile_amount_sign")
        if "phase_limit" in risk.config and meta.get("phase_loss", 1.0) >= risk.config["phase_limit"]:
            reasons.append("scan_phase_risk")
    if obs["kind"] == "amount" and not meta["binary"] and risk.config.get("rescan"):
        scan, expected = meta.get("rescan", {}), risk.config["rescan"]
        if (
            scan.get("model") != expected["model"]
            or scan.get("threshold") != expected["threshold"]
            or scan.get("score") is None
            or not 0 <= scan["score"] <= 1
        ):
            reasons.append("unverified_scan")
        elif scan["score"] >= expected["threshold"] and not chosen.startswith(("-", "+")):
            if not (
                0 <= scan.get("stroke_loss", 1.0) < risk.config["stroke_limit"]
                and 0 <= scan.get("phase_loss", 1.0) < risk.config["phase_limit"]
            ):
                reasons.append("reprocessed_sign_risk")
    # An offset primary CTC peak can leave a large apparent gap. Only resolve an
    # *internal* gap if the original view explains all ink with one centre per
    # glyph and every view agrees. Keep the original gap in the audit trail.
    explained = (
        obs["residual"].get("density_ratio", 1.0) == 0.0
        and len(reads[0]["centers"]) == len(chosen)
        and len(votes) == len(reads)
        and len(votes) >= 2
        and interval == [len(chosen), len(chosen)]
        and all(r["reject"] < 0.1 for r in reads)
    )
    if (
        obs["residual"].get("density_ratio", 0.0) > 0.02
        or obs["residual"].get("outside_ratio", 0.0) > 0.02
        or (obs["residual"].get("internal_ratio", 0.0) > 0.06 and not explained)
    ):
        reasons.append("unexplained_ink")
    if UNKNOWN.intersection(chosen):
        return done("部分不明" if any(c not in UNKNOWN for c in chosen) else "読取不能", "unknown_symbol")
    if min(r["reject"] for r in reads) >= 0.5:
        return done("読取不能", "visual_rejection")
    if obs["source_unknown"]:
        if UNKNOWN.intersection(base):
            out["candidate"] = base
            return done("部分不明" if any(c not in UNKNOWN for c in base) else "読取不能", "original_unknown")
        reasons.append("original_unknown")
    if obs["kind"] not in risk.config.get("kinds", ("id", "account", "amount", "date")):
        reasons.append("uncalibrated_kind")
    if not votes or len(votes) <= len(reads) // 2:
        reasons.append("unstable_read")
    if obs["kind"] == "amount" and len(votes) != len(reads):
        reasons.append("conflicting_amount")
    if obs["kind"] == "amount":
        mark = min((p["p"] for r in votes for p in r["peaks"] if p["ch"] in ",.-+"), default=1.0)
        if mark < risk.config.get("mark_confidence", 0.90) or (
            meta["binary"]
            and mark < risk.config.get("fax_mark_confidence", 0.0)
            and top["score"] > risk.config.get("fax_mark_risk", 1.0)
        ):
            reasons.append("uncertain_amount_mark")
    if votes and min(r["reject"] for r in votes) >= 0.5:
        reasons.append("unreliable_glyphs")
    if top["text"] != base and len(votes) < 2:
        reasons.append("unconfirmed_alternative")
    out["coverage_verified"] = not reasons
    if threshold is None:
        threshold = risk.config["threshold"]
    # Retain the calibrated probabilities. Use a stricter adoption cut-off when
    # overruling a confident original reading.
    multiplier = 2.0 if top["text"] != base and obs["min_conf"] >= 0.90 else 1.0
    out["acceptance_score"] = top["score"] * multiplier
    if (
        not math.isfinite(out["acceptance_score"])
        or not math.isfinite(threshold)
        or out["acceptance_score"] > threshold
    ):
        reasons.append("prediction_risk")
    if reasons:
        return done("要確認")
    return done("確定")
