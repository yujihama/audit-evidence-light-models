"""Review evidence only. Require a matching full-field reading or a close alternative at the same position."""

from field_lens.optics import PAIRS, disagreement

SUPPORT = ("observed", "rival")


def support(field, j, group):
    """Return the strength of corroboration from the two full-field readers.

    An observed spelling has to reproduce the rest of the line. A runner-up
    needs close support at this position and the rest of the line unchanged.
    """
    text = field["candidate"]
    if group not in PAIRS or not 0 <= j < len(text) or text[j] not in group:
        raise ValueError("Invalid substitution")
    current = text[j]
    other = group[1 - group.index(current)]
    changed = text[:j] + other + text[j + 1 :]
    observed = False
    rival = False
    for r in field["readings"]:
        word = r["text"]
        if not r["mode"]:
            raise ValueError("Missing view")
        if len(r["peaks"]) != len(text) or word not in (text, changed):
            continue
        mark = r["peaks"][j]
        if mark["ch"] != word[j]:
            raise ValueError("Inconsistent full-field peak")
        if word == changed:
            observed = True
        elif r["mode"] == "original" and mark["alt"] == other and mark["gap"] <= 3.0:
            rival = True
    return "observed" if observed else "rival" if rival else "none"


def allowed(hits, policy):
    if policy not in SUPPORT:
        raise ValueError("Missing support level")
    return [h for h in hits if h["support"] == "observed" or (policy == "rival" and h["support"] == "rival")]


def recommend(field, hits, policy, cutoffs):
    if (
        field.get("status") != "要確認"
        or field.get("auto_value") is not None
        or field.get("coverage_verified")
    ):
        raise ValueError("Only review candidates can be inspected")
    slots = [dict(h, support=support(field, h["index"], h["group"])) for h in hits]
    old = field["candidate"]
    new = disagreement(old, allowed(slots, policy), cutoffs)
    if old != new and sum(c != d for c, d in zip(old, new, strict=True)) != 1:
        raise ValueError("Expected a single change")
    return dict(previous=old, proposed=new, checks=slots, policy=policy)
