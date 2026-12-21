"""Checks on the opt-in student's confirmed readings. These checks only withhold automation."""

import datetime
import re

# Accept both decimal conventions. No locale or amount is inferred from this test.
NUMBER = re.compile(
    r"[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?"
    r"|[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]+)?)"
)
DATE = re.compile(r"([0-9]{1,4})([./-])([0-9]{1,2})\2([0-9]{1,4})")


def plausible_date(text):
    if re.fullmatch(r"[0-9]{8}", text):
        candidates = [
            (text[:4], text[4:6], text[6:]),
            (text[4:], text[2:4], text[:2]),
            (text[4:], text[:2], text[2:4]),
        ]
    else:
        m = DATE.fullmatch(text)
        if not m:
            return False
        a, _, b, c = m.groups()
        candidates = [(a, b, c), (c, b, a), (c, a, b)]
    for y, m, d in candidates:
        if len(y) == 4 and len(m) <= 2 and len(d) <= 2:
            try:
                datetime.date(int(y), int(m), int(d))
                return True
            except ValueError:
                pass
    return False


def reasons(field, policy):
    value, kind = field["auto_value"], field["kind"]
    limit = policy.get("min_binary_rows")
    if limit is not None and field["image"].get("binary") is not False:
        # With too few distinct scanlines the original and checkers can all
        # agree on a different shape. Counting duplicated rows would miss this.
        rows = field["image"].get("effective_rows")
        if type(rows) is not int or rows < limit:
            yield "undersampled_binary"
    if kind == "id" and "id" in policy:
        # A plausible ID can consist entirely of common alphanumerics after a
        # symbol was lost. Even unanimous text cannot clear a shape warning.
        rule = policy["id"]
        # Punctuation at the margin is particularly hard to distinguish from a remnant,
        # a cedilla or a speck. Preserve the literal candidate in all cases.
        if value and (
            value[0] in rule.get("terminal_review", "") or value[-1] in rule.get("terminal_review", "")
        ):
            yield "unverified_id_edge"
        shape = field.get("shape_check") or {}
        threshold = rule["binary" if field["image"]["binary"] else "other"]
        if field["source_text"] != value:
            threshold = min(threshold, rule["conflict"])
        if not 0 <= shape.get("score", 1) < threshold:
            yield "unverified_id_shape"
        if not field.get("readings") or any(
            r["text"] != value
            or not 0 <= r.get("reject", 1) < rule["reject"]
            or len(r.get("peaks", [])) != len(value)
            or any(not rule["min_peak"] <= peak["p"] <= 1 for peak in r["peaks"])
            for r in field["readings"]
        ):
            yield "unverified_id_read"
    if kind == "date" and not plausible_date(value):
        yield "unverified_calendar_date"
    if kind == "account" and field.get("allowed_chars") is None and not re.fullmatch(r"[0-9]+", value):
        yield "unverified_account_format"
    if kind != "amount":
        return
    if not NUMBER.fullmatch(value):
        yield "amount_separators"
    meta = field["image"]
    scan = meta.get("rescan") or {}
    binary = meta["binary"]
    if not binary and (
        scan.get("score") is None or not 0 <= scan["score"] <= 1 or not 0 < scan.get("threshold", 0) <= 1
    ):
        yield "unverified_scan"
        return
    if binary or scan["score"] >= scan["threshold"]:
        if value != field["source_text"]:
            yield "scan_amount_conflict"
        if not binary and not value.startswith(("-", "+")):
            if not all(0 <= scan.get(k, 1.0) < policy["reprint_limit"] for k in ("phase_loss", "stroke_loss")):
                yield "reprocessed_sign_risk"


def confirm(field, policy):
    if field["status"] != "確定":
        return field
    conflicts = list(reasons(field, policy))
    if not conflicts:
        return field
    return dict(
        field,
        status="要確認",
        auto_value=None,
        coverage_verified=False,
        reasons=[*field["reasons"], *conflicts],
    )
