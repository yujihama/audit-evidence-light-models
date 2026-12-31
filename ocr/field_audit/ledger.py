"""Join by intake IDs, never by returned position. Retain every expected page and field."""

import hashlib
import time
from collections import Counter, defaultdict

from .decision import decide
from .observe import observe


def failure(spec, reason):
    return dict(
        id=spec["id"],
        row=spec.get("row"),
        kind=spec.get("kind", "text"),
        required=spec.get("required", True),
        box=spec.get("box"),
        status="処理失敗",
        reasons=[reason],
        auto_value=None,
        source_text="",
        candidate="",
        display="",
        coverage_verified=False,
        count_range=None,
        recognized=0,
        candidates=[],
        ranked=[],
        readings=[],
        reread=False,
    )


def row_difference(spec):
    """Optionally compare template slots with an independent row/column inventory."""
    if "expected_rows" not in spec:
        return []
    expected = defaultdict(list)
    actual = defaultdict(list)
    for row in spec["expected_rows"]:
        expected[row["id"]].append(row["fields"])
    for f in spec["fields"]:
        actual[f.get("row", f["id"])].append(f["id"])
    issues = []
    for key in dict.fromkeys([*expected, *actual]):
        entries = expected.get(key, [])
        wanted = [field for fields in entries for field in fields]
        found = actual.get(key, [])
        if (
            len(entries) != 1
            or not wanted
            or len(wanted) != len(set(wanted))
            or Counter(wanted) != Counter(found)
        ):
            issues.append(dict(id=key, expected=wanted, defined=found))
    return issues


def field_complete(f):
    """A status label alone is insufficient for a downstream match."""
    if f.get("coverage_verified") is not True or f.get("reasons") != []:
        return False
    if f.get("status") == "確認済み空欄":
        return (
            f.get("required") is False
            and f.get("auto_value") is None
            and f.get("image", {}).get("blank") is True
            and not f.get("source_text")
            and f.get("count_range") == [0, 0]
        )
    value = f.get("auto_value")
    return (
        f.get("status") == "確定"
        and isinstance(value, str)
        and bool(value.strip())
        and value == f.get("candidate")
        and bool(f.get("source_text"))
        and f.get("count_range") == [len(value), len(value)]
    )


def definition_matches(spec, field, rotation):
    return (
        field.get("box") == spec.get("box")
        and field.get("rotation") == rotation
        and field.get("row") == spec.get("row")
        and field.get("kind") == spec.get("kind", "text")
        and field.get("required") is spec.get("required", True)
        and field.get("length") == spec.get("length")
        and field.get("allowed_chars") == spec.get("allowed_chars")
    )


def summarize(page, fields, *, reason=None, extra=(), **evidence):
    rows = defaultdict(list)
    for f in fields:
        rows[f["row"] if f.get("row") is not None else f["id"]].append(f)
    row_states = []
    for key, fs in rows.items():
        complete = all(field_complete(f) for f in fs)
        row_states.append(
            dict(
                id=key,
                fields=[f["id"] for f in fs],
                complete=complete,
                missing=all(f["status"] in ("未検出", "処理失敗") for f in fs),
            )
        )
    problems = [reason] if reason else []
    row_issues = row_difference(page)
    if row_issues:
        problems.append("row_inventory_mismatch")
    if not fields:
        problems.append("no_expected_fields")
    if any(not r["complete"] for r in row_states):
        problems.append("unverified_fields")
    return dict(
        number=page["number"],
        complete=not problems,
        reasons=problems,
        rows=row_states,
        row_issues=row_issues,
        fields=fields,
        outside=list(extra),
        **evidence,
    )


def failed_page(page, reason, **detail):
    return summarize(page, [failure(s, reason) for s in page["fields"]], reason=reason, **detail)


def apply_amount_review(field, policy, *, image=None):
    """A final veto for scans whose sign or decimal mark may already be gone."""
    if policy not in (None, "binary", "degraded", "all"):
        raise ValueError("Unknown amount review policy")
    if policy is None or field["kind"] != "amount" or field["status"] != "確定":
        return field
    continuous = field.get("image", {}).get("binary") is False
    if policy == "binary" and continuous:
        return field
    reason = "amount_review" if policy == "all" else "binary_amount_review"
    if policy == "degraded":
        from .scan import scan_evidence

        check = scan_evidence(image, field)
        field = dict(field, scan_check=check)
        if continuous and check["score"] is not None and check["score"] < check["threshold"]:
            return field
        if continuous:
            reason = "scan_amount_review"
    return dict(
        field,
        status="要確認",
        reasons=[*field["reasons"], reason],
        auto_value=None,
        coverage_verified=False,
    )


def process_page(image, spec, result, reader, risk, *, review_amounts=None, line_reviewer=None, **details):
    t0 = time.perf_counter()
    if (
        reader.sha256 != risk.config["visual_sha256"]
        or getattr(reader, "preprocessing", None) != risk.config.get("preprocessing")
        or reader.stroke_sha256 != risk.config["stroke_sha256"]
        or getattr(reader, "phase_sha256", None) != risk.config.get("phase_sha256")
        or result.get("profile") != risk.config["source"]["profile"]
    ):
        return failed_page(spec, "model_calibration_mismatch")
    obs, extra = observe(image, spec, result, reader, risk=risk)
    decisions = [apply_amount_review(decide(o, risk), review_amounts, image=image) for o in obs]
    if line_reviewer is not None:
        from .line_review import attach

        attach(image, decisions, line_reviewer)
    timings = dict(result.get("ms", {}))
    page = summarize(
        spec,
        decisions,
        extra=extra,
        pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
        profile=result["profile"],
        models=result.get("models_used", {}),
        orientation=dict(side=result.get("side"), up=result.get("up")),
        times=timings,
        tables=result.get("tables", []),
        table_info=result.get("table_info", {}),
        icons=result.get("icons", []),
        **details,
    )
    timings["欄照合"] = round((time.perf_counter() - t0) * 1000, 3)
    return page


def reconcile_document(doc, pages, *, actual_count, errors=(), source_hash=None):
    """Propagate failures including duplicate results, missing pages, and unmatched page IDs."""
    by_number = defaultdict(list)
    for p in pages:
        by_number[p["number"]].append(p)
    numbers = Counter(p["number"] for p in doc["pages"])
    issues = list(errors)
    if not numbers:
        issues.append("no_expected_pages")
    expected = doc.get("page_count", len(numbers))
    # Express gaps as inclusive ranges, even when no template could be located.
    # Never allocate one placeholder per page of an untrusted page_count.
    gaps = []
    cursor = 1
    for n in sorted(k for k in numbers if 1 <= k <= expected):
        if n > cursor:
            gaps.append([cursor, n - 1])
        cursor = n + 1
    if cursor <= expected:
        gaps.append([cursor, expected])
    if len(numbers) != expected or any(i != n or numbers[n] != 1 for i, n in enumerate(sorted(numbers), 1)):
        issues.append("invalid_page_sequence")
    if actual_count != expected:
        issues.append("page_count_mismatch")
    if doc.get("sha256") and doc["sha256"] != source_hash:
        issues.append("source_hash_mismatch")
    unexpected = sorted(set(by_number) - set(numbers))
    if unexpected:
        issues.append("unexpected_pages")
    checked = []
    for spec in doc["pages"]:
        n = spec["number"]
        matches = by_number[n]
        if numbers[n] != 1 or len(matches) > 1:
            checked.append(failed_page(spec, "duplicate_page"))
        elif not matches:
            checked.append(failed_page(spec, "missing_page"))
        else:
            item = matches[0]
            keys = [s["id"] for s in spec["fields"]]
            if len(keys) != len(set(keys)) or keys != [f["id"] for f in item.get("fields", [])]:
                checked.append(failed_page(spec, "field_id_mismatch"))
            elif item.get("complete") and (
                not keys
                or row_difference(spec)
                or item.get("reasons") != []
                or any(
                    not definition_matches(s, f, spec.get("rotation", 0)) or not field_complete(f)
                    for s, f in zip(spec["fields"], item["fields"])
                )
            ):
                checked.append(failed_page(spec, "invalid_completion"))
            else:
                checked.append(item)
    if not all(page.get("complete", False) for page in checked):
        issues.append("page_on_hold")
    match_values = (
        None
        if issues
        else [
            dict(page=p["number"], field=f["id"], value=f["auto_value"])
            for p in checked
            for f in p["fields"]
            if f["status"] == "確定"
        ]
    )
    return dict(
        id=doc["id"],
        complete=not issues,
        reasons=issues,
        expected_pages=expected,
        rendered_source_pages=actual_count,
        unexpected_pages=unexpected,
        undefined_page_ranges=gaps,
        source_sha256=source_hash,
        pages=checked,
        match_values=match_values,
    )


def reconcile_intake(manifest, records):
    """A missing document or failed task remains in the denominator even if no OCR task returned."""
    by_id = defaultdict(list)
    for result in records:
        by_id[result["id"]].append(result)
    counts = Counter(d["id"] for d in manifest["documents"])
    docs = []
    for d in manifest["documents"]:
        key = d["id"]
        if counts[key] > 1 or len(by_id[key]) > 1:
            item = reconcile_document(d, [], actual_count=None, errors=["duplicate_document"])
        elif not by_id[key]:
            item = reconcile_document(d, [], actual_count=None, errors=["missing_document"])
        else:
            record = by_id[key][0]
            issues = list(record.get("reasons", []))
            if record.get("unexpected_pages"):
                issues.append("unexpected_pages")
            item = reconcile_document(
                d,
                record.get("pages", []),
                actual_count=record.get("rendered_source_pages"),
                errors=issues,
                source_hash=record.get("source_sha256"),
            )
            item["unexpected_pages"] = sorted(
                set(item["unexpected_pages"] + record.get("unexpected_pages", []))
            )
            item["reasons"] = list(dict.fromkeys(item["reasons"]))
        docs.append(item)
    unexpected = sorted(set(by_id) - set(counts))
    totals = Counter(f["status"] for d in docs for p in d["pages"] for f in p["fields"])
    return dict(
        complete=bool(docs) and not unexpected and all(d["complete"] for d in docs),
        unexpected_documents=unexpected,
        documents=docs,
        statuses=dict(totals),
        expected_fields=sum(len(p["fields"]) for d in manifest["documents"] for p in d["pages"]),
    )
