"""Optional, local review pass for the full-page demo. No page OCR, training or risk model."""

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

import demo_autofill
import demo_fields as fields
from demo_regions import UNKNOWN_TEXT, select, _span
from field_audit.evidence import norm
from field_audit.printed import Regions

EXAMPLES = fields.EXAMPLES.parent
SAMPLES = [
    EXAMPLES / "field_audit" / "tune-0000-fax.png",
    fields.EXAMPLES / "photo.png",
    fields.EXAMPLES / "print.png",
]
_LOCK = threading.Lock()


def reference(raw, index=0):
    """The document hash is of the original upload, never the filename or a converted page."""
    return hashlib.sha256(raw).hexdigest(), index


@lru_cache(maxsize=3)
def catalog(extra):
    paths = (
        [Path(extra)]
        if extra
        else [
            EXAMPLES / name / "manifest.json"
            for name in ("field_distill", "field_audit")
        ]
    )
    known = {}
    for path in paths:
        for doc in json.loads(path.read_bytes())["documents"]:
            sha = doc["sha256"]
            if len(sha) != 64 or len(bytes.fromhex(sha)) != 32:
                raise ValueError("Invalid original document digest")
            for page in doc["pages"]:
                key = (sha.lower(), page["number"] - 1)
                if key in known:
                    raise ValueError("Multiple definitions for the same page")
                known[key] = page
    return known


def match(ref, width, height):
    """Use the same allowlist as /fields. Drop any transcript, exact length and training metadata."""
    selected = catalog(None).get(ref)
    extra = os.environ.get("OCR_ASSIST_MANIFEST")
    if selected is None and extra:
        selected = catalog(extra).get(ref)
    if selected is None:
        return None
    # The interactive editor's 128-box limit is a batch size here, never an inventory limit.
    entries = selected["fields"]
    rows = selected.get("expected_rows", [])
    if not isinstance(rows, list) or not isinstance(entries, list) or not entries:
        raise ValueError("Invalid field inventory")
    n = fields.MAX_FIELDS
    valid = []
    for entry in entries:
        clean = fields.definition(
            dict(selected, fields=[entry], expected_rows=[]), ref[1], width, height
        )
        valid.extend(clean["fields"])
    if len({f["id"] for f in valid}) != len(valid):
        raise ValueError("Duplicate expected field")
    expected = []
    for i in range(0, len(rows), n):
        clean = fields.definition(
            dict(selected, fields=[entries[0]], expected_rows=rows[i : i + n]),
            ref[1],
            width,
            height,
        )
        expected.extend(clean["expected_rows"])
    return dict(clean, fields=valid, expected_rows=expected)


def _missing(page):
    if page is None:
        return []
    ids = {(f.get("row"), f["id"]) for f in page["fields"]}
    return [
        dict(row=row["id"], field=fid)
        for row in page.get("expected_rows", ())
        for fid in row["fields"]
        if (row["id"], fid) not in ids
    ]


@lru_cache(maxsize=2)
def _reader(threads):
    return Regions(threads, lines=True, retry=True)


def _failure(item):
    return dict(
        item,
        status="処理失敗",
        reasons=["再読処理に失敗", *item["reasons"]],
        candidate="",
        action=None,
        needs_review=True,
        auto_value=None,
    )


def _review(item, f):
    if (
        not f
        or f.get("error")
        or f.get("status") == "処理失敗"
        or "line_crop_unavailable" in f["reasons"]
    ):
        return _failure(item)
    jp = f.get("line_review") or {}
    if (
        f.get("auto_value") is not None
        or jp.get("auto_value") is not None
        or f.get("coverage_verified")
    ):
        raise ValueError("A review suggestion cannot certify text")
    candidate = (
        jp.get("candidate") if item["kind"] == "jp_line" else f.get("candidate")
    ) or ""
    image = f.get("image", {})
    source = item["source"]
    reasons = list(item["reasons"])
    # No inferred character, punctuation or prefix replacement. Preserve the exact strings for display.
    diff = bool(candidate and source and norm(candidate) != norm(source))
    incomplete = bool(set(candidate) & UNKNOWN_TEXT) or f.get("status") == "部分不明"
    if item.get("sparse_print"):
        candidate = ""
        status = "未検出"
        reasons.insert(0, "微かな印字のみ。値を特定できず原本確認が必要")
    elif image.get("blank") or (
        item.get("weak_ink")
        and not candidate
        and not item.get("context")
        and not image.get("stamp")
    ):
        status = "空欄の可能性"
        candidate = ""
        reasons.insert(0, "空欄か薄い印字かを目視確認")
    elif not source:
        status = "未検出"
    elif incomplete or item["unknown"]:
        status = "部分不明"
    elif not candidate:
        status = "再読不能"
    elif diff:
        status = "読み違い候補"
    elif item["flagged"]:
        status = "要確認"
    else:
        status = "一致"
    if "binary_amount_review" in f["reasons"]:
        # A lost sign can be absent from all OCR inputs. Agreement cannot restore that evidence.
        reasons.insert(0, "二値画像の金額は符号・小数点を元の帳票で確認")
        if status == "一致":
            status = "符号の確認"
    if diff:
        reasons.insert(
            0,
            "文字数が異なる"
            if len(norm(source)) != len(norm(candidate))
            else "同じ文字数で内容が異なる",
        )
    if incomplete:
        reasons.append("候補に不明文字あり")
    if not candidate and not image.get("blank"):
        reasons.append("再読で文字を特定できず")
    if image.get("stamp"):
        reasons.append("押印の重なり")
    if "crop_dispute" in f["reasons"]:
        reasons.append("再読候補間で差異")
        if status == "一致":
            status = "要確認"
    if "undersampled_binary" in f["reasons"]:
        reasons.append("低解像度の二値画像")
        if status == "一致":
            status = "要確認"
    evidence = [
        s
        for s in reasons
        if s not in item["reasons"]
        and s not in ("文字数が異なる", "同じ文字数で内容が異なる")
    ]
    if not item["safe"] and not item.get("sparse_print"):
        reasons.append("範囲が重なるため比較のみ")
    action = None
    if candidate and not incomplete and item["safe"]:
        if not item["line_ids"]:
            action = "add"
        elif diff or item["duplicate_ids"] or item["unknown"] or not source:
            action = "replace"
    # A match is not a calibrated assertion. Warnings reflect observed conflicts and omissions.
    return dict(
        item,
        status=status,
        reasons=list(dict.fromkeys(reasons)),
        candidate=candidate,
        action=action,
        needs_review=status != "一致",
        auto_value=None,
        different=diff,
        partial=incomplete,
        original_missing=not bool(source),
        evidence=evidence,
    )


def _groups(items):
    pending = []
    slots = area = 0
    for item in items:
        count = len(item.get("pieces") or [item])
        x, y, r, b = item["box"]
        size = (r - x) * (b - y)
        if pending and (
            slots + count > fields.MAX_FIELDS or area + size > fields.MAX_PIXELS
        ):
            yield pending
            pending = []
            slots = area = 0
        pending.append(item)
        slots += count
        area += size
    if pending:
        yield pending


def _batch(image, reader, items, number, rotation):
    # A spanning line is a single decision. A partial crop must never replace it.
    inputs = [region for item in items for region in item.get("pieces") or [item]]
    h, w = image.shape[:2]
    crops = reader(image, _spec(inputs, w, h, number, rotation))
    by_id = {f["id"]: f for f in crops["fields"]}
    cursor = 0
    out = []
    for item in items:
        parts = item.get("pieces")
        if not parts:
            field = by_id.get(str(cursor))
            reviewed = _review(item, field)
            if field and (
                reviewed["action"] in ("replace", "add")
                or item.get("_join") is not None
            ):
                reviewed["_crop_field"] = field
            out.append(reviewed)
            cursor += 1
            continue
        proposed = []
        extra_reasons = []
        failed = False
        for part in parts:
            f = by_id.get(str(cursor))
            reading = _review(dict(item, kind=part["kind"], source=""), f)
            failed |= reading["status"] == "処理失敗"
            for reason in reading["reasons"]:
                if reason not in item["reasons"]:
                    extra_reasons.append(reason)
            proposed.append(
                dict(
                    part,
                    candidate=reading["candidate"],
                    partial=reading.get("partial", False),
                    _crop_field=f,
                )
            )
            cursor += 1
        if failed:
            out.append(_failure(item))
            continue
        full = all(p["candidate"] and not p["partial"] for p in proposed)
        candidate = "　".join(p["candidate"] or "??" for p in proposed)
        out.append(
            dict(
                item,
                pieces=proposed,
                reasons=list(dict.fromkeys([*item["reasons"], *extra_reasons])),
                candidate=candidate,
                needs_review=True,
                status="結合行の確認" if full else "部分不明",
                partial=not full,
                action="replace" if full and item["safe"] else None,
                original_missing=False,
                auto_value=None,
                different=norm(candidate) != norm(item["source"]),
            )
        )
    return out


def _strip_crop_fields(items):
    for item in items:
        item.pop("_crop_field", None)
        for p in item.get("pieces") or ():
            if isinstance(p, dict):
                p.pop("_crop_field", None)


def _join_complete(out):
    # Do this only after every independent field has been read. A blank, a partial result
    # or a failed member keeps its own status. No missing text is guessed or appended.
    grouped = defaultdict(list)
    cards = []
    for item in out:
        join = item.pop("_join", None)
        if join is None:
            cards.append(item)
        else:
            grouped[join[0]].append((join[1], item))
    for entries in grouped.values():
        parts = [o for _, o in sorted(entries)]
        if not all(p["candidate"] and not p.get("partial") for p in parts):
            cards.extend(parts)
            continue
        parent = next(p for p in parts if p["line_ids"])
        source = parent["source"]
        candidate = "　".join(p["candidate"] for p in parts)
        reasons = ["複数の期待欄が1行として検出されました"]
        for p in parts:
            reasons.extend(p.get("evidence", ()))
        pieces = [
            {
                k: p[k]
                for k in ("field_id", "kind", "box", "candidate", "_crop_field")
                if k in p
            }
            for p in parts
        ]
        cards.append(
            dict(
                parent,
                context=[],
                safe=True,
                action="replace",
                status="結合行の確認",
                needs_review=True,
                pieces=pieces,
                candidate=candidate,
                field_id=" / ".join(p["field_id"] for p in parts),
                reasons=list(dict.fromkeys(reasons)),
                box=_span([p["box"] for p in parts]),
                different=norm(candidate) != norm(source),
            )
        )
    for card in cards:
        card.pop("evidence", None)
    return sorted(cards, key=lambda p: p["id"])


def _spec(items, w, h, number, rotation):
    # Opaque local IDs and geometry only. OCR hypotheses, field IDs, row captions and truth never
    # enter either crop reader. A full page is processed once with a batch of in-memory crops.
    return dict(
        number=number,
        width=w,
        height=h,
        rotation=rotation,
        fields=[
            dict(id=str(i), box=item["box"], kind=item["kind"])
            for i, item in enumerate(items)
        ],
    )


def review(image, result, ref, *, dropped=(), threads=4, reader=None, auto_apply=True):
    started = time.perf_counter()
    w, h = result["w"], result["h"]
    errors = []
    try:
        page = match(ref, w, h)
    except Exception as exc:
        print("Invalid field inventory:", type(exc).__name__, file=sys.stderr)
        page = None
        errors.append("期待欄の定義を照合できません。自動検出だけを使用しました")
    missing = _missing(page)
    if missing:
        errors.append(f"期待行のうち {len(missing)} 欄に対応する枠がありません")
    items, rotation, skipped = select(image, result, page, dropped)
    for i, item in enumerate(items):
        item["id"] = i
    out = []
    active_reader = reader
    for group in _groups(items):
        try:
            with _LOCK:
                if active_reader is None:
                    active_reader = _reader(threads)
                out.extend(
                    _batch(
                        image,
                        active_reader,
                        group,
                        ref[1] + 1,
                        rotation,
                    )
                )
        except Exception as exc:
            print("Field pass failed:", type(exc).__name__, str(exc), file=sys.stderr)
            out.extend(_failure(item) for item in group)
    matched_fields = sum(f["origin"] == "expected" for f in out)
    out = _join_complete(out)
    failed = sum(f["status"] == "処理失敗" for f in out)
    if failed:
        errors.append(
            f"{failed} 欄を再読できませんでした。全体OCRの読みを保持しています"
        )
    try:
        if auto_apply and not errors and out:
            if active_reader is None:
                active_reader = _reader(threads)
            with _LOCK:
                demo_autofill.assess(image, active_reader, out, rotation)
    except Exception as exc:
        print(
            "Auto verification failed:",
            type(exc).__name__,
            str(exc),
            file=sys.stderr,
        )
        errors.append(
            "自動反映の照合に失敗しました。このページの全候補は初回読みを保持しています"
        )
    finally:
        _strip_crop_fields(out)
    report = dict(
        enabled=True,
        engine="field_audit.printed",
        threads=threads,
        state="failed"
        if out and failed == len(out)
        else "partial"
        if errors
        else "done"
        if out
        else "empty",
        inventory="matched" if page else "automatic",
        expected=len(page["fields"]) if page else 0,
        matched_fields=matched_fields,
        crops=sum(len(o.get("pieces") or [o]) for o in items),
        missing_definitions=missing,
        errors=errors,
        skipped=skipped,
        rotation=rotation,
        coverage_verified=False,
        items=out,
        needs_review=sum(f["needs_review"] for f in out),
        counts=dict(Counter(f["status"] for f in out)),
        auto_applied=0,
    )
    demo_autofill.apply_edits(result, report, auto_apply)
    report["ms"] = round((time.perf_counter() - started) * 1000, 2)
    return report


def attach(result, image, ref, **kwargs):
    """Optional enhancement must not invalidate a successful base result, even in a worker."""
    if not ref or "error" in result:
        return result
    try:
        result["assist"] = review(image, result, ref, **kwargs)
    except Exception as exc:
        print("Automatic review failed:", type(exc).__name__, str(exc), file=sys.stderr)
        result["assist"] = dict(
            enabled=True,
            state="failed",
            items=[],
            auto_enabled=False,
            text="\n".join(line["text"] for line in result.get("lines", [])),
            errors=["自動補完に失敗しました。全体OCRの結果を表示します"],
            needs_review=0,
            skipped={},
            expected=0,
            matched_fields=0,
            coverage_verified=False,
            inventory="automatic",
            auto_applied=0,
            triage_counts=dict(adopted=0, matched=0, rejected=0),
            rotation=0,
            ms=None,
        )
    return result
