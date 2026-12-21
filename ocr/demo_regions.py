"""Select horizontal crops from an existing page result. All stored boxes use source pixels."""

from collections import Counter, defaultdict
import math
import re

import cv2
import numpy as np

from demo_fields import MAX_CROP_AREA, MAX_FIELDS, MAX_PIXELS, _suggest_kind
from field_audit.evidence import bounds, norm, overlap, reconcile_lines
from demo_columns import columns, labelled_value, beside_labels, leading_mark
from field_audit.observe import UNKNOWN, slots
from page_pool import rot_pts

IMPORTANT = re.compile(
    r"金額|代金|費用|税込|税抜|合計|残高|単価|支払|振込|請求|日付|期限|年月日|発行日|番号|口座|銀行|伝票|登録ID|[¥￥円]|[0-9]|(?:^|[^A-Z])(?:ID|NO|REF|INV)[-:/A-Z]+$|^[A-Z]{2,8}-[A-Z]{2,12}$"
)
UNKNOWN_TEXT = UNKNOWN | {"?", "〓"}


def _rect(box, w, h, pad=0):
    left, t, r, b = box
    return [
        max(0, math.floor(left - pad)),
        max(0, math.floor(t - pad)),
        min(w, math.ceil(r + pad)),
        min(h, math.ceil(b + pad)),
    ]


def _safe_pad_rect(base_box, w, h, k, lines, own_ids):
    """Adaptively pad a detected line box without newly covering unrelated lines."""
    left, top, right, bottom = base_box
    side = bool(k % 2)
    lh = (right - left) if side else (bottom - top)
    px = min(8, max(5, round(0.16 * lh)))
    py = min(5, max(3, round(0.11 * lh)))
    # In page coords: horizontal upright axis is x when k%2==0, y when k%2==1.
    pads = [py, px, py, px] if side else [px, py, px, py]
    cur = _rect(base_box, w, h, 2)
    others = [o["_rect"] for o in lines if o["_idx"] not in own_ids]
    already = {i for i, o_rect in enumerate(others) if _covered(cur, o_rect)}
    for idx, pad in enumerate(pads):
        trial = list(cur)
        if idx < 2:
            trial[idx] = max(0, math.floor(base_box[idx] - pad))
        else:
            limit = w if idx == 2 else h
            trial[idx] = min(limit, math.ceil(base_box[idx] + pad))
        if any(i not in already and _covered(trial, o_rect) for i, o_rect in enumerate(others)):
            continue
        cur = trial
    return cur


def _quad(a):
    left, t, r, b = a
    return [[left, t], [r, t], [r, b], [left, b]]


def _span(boxes):
    return [
        min(a[0] for a in boxes),
        min(a[1] for a in boxes),
        max(a[2] for a in boxes),
        max(a[3] for a in boxes),
    ]


def _covered(a, b):
    """Consider containment even when a detected table cell spans multiple rows."""
    shared = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return shared > 0.22 * max(
        1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    )


def _dimensions(a, side):
    w, h = a[2] - a[0], a[3] - a[1]
    return (h, w) if side else (w, h)


def _axis(a, k):
    return (a[0], a[1], -a[2], -a[3])[k]


def _kind(text):
    s = norm(text)
    if re.fullmatch(r"[0-9]{7,14}", s):
        return "account"
    if re.fullmatch(r"[0-9]{4}[-./][0-9]{2}[-./]?[0-9]{2}", s):
        return "date"
    if re.fullmatch(r"[-0-9A-Z.,/+():%□■?�]+", s):
        cleaned = re.sub("[□■?�]", "0", s)
        return _suggest_kind(cleaned)
    return "jp_line"


def _item(origin, box, hits, k, *, declared=None, grid="", crossing=False, hint=None):
    """Archive duplicates for comparison only. Anchors always address the original lines."""
    hits = sorted(hits, key=lambda o: _axis(o["_rect"], k))
    alts = [alt for o in hits for alt in o.get("alternatives", ())]
    text = "".join(o["text"] for o in hits)
    alternatives = list(dict.fromkeys(a["text"] for a in alts if a["text"]))
    kind = (
        declared["kind"]
        if declared
        else _kind(text or grid)
        if text or grid
        else hint or "jp_line"
    )
    important = kind in ("account", "amount", "date") or bool(
        IMPORTANT.search(norm(text or grid))
    )
    unknown = any(o.get("has_unknown") or o.get("unknown_spans") for o in hits) or bool(
        set(text) & UNKNOWN_TEXT
    )
    conflict = (
        (bool(grid) and norm(grid) != norm(text))
        or any(norm(a) != norm(text) for a in alternatives)
        or any(o.get("_grid_conflict") for o in hits)
    )
    uncertain = any(
        o.get("check") or o.get("agree") is False or o.get("_low") for o in hits
    )
    reasons = []
    if not text:
        reasons.append(
            {
                "cell": "表セルに未割当の印字",
                "column": "列見出しの下に未割当の印字",
                "label": "項目名の右に未割当の印字",
                "residual": "未割当の印字",
                "dropped": "除外された印字",
            }.get(origin, "期待欄に読み取りなし")
        )
    if unknown:
        reasons.append("不明文字を含む")
    if crossing:
        reasons.append("複数欄にまたがる検出")
    if conflict:
        reasons.append("通常検出と表の読みが競合")
    elif alts:
        reasons.append("表と通常検出が重複")
    if uncertain:
        reasons.append(
            "全体OCRが要確認"
            if not any(o.get("agree") is False for o in hits)
            else "全体OCRの読みに不一致"
        )
    if any(o.get("_low") for o in hits):
        reasons.append("信頼度が低い")
    if important:
        reasons.append("重要欄")
    if declared:
        reasons.append("原本と一致した期待欄")
    if len(hits) > 1:
        reasons.append("分割された検出")
    if grid and norm(grid) != norm(text) and grid not in alternatives:
        alternatives.append(grid)
    ids = [o["_idx"] for o in hits]
    alias = [o["_idx"] for o in alts]
    # Never replace a line spanning other fields, even when a cell candidate looks better.
    safe = not crossing and not any(
        not all(
            box[d] - 3 <= a["_rect"][d] and a["_rect"][d + 2] <= box[d + 2] + 3
            for d in (0, 1)
        )
        for a in alts
    )
    score = min(
        (float(o["conf"]) for o in hits if o.get("conf") is not None), default=None
    )
    return dict(
        origin=origin,
        field_id=declared["id"] if declared else None,
        box=box,
        kind=kind,
        source=text,
        line_ids=ids,
        duplicate_ids=alias,
        alternatives=alternatives,
        confidence=score,
        reasons=reasons,
        unknown=unknown,
        important=important,
        safe=safe,
        conflict=bool(conflict),
        flagged=bool(unknown or crossing or conflict or uncertain or not text or alts),
        priority=0
        if declared
        else 1
        if not text or unknown or crossing or conflict
        else 2
        if uncertain
        else 3,
    )


def _declared(page, lines, k, gray):
    """Account for every defined field including blank, undetected and split fields."""
    fields = page["fields"]
    mapped = defaultdict(list)
    cross, used = set(), set()
    contexts = defaultdict(list)
    contacts = defaultdict(list)
    by_id = {f["id"]: f["box"] for f in fields}
    for line in lines:
        inside, touched = slots(line, fields)
        for fid in set(inside + touched):
            contacts[fid].append(line)
        if len(inside) == 1:
            mapped[inside[0]].append(line)
        # An inventory may cover just one value inside a larger source line.
        # It is unsafe to replace the entire line even if the remainder has no inventory slot.
        outside = False
        if len(inside) == 1:
            region = by_id[inside[0]]
            outside = any(
                line["_rect"][d] < region[d] - 4
                or line["_rect"][d + 2] > region[d + 2] + 4
                for d in (0, 1)
            )
        if len(set(inside + touched)) > 1 or not inside or outside:
            cross.update(inside + touched)
            for key in set(inside + touched):
                contexts[key].append(line["text"])
        if inside or touched:
            used.add(line["_idx"])
    items = [
        _item(
            "expected",
            f["box"],
            mapped[f["id"]],
            k,
            declared=f,
            crossing=f["id"] in cross,
        )
        for f in fields
    ]
    for item in items:
        item["context"] = contexts[item["field_id"]]
    _joinable(items, contacts, fields, k, gray)
    return items, used


def _adjacent(a, b, r, x, gray):
    """An inset border may leave a few unused pixels. Reject overlaps and any ink in this gap."""
    y = 1 - x
    lo, hi = a[x + 2], b[x]
    if lo == hi:
        return True
    if not 0 < hi - lo <= min(6, (r[y + 2] - r[y]) * 0.20):
        return False
    view = gray.T if x else gray
    gap = view[r[y] : r[y + 2], lo:hi]
    return bool(gap.size and gap.min() > 200 and np.ptp(gap) < 32)


def _joinable(items, contacts, fields, k, gray):
    """Permit a joint decision only for a single detection fully contained by consecutive slots.

    Require an explicit common row and a shared vertical extent. An unverified gap, an alias
    from another reading, or even one competing line keeps all of the fields read-only.
    """
    rows = {f["id"]: f.get("row") for f in fields}
    candidates = defaultdict(list)
    for item in items:
        hits = contacts[item["field_id"]]
        if (
            len(hits) == 1
            and not hits[0].get("vert")
            and not hits[0].get("alternatives")
        ):
            candidates[hits[0]["_idx"]].append(item)
    x, y = k % 2, 1 - k % 2
    for idx, group in candidates.items():
        if not 2 <= len(group) <= 8:
            continue
        row = {rows[o["field_id"]] for o in group}
        if None in row or len(row) != 1:
            continue
        found = [i for item in group for i in item["line_ids"]]
        if found != [idx]:
            continue
        line = contacts[group[0]["field_id"]][0]
        inside, touched = slots(line, fields)
        if set(inside + touched) != {o["field_id"] for o in group}:
            continue
        boxes = sorted([o["box"] for o in group], key=lambda b: b[x])
        r = line["_rect"]
        if (
            r[x] < boxes[0][x] - 3
            or r[x + 2] > boxes[-1][x + 2] + 3
            or any(not _adjacent(a, b, r, x, gray) for a, b in zip(boxes, boxes[1:]))
            or any(r[y] < b[y] - 3 or r[y + 2] > b[y + 2] + 3 for b in boxes)
        ):
            continue
        for pos, item in enumerate(sorted(group, key=lambda o: _axis(o["box"], k))):
            item["_join"] = (idx, pos)


def _ink_band(gray, box, k):
    """Find a plausible printed band inside a cell or dropped detection, ignoring outer rules."""
    x, y, r, b = box
    if min(r - x, b - y) < 8 or (r - x) * (b - y) > MAX_CROP_AREA:
        return None
    view = np.rot90(gray[y:b, x:r], k)
    h, w = view.shape
    if w < 0.60 * h or w > h * 55:
        return None
    v = view[2:-2, 2:-2]
    # Local contrast is resilient to a slow shadow, unlike the mean intensity of a cell.
    smooth = cv2.GaussianBlur(v, (3, 3), 0.73)
    op = cv2.MORPH_BLACKHAT if np.median(v) > 96 else cv2.MORPH_TOPHAT
    ink = cv2.morphologyEx(smooth, op, np.ones((9, 9), np.uint8))
    mask = (ink > max(8, int(np.percentile(ink, 99) * 0.29))).astype(np.uint8)
    mask[mask.mean(1) > 0.78] = 0
    mask[:, mask.mean(0) > 0.79] = 0
    # Reject isolated noise without losing a detached sign or decimal point in the actual crop.
    n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, 4] >= 4
    keep[0] = False
    mask = keep[components].astype(np.uint8)
    x0, y0, bw, bh = cv2.boundingRect(mask)
    if bh < 6 or bw < 5 or not 0.035 < mask.sum() / (bw * bh) < 0.84:
        return None
    if bw > 36 * bh or bh > 2.4 * bw:
        return None
    # Suppress isolated underscores, rule corners, paper texture and large dark patches.
    occupied = mask.sum(1) > 1
    if occupied.sum() < max(4, 0.33 * bh) or np.count_nonzero(mask.sum(0) > 1) < max(
        3, 0.12 * bw
    ):
        return None
    return bh


def _grid_items(tables, lines, gray, k, excluded, counts):
    """Use cell anchors where possible, while keeping a spanning OCR line intact."""
    h, w = gray.shape
    side = k % 2
    taken = set()
    items = []
    for tb in tables:
        cells = tb.get("cells", [])
        by_col = defaultdict(Counter)
        regions = []
        for c in cells:
            r = _rect(bounds(c["poly"]), w, h)
            if any(_covered(r, q) for q in excluded):
                continue
            hits = [o for o in lines if overlap(o["_rect"], r, side)]
            # A tall or merged cell can intersect lines without matching their height.
            intersect = [o for o in lines if _covered(o["_rect"], r)]
            if any(o["_idx"] in taken for o in intersect):
                continue
            if len(hits) != len(intersect):
                continue
            if len(hits) > 1:
                # One table proposal can span several independent (and already correct)
                # values. Do not concatenate their text or replace them via a single crop.
                grid = (c.get("text") or "").strip()
                combined = "".join(
                    o["text"] for o in sorted(hits, key=lambda o: _axis(o["_rect"], k))
                )
                if grid and norm(grid) != norm(combined):
                    for hit in hits:
                        hit["_grid_conflict"] = True
                continue
            if hits:
                band = _span([o["_rect"] for o in hits])
                if any(
                    band[d] < r[d] - 4 or band[d + 2] > r[d + 2] + 4 for d in (0, 1)
                ):
                    continue
                if _dimensions(band, side)[1] > 1.55 * max(
                    _dimensions(o["_rect"], side)[1] for o in hits
                ):
                    continue
                by_col[c.get("c0")][_kind("".join(o["text"] for o in hits))] += 1
            regions.append((c, r, hits))
        for c, r, hits in regions:
            if any(o["_idx"] in taken for o in hits) or any(
                _covered(o["box"], r) for o in items
            ):
                continue
            grid = (c.get("text") or "").strip()
            if not hits and not grid and not _ink_band(gray, r, k):
                counts["empty_cells"] += 1
                continue
            col = by_col[c.get("c0")].most_common(1)
            hint = col[0][0] if col and col[0][1] >= 2 else None
            if hits:
                # Table cells can be substantially wider than the ink and include unrelated rules.
                r = _safe_pad_rect(
                    _span([o["_rect"] for o in hits]),
                    w,
                    h,
                    k,
                    lines,
                    {o["_idx"] for o in hits},
                )
            item = _item("cell", r, hits, k, grid=grid, hint=hint)
            if item["important"] or item["flagged"]:
                items.append(item)
                taken.update(item["line_ids"])
    return items, taken


def _dense_residual(gray, blocked):
    """Fallback for an empty OCR page. find_residual normally rejects dense foreground."""
    h, w = gray.shape
    scale = min(1.0, 1400 / max(h, w))
    g = cv2.resize(
        gray,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    mask = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14
    )
    for kernel in ((1, 53), (53, 1)):
        rules = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
        mask[cv2.dilate(rules, np.ones((3, 3), np.uint8)) > 0] = 0
    for q in blocked:
        cv2.fillConvexPoly(mask, np.rint(q * scale).astype(np.int32), 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    plausible = (st[:, 4] >= 4) & (st[:, 3] <= 110)
    plausible[0] = False
    if not np.any(plausible):
        return []
    mask = plausible[lab].astype(np.uint8)
    # Separate characters on the same band from neighbouring rows.
    typical = float(np.clip(np.percentile(st[plausible, 3], 75), 9, 40))
    links = max(5, round(0.70 * typical))
    connected = cv2.dilate(mask, np.ones((3, links), np.uint8))
    _, _, st, _ = cv2.connectedComponentsWithStats(connected)
    boxes = []
    for x, y, u, v, pixels in st[1:]:
        if v < 7 or not 0.8 * v <= u <= 38 * v or v > typical * 3.2 or pixels < 28:
            continue
        left, top, xw, yh = cv2.boundingRect(mask[y : y + v, x : x + u])
        if xw < 7 or yh < 6:
            continue
        pad = max(2, round(0.18 * yh))
        rect = [x + left - pad, y + top - pad, x + left + xw + pad, y + top + yh + pad]
        boxes.append((pixels, np.asarray(_quad(rect), np.float32) / scale))
    return [q for _, q in sorted(boxes, key=lambda b: -b[0])[: MAX_FIELDS + 1]]


def _unassigned(gray, result, k, occupied, dropped, counts):
    from checks import find_residual

    h, w = gray.shape
    g = np.ascontiguousarray(np.rot90(gray, k))
    # Paint over all known text, including unselected high-confidence lines, icons and stamps.
    blocked = [o["box"] for o in result["lines"]]
    blocked += [i["box"] for i in result.get("icons", [])]
    # Weak seal proposals can cover perfectly good text, especially on faxed grids.
    blocked += [_quad(i["box"]) for i in result.get("seals", []) if i.get("sure")]
    blocked += [_quad(a) for a in occupied]
    known = [bounds(q) for q in blocked]
    q = np.asarray([rot_pts(a, k, w, h) for a in blocked], np.float32).reshape(-1, 4, 2)
    residual = find_residual(g, q, max_cand=MAX_FIELDS + 1)
    if not len(residual) and len(result["lines"]) < 4:
        residual = _dense_residual(g, q)
    if len(residual) > MAX_FIELDS:
        counts["residual_limit"] += 1
    for source, quads in (("dropped", dropped), ("residual", residual)):
        for quad in quads:
            if source == "residual":
                quad = rot_pts(quad, -k, g.shape[1], g.shape[0])
            box = _rect(bounds(quad), w, h)
            if any(_covered(box, old) for old in known):
                continue
            bw, bh = _dimensions(box, k % 2)
            if bw < max(9, bh * 0.65) or bh < 8 or not _ink_band(gray, box, k):
                continue
            known.append(box)
            yield _item(source, box, [], k)


def select(image, result, page=None, dropped=()):
    """Never infer a complete inventory from detected rows. No risk calibration is used."""
    h, w = image.shape[:2]
    if (w, h) != (result["w"], result["h"]):
        raise ValueError("Page and source dimensions differ")
    k = (
        page["rotation"] // 90
        if page
        else int(bool(result.get("side"))) + 2 * int(bool(result.get("up")))
    )
    lines = [
        dict(o, _idx=i, _rect=_rect(bounds(o["box"]), w, h))
        for i, o in enumerate(result["lines"])
    ]
    # Follow the selected page profile's own warning threshold. Never borrow a field risk
    # calibration from another profile or use the crop rank as a probability.
    profile = result.get("profile")
    if profile in (
        "commercial",
        "commercial_int8",
        "commercial_lite",
        "commercial_lite_int8",
    ):
        import domain

        threshold = domain.load(profile)["check"].get("flag_conf")
        if threshold is not None:
            for line in lines:
                line["_low"] = line.get("conf") is not None and line["conf"] < threshold
    lines = reconcile_lines(lines, bool(k % 2))
    counts = Counter()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if page:
        items, taken = _declared(page, lines, k, gray)
        for item in items:
            if not item["source"]:
                item["weak_ink"] = not _ink_band(gray, item["box"], k)
    else:
        items, taken = [], set()
    # An inventory can be intentionally partial. Keep detecting other high priority lines.
    available = [o for o in lines if o["_idx"] not in taken and not o.get("vert")]
    counts["vertical"] = sum(
        bool(o.get("vert")) and o["_idx"] not in taken for o in lines
    )
    by_line, extras = columns(gray, available, k) if not page else ({}, [])
    if not page:
        anchored = set()
        for box, kind, fragments in beside_labels(gray, available, k):
            group = {o["_idx"] for o in fragments}
            if (
                group & anchored
                or any(
                    _covered(box, o["_rect"]) and o["_idx"] not in group for o in lines
                )
                or any(_covered(box, o["box"]) for o in items)
            ):
                continue
            item = _item("label", box, fragments, k, hint=kind)
            item.update(kind=kind, flagged=True, priority=1, important=True)
            if not fragments:
                x, y, r, b = box
                patch = gray[y:b, x:r]
                if (
                    np.all((patch <= 4) | (patch >= 251))
                    and np.mean(patch <= 4) < 0.045
                ):
                    item["sparse_print"] = True
                    item["safe"] = False
            item["reasons"].insert(
                0,
                "項目名の右で分割・欠けの疑い"
                if fragments
                else "項目名の右に未割当の印字",
            )
            items.append(item)
            anchored.update(group)
        available = [o for o in available if o["_idx"] not in anchored]
    grid, used = _grid_items(
        result.get("tables", []),
        available,
        gray,
        k,
        [o["box"] for o in items] + [o["_rect"] for o in lines if o.get("vert")],
        counts,
    )
    for cell in grid:
        if not cell["line_ids"]:
            matches = [
                (box, kind) for box, kind in extras if _covered(box, cell["box"])
            ]
            if len(matches) == 1:
                proposal, cell["kind"] = matches[0]
                if not any(_covered(proposal, o["_rect"]) for o in lines) and _ink_band(
                    gray, proposal, k
                ):
                    cell["box"] = proposal
                cell["important"] = True
                cell["reasons"].append("列見出しから種別を推定")
    items += grid
    seen = [o["_rect"] for o in lines] + [o["box"] for o in items]
    for box, kind in extras:
        if any(_covered(box, old) for old in seen) or not _ink_band(gray, box, k):
            continue
        items.append(_item("column", box, [], k, hint=kind))
        seen.append(box)
    for o in available:
        if o["_idx"] in used:
            continue
        box = _safe_pad_rect(o["_rect"], w, h, k, lines, {o["_idx"]})
        item = _item("line", box, [o], k)
        if item["important"] or item["flagged"] or o["_idx"] in by_line:
            items.append(item)
        else:
            counts["routine"] += 1
    items.extend(
        _unassigned(
            gray,
            result,
            k,
            [o["box"] for o in items if o["origin"] != "line"],
            dropped,
            counts,
        )
    )
    for item in items:
        if item["origin"] in ("label", "expected") or len(item["line_ids"]) != 1:
            continue
        hint = by_line.get(item["line_ids"][0], {})
        inline = labelled_value(gray, item["box"], item["source"], k)
        if inline is not None:
            item["flagged"] = True
            item["priority"] = 1
            if inline:
                item["pieces"] = inline
                item["reasons"].insert(0, "同じ行の項目名と値を分けて再読")
            else:
                item["safe"] = False
                item["reasons"].insert(0, "項目名と値の境目を要確認")
        elif hint.get("spanning"):
            parts = hint.get("pieces")
            item["flagged"] = True
            item["priority"] = 1
            if parts:
                item["pieces"] = parts
                item["reasons"].insert(0, f"結合した行を {len(parts)} 欄に分けて再読")
            else:
                item["safe"] = False
                item["reasons"].insert(0, "複数列にまたがる可能性")
        elif (
            hint.get("hint")
            and not re.search(r"[円年月日¥￥]", item["source"])
            and (
                item["kind"] != "jp_line"
                or sum(c.isdigit() for c in item["source"]) >= 0.5 * len(item["source"])
            )
        ):
            item["kind"] = hint["hint"]
            item["typed_column"] = True
            item["important"] = True
            item["reasons"].append("列見出しから種別を推定")
        if (
            item["kind"] == "amount"
            and not item.get("pieces")
            and not norm(item["source"]).startswith(("-", "+"))
        ):
            expanded = leading_mark(gray, item["box"], k)
            if expanded is not None and not any(
                o["_idx"] not in item["line_ids"] and _covered(expanded, o["_rect"])
                for o in lines
            ):
                item["box"] = expanded
                item.update(flagged=True, priority=1, detached_mark=True)
                item["reasons"].insert(0, "金額の左に離れた印字。符号を要確認")
    # Reserve the available crops for printed values and conflicts before isolated debris.
    for item in items:
        if item["origin"] in ("residual", "dropped"):
            item["priority"] = 4
    items.sort(key=lambda o: (o["priority"], o["confidence"] or 0))
    selected = []
    budget = MAX_PIXELS
    slots_left = MAX_FIELDS
    for item in items:
        bw, bh = _dimensions(item["box"], k % 2)
        if min(bw, bh) < 4 or bw * bh > MAX_CROP_AREA:
            counts["size"] += 1
        elif item["origin"] != "expected" and (
            slots_left < len(item.get("pieces") or [item]) or bw * bh > budget
        ):
            counts["limit"] += 1
        else:
            budget -= bw * bh
            slots_left -= len(item.get("pieces") or [item])
            selected.append(item)
    return selected, k * 90, dict(+counts)
