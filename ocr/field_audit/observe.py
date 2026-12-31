"""Join predictions to a page definition, then inspect original pixels, even for zero hits."""

from collections import defaultdict

import cv2
import numpy as np

from .evidence import bounds, norm, reconcile_lines
from .vision import prepare

KINDS = {"amount", "account", "id", "code", "date", "number"}
UNKNOWN = {"□", "■", "\ufffd"}


def xy_peaks(line, rotation=0):
    """Interpolate raw primary CTC peaks on the remapped quad. Coordinates are estimates."""
    points = line["box"]
    # The detector canonicalises quads in *page* order. Rotated table crops can
    # already be in reading order. Find the leading edge by direction, not index.
    axis, sign = (rotation // 90) % 2, -1 if rotation >= 180 else 1
    start = max(range(4), key=lambda i: sign * (points[(i + 1) % 4][axis] - points[i][axis]))
    a, b, c, d = (points[(start + j) % 4] for j in range(4))
    trace = line.get("ctc") or {}
    for peak in trace.get("peaks", ()):
        u = peak["u"]
        yield [round(((a[j] + d[j]) * (1 - u) + (b[j] + c[j]) * u) / 2, 2) for j in range(2)]


def valid_box(box, w, h):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(n) is int for n in box)
        and 0 <= box[0] < box[2] <= w
        and 0 <= box[1] < box[3] <= h
    )


def slots(line, fields):
    left, t, r, b = bounds(line["box"])
    cx, cy = (left + r) / 2, (t + b) / 2
    inside, cross = [], []
    for f in fields:
        x, y, xx, yy = f["box"]
        if x <= cx < xx and y <= cy < yy:
            inside.append(f["id"])
        hit = max(0.0, min(r, xx) - max(left, x)) * max(0.0, min(b, yy) - max(t, y))
        if hit > 0.22 * max(1.0, min((r - left) * (b - t), (xx - x) * (yy - y))):
            cross.append(f["id"])
    return inside, cross


def original_fields(lines, fields, rotation):
    """Independently assign archived lines to fields (an alternate may span several)."""
    mapped = defaultdict(list)
    for line in lines:
        for old in [line, *line.get("alternatives", [])]:
            inside, _ = slots(old, fields)
            if len(inside) == 1:
                mapped[inside[0]].append(old)
    return {
        key: (
            "".join(hit["text"] for hit in sorted(hits, key=lambda hit: _order(hit, rotation))),
            any(hit.get("check_before_merge", hit.get("check", False)) for hit in hits),
        )
        for key, hits in mapped.items()
    }


def attach_grid(observations, tables):
    """Associate one cell spatially. A grid string can flag a conflict but cannot fill a field."""
    for f in observations:
        f["grid_cells"] = []
    for ti, tb in enumerate(tables):
        for c in tb["cells"]:
            left, t, r, b = bounds(c["poly"])
            for f in observations:
                if f.get("error"):
                    continue
                x, y, xx, yy = f["box"]
                common = max(0, min(xx, r) - max(x, left)) * max(0, min(yy, b) - max(y, t))
                if common >= 0.60 * max((xx - x) * (yy - y), (r - left) * (b - t)):
                    f["grid_cells"].append(dict(table=ti, **c))
    for f in observations:
        f["grid_conflict"] = any(
            norm(c["text"]) and norm(c["text"]) != norm(f["source_text"]) for c in f["grid_cells"]
        )


def residual(mask, hits, box, rotation):
    """Uncovered ink outside boxes, and ink *inside* boxes far from any primary CTC peak."""
    total = int(mask.sum())
    if not total:
        return {}
    raw = np.ascontiguousarray(np.rot90(mask, -(rotation // 90))) if rotation else mask
    covered = np.zeros_like(raw)
    peaks = []
    for line in hits:
        corners = np.rint(np.asarray(line["box"]) - box[:2]).astype(np.int32)
        cv2.fillConvexPoly(covered, corners, 1)
        peaks.extend(xy_peaks(line, rotation))
    uncovered = raw & (1 - covered)
    yy, xx = np.where(uncovered)
    data = dict(uncovered=int(xx.size), outside_ratio=round(xx.size / total, 5))
    if xx.size:
        data["outside_box"] = [
            int(xx.min()) + box[0],
            int(yy.min()) + box[1],
            int(xx.max()) + 1 + box[0],
            int(yy.max()) + 1 + box[1],
        ]
    if peaks:
        a = int(rotation in (90, 270))
        col = np.zeros(raw.shape[1 - a], np.uint8)
        coords = np.rint(np.asarray(peaks)[:, a] - box[a]).astype(int)
        col[np.clip(coords, 0, len(col) - 1)] = 1
        # This is a coverage test only. A connected component is not a character.
        _, _, w, h = cv2.boundingRect(mask)
        radius = max(2, round(max(0.81 * h, 1.08 * w / len(peaks))))
        support = cv2.dilate(col[None], np.ones((1, 2 * radius + 1), np.uint8))[0]
        counts = (covered & raw).sum(axis=a)
        data["internal_ratio"] = round(float(counts[support == 0].sum()) / total, 5)
    return data


def _order(line, rot):
    x, y, r, b = bounds(line["box"])
    return ((x + r), (y + b), -(x + r), -(y + b))[rot // 90]


def isolated_neighbor(obs):
    """A foreign box intersecting only empty margins cannot account for this field's ink.

    Never use this exception for a spanning box assigned to this field, an
    unassigned box, or ambiguous membership. Retain every intersecting box.
    """
    if not obs["crossing"] or not obs["source_text"] or obs["image"]["edge"]:
        return False
    x, y, r, b = obs["box"]
    ix, iy, width, height = obs["image"]["ink_box"]
    if not width or not height:
        return False
    left, top, right, bottom = (
        (x + ix, y + iy, x + ix + width, y + iy + height),
        (r - iy - height, y + ix, r - iy, y + ix + width),
        (r - ix - width, b - iy - height, r - ix, b - iy),
        (x + iy, b - ix - width, x + iy + height, b - ix),
    )[obs["rotation"] // 90]
    pad = max(3, height * 0.35)
    for hit in obs["crossing_boxes"]:
        if len(hit["assigned"]) != 1 or obs["id"] in hit["assigned"]:
            return False
        u, v, s, t = hit["bounds"]
        if u < right + pad and s > left - pad and v < bottom + pad and t > top - pad:
            return False
    return bool(obs["crossing_boxes"])


def density_residual(mask, obs):
    """Check the full original ink strip against independently estimated glyph centres."""
    first = obs["readings"][0]
    if not first["centers"] or not mask.any():
        return 1.0
    x, y, r, b = obs["box"]
    rot = obs["rotation"] // 90
    centers = np.asarray([(cx - x, cy - y, r - cx, b - cy)[rot] for cx, cy in first["centers"]])
    xs = np.flatnonzero(mask.any(0))
    distance = np.min(abs(xs[:, None] + 0.5 - centers[None]), axis=1)
    # A separate small mark beyond the preceding glyph should remain unexplained.
    radius = max(2.0, obs["image"]["band_height"] * 0.58)
    return round(float(mask[:, xs[distance > radius]].sum()) / int(mask.sum()), 5)


def rule_mask(page_dark, box):
    """Mask edge lines observed beyond the ROI, including interrupted fax grid lines."""
    x, y, r, b = box
    mask = np.zeros((b - y, r - x), bool)
    for dark, dst, a, end, top, bottom in ((page_dark, mask, x, r, y, b), (page_dark.T, mask.T, y, b, x, r)):
        outside_n = dark.shape[0] - (bottom - top)
        if outside_n < 24:
            continue
        for offset, step in [(a, 1), (end - 1, -1)]:
            edge = [offset + step * k for k in range(min(3, end - a))]
            # A faint stroke running right into the printed body might be part of
            # a glyph. Preserve it unless we can separate the edge from the content.
            stop = offset + step * 3
            if not a <= stop < end or dark[top:bottom, stop].mean() > 0.12:
                continue
            outside = np.concatenate((dark[:top, edge], dark[bottom:, edge]), axis=0).any(1)
            if outside.mean() >= 0.006 and sum(block.any() for block in np.array_split(outside, 5)) >= 3:
                dst[:, [j - a for j in edge]] = True
    return mask


def _metadata(spec, hits, rotation, conflict):
    hits.sort(key=lambda o: _order(o, rotation))
    raw = []
    for line in hits:
        raw.extend([line, *line.get("alternatives", [])])
    raw.sort(key=lambda o: _order(o, rotation))
    text = "".join(line["text"] for line in hits)
    trace = [(hit.get("ctc") or {}) for hit in hits]
    primary = [p for c in trace for p in c.get("peaks", [])]
    second = [c.get("second") for c in trace]
    # Do not count a primary copy or a post-merge result as independent agreement.
    tested = [s == c.get("text") for c, s in zip(trace, second) if s is not None]
    meta = dict(
        id=spec["id"],
        row=spec.get("row"),
        box=spec.get("box"),
        rotation=rotation,
        required=spec.get("required", True),
        kind=spec.get("kind", "text"),
        length=spec.get("length"),
        allowed_chars=spec.get("allowed_chars"),
        source_text=text,
        raw_text="".join(o["text"] for o in raw),
        candidates=[
            {
                **hit,
                "primary_xy": list(xy_peaks(hit, rotation)),
                "alternatives": [
                    {**a, "primary_xy": list(xy_peaks(a, rotation))} for a in hit.get("alternatives", [])
                ],
            }
            for hit in hits
        ],
        source_conflict=any(hit.get("alternatives") or hit.get("reassigned") for hit in hits),
        crossing=bool(conflict),
        original_check=any(hit.get("check", False) for hit in raw),
        before_check=any(hit.get("check_before_merge", hit.get("check", False)) for hit in raw),
        source_unknown=bool(UNKNOWN.intersection(text)) or any(hit.get("has_unknown") for hit in hits),
        second_agree=all(tested)
        if tested and len(tested) == len(hits)
        else (False if False in tested else None),
        conf=min((float(hit["conf"]) for hit in hits), default=0.0),
        min_conf=min((float(hit.get("min_conf") or 0) for hit in hits), default=0.0),
        primary_gap=min((p["gap"] for p in primary if p.get("gap") is not None), default=None),
        readings=[],
    )
    return meta


def retry_needed(obs):
    first = obs["readings"][0]
    return (
        not obs["source_text"]
        or obs["original_check"]
        or obs["source_conflict"]
        or obs["crossing"]
        or obs["source_unknown"]
        or obs["image"]["edge"]
        or norm(obs["source_text"]) != first["text"]
        or first["min_conf"] < 0.95
        or abs(first["count"] - len(first["text"])) > 0.38
        or first["reject"] >= 0.1
        or obs["residual"].get("outside_ratio", 0) > 0.02
        or obs["residual"].get("internal_ratio", 0) > 0.025
    )


def scoped_tables(lines, valid):
    """Restore real table detections anchored to a different expected field.

    The page OCR cannot distinguish a legitimate cell next to a merged line
    from a duplicate. Keep the anchor's alternate too, for evidence only.
    """
    extra = defaultdict(list)
    for line in lines:
        for alt in line.get("alternatives", ()):
            if alt.get("src") != "tab":
                continue
            assigned, overlap = slots(alt, valid)
            if len(assigned) == 1 and set(overlap) <= set(assigned) and norm(alt["text"]):
                extra[assigned[0]].append(alt)
    return extra


def verify_geometry(pending, masks, reader, risk, rotation):
    """Only dispatch crops that passed all non-spatial tests."""
    from .decision import decide
    from .recheck import propose

    jobs = []
    for obs, ink in pending:
        if (
            not obs["crossing"]
            and not obs["source_conflict"]
            and not obs.get("grid_conflict")
            and obs["residual"].get("internal_ratio", 0.0) <= 0.06
        ):
            continue
        if propose(decide(obs, risk)):
            jobs.append((obs, ink))
    batch = [(ink, obs["box"], rotation, mode) for obs, ink in jobs for mode in ("original", "padded")]
    if not jobs:
        return
    results = reader.run(batch)
    if len(results) != len(jobs) * 2:
        raise RuntimeError("Incomplete independent verification")
    for i, (obs, ink) in enumerate(jobs):
        reads = results[2 * i : 2 * i + 2]
        mask = masks[obs["id"]]
        residual_value = density_residual(mask, dict(obs, readings=reads))
        x, y, w, h = obs["image"]["ink_box"]
        margin = max(3, int(h * 0.19))
        gutter = (
            x >= margin
            and mask.shape[1] - (x + w) >= margin
            and not obs["image"]["border_pixels"]
            and not obs["image"]["stamp"]
        )
        obs["verification"] = dict(
            readings=reads, density_ratio=residual_value, clear_gutter=bool(gutter), model=reader.sha256
        )


def observe(image, page, result, reader, *, retry=True, risk=None, retry_filter=retry_needed):
    h, w = image.shape[:2]
    if (w, h) != (page["width"], page["height"]) or (w, h) != (result["w"], result["h"]):
        raise ValueError("Page dimensions differ from template or OCR")
    rotation = page.get("rotation", 0)
    if rotation not in (0, 90, 180, 270):
        raise ValueError("Invalid page rotation")
    fields = page["fields"]
    if len({f["id"] for f in fields}) != len(fields):
        raise ValueError("Duplicate expected field")
    valid = [f for f in fields if valid_box(f.get("box"), w, h)]
    hits, conflicts, unassigned = defaultdict(list), defaultdict(list), []
    lines = reconcile_lines(result["lines"], rotation in (90, 270))
    archived = (
        original_fields(lines, valid, rotation) if any(hit.get("alternatives") for hit in lines) else None
    )
    for line in lines:
        inside, cross = slots(line, valid)
        if len(inside) == 1:
            hits[inside[0]].append(line)
        else:
            unassigned.append(line)
        if len(set(inside + cross)) > 1 or not inside:
            for key in dict.fromkeys(inside + cross):
                conflicts[key].append(dict(assigned=inside, bounds=list(bounds(line["box"]))))
    verifier = getattr(reader, "verifier", None)
    alternatives = scoped_tables(lines, valid) if verifier is not None else {}
    observations, pending, masks, views = [], [], {}, {}
    page_dark = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image) < 200
    for spec in fields:
        key = spec["id"]
        local = alternatives.get(key, [])
        selected = hits[key]
        preserved = []
        if len(local) == 1 and (
            not selected
            or (key in conflicts and all(len(set().union(*slots(hit, valid))) > 1 for hit in selected))
        ):
            preserved = selected
            selected = [dict(local[0], reassigned=True)]
        obs = _metadata(spec, selected, rotation, key in conflicts)
        if local:
            # Unknown symbols on the field’s original hit still require human review.
            obs["source_unknown"] |= any(
                UNKNOWN.intersection(hit["text"]) or hit.get("has_unknown") for hit in preserved
            )
            obs["local_alternatives"] = local
            obs["spanning_sources"] = preserved
        obs["crossing_boxes"] = conflicts.get(key, [])
        if archived is not None:
            obs["raw_text"], obs["before_check"] = archived.get(key, ("", False))
        obs["orientation_mismatch"] = bool(
            lines
            and "side" in result
            and "up" in result
            and rotation != (90 * int(result["side"]) + 180 * int(result["up"]))
        )
        observations.append(obs)
        if not valid_box(spec.get("box"), w, h):
            obs["error"] = "region_unknown"
            continue
        x, y, r, b = spec["box"]
        border = rule_mask(page_dark, spec["box"])
        crop = image[y:b, x:r]
        meta, ink, mask = prepare(crop, rotation, border)
        obs["image"] = meta
        obs["isolated_neighbor"] = isolated_neighbor(obs)
        obs["residual"] = residual(mask, selected, spec["box"], rotation)
        if (
            not meta["blank"]
            and meta["ink_pixels"]
            and spec.get("kind") in KINDS
            and meta["band_height"] >= 4
            and reader is not None
        ):
            pending.append((obs, ink))
            masks[key] = mask
            if getattr(reader, "preprocessing", None):
                from .illumination import compensate

                # Run only the primary recognizer on the derived view. The independent
                # checks for missing ink, blanks, symbols and signs retain the source.
                view = compensate(crop, rotation, border, meta, ink)
                if view is not ink:
                    views[key] = view
                    meta["read_view"] = reader.preprocessing

    def run(jobs):
        if jobs:
            readings = reader.run(
                [(views.get(obs["id"], ink), obs["box"], rotation, mode) for obs, ink, mode in jobs]
            )
            if len(readings) != len(jobs):
                raise RuntimeError("Incomplete visual batch")
            for (obs, _, _), read in zip(jobs, readings):
                obs["readings"].append(read)

    run([(obs, ink, "original") for obs, ink in pending])
    if getattr(reader, "preprocessing", None) and verifier is not None:
        from .scan import check_reprints

        check_reprints(image, pending, reader)
    for obs, _ in pending:
        obs["residual"]["density_ratio"] = density_residual(masks[obs["id"]], obs)
    if getattr(reader, "stroke", None) is not None:
        probes = [(o, ink) for o, ink in pending if o["kind"] == "amount" and o["image"]["binary"]]
        for name, predictor in (
            ("stroke_loss", reader.stroke),
            ("phase_loss", getattr(reader, "phase", None)),
        ):
            if predictor is None:
                continue
            scores = predictor.run([ink for _, ink in probes])
            if len(scores) != len(probes):
                raise RuntimeError("Incomplete stroke quality batch")
            for (obs, _), score in zip(probes, scores):
                obs["image"][name] = round(score, 7)
    if retry:
        run(
            [
                (obs, ink, mode)
                for obs, ink in pending
                if retry_filter(obs)
                for mode in (
                    ("interior", "padded", "binary") if obs["image"]["edge"] else ("padded", "binary")
                )
            ]
        )
    attach_grid(observations, result.get("tables", []))
    if verifier is not None:
        if risk is None:
            raise ValueError("A calibrated policy is required for second inspection")
        pair_guard = getattr(reader, "pair_guard", None)
        if pair_guard is not None:
            pair_guard.run([(obs, views.get(obs["id"], ink)) for obs, ink in pending])
        guard = getattr(reader, "shape_guard", None)
        if guard is not None:
            # A field image is the sole input. The optional scanner-trained detector
            # sees the same lighting compensation as the visual reader.
            correct = getattr(reader, "shape_corrected", False)
            flags = guard.run(
                [
                    (
                        views.get(obs["id"], ink) if correct else ink,
                        obs["box"],
                        rotation,
                        obs["image"]["binary"],
                    )
                    for obs, ink in pending
                ]
            )
            if len(flags) != len(pending):
                raise RuntimeError("Incomplete shape verification")
            for (obs, _), flag in zip(pending, flags):
                obs["shape_check"] = flag
        verify_geometry(pending, masks, verifier, risk, rotation)
    return observations, unassigned
