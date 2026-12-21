"""Geometric column hints for borderless ledgers. Never treated as an expected inventory."""

import re
from statistics import median

import cv2
import numpy as np

from field_audit.evidence import norm


def turn(box, w, h, k):
    """CCW rotation of pixel edges, not the indices of pixel centers."""
    for _ in range(k % 4):
        left, top, right, bottom = box
        box = [top, w - right, bottom, w - left]
        w, h = h, w
    return box


def heading(text):
    t = norm(text)
    if not t or len(t) > 14 or re.search(r"\d", t):
        return None
    if re.search(
        r"金額|単価|額$|手数料|代金|消費税|残高|合計|小計|入金$|出金$|支払額|料金|価格",
        t,
    ):
        return "amount"
    if re.search(r"日付|年月日|日$|納期|期限|日程", t):
        return "date"
    if re.search(r"口座|店番|銀行番号", t):
        return "account"
    if re.search(r"番号|伝票|管理No|品番|コード|No\.?$|ID$|型番", t, re.I):
        return "id"
    if re.search(
        r"摘要|内容|備考|品名|商品|作業名|支払先|取引先|名称|名義|氏名|区分|品目|勘定科目|部署",
        t,
    ):
        return "jp_line"
    return None


def _bands(lines):
    result = []
    for item in sorted(lines, key=lambda x: x["y"]):
        if not result or abs(result[-1][0]["y"] - item["y"]) > 0.55 * min(
            item["height"], result[-1][0]["height"]
        ):
            result.append([])
        result[-1].append(item)
    return [sorted(row, key=lambda x: x["box"][0]) for row in result]


def _centers(entry):
    x, y, r, b = entry
    return (x + r) / 2, (y + b) / 2


def _pieces(image, box, cols):
    """A potential column boundary must also be a clear vertical gap in this text band."""
    x, y, r, b = box
    if len(cols) < 2 or len(cols) > 6 or b - y < 8:
        return []
    v = image[y:b, x:r]
    # Local energy avoids turning an illumination ramp into a mark.
    background = cv2.dilate(v, np.ones((9, 9), np.uint8))
    delta = cv2.subtract(background, v)
    # A caption can be dark with very faint printing to its right. Use the contrast on
    # each side of the proposed boundary so the label cannot mask the entire value.
    if len(cols) == 2 and cols[0].get("label"):
        cut = max(1, min(v.shape[1] - 1, cols[0]["right"] - x))
        blurred = cv2.GaussianBlur(delta, (3, 3), 0.58)
        ink = np.zeros(v.shape, bool)
        for region in (slice(0, cut), slice(cut, None)):
            part = blurred[:, region]
            ink[:, region] = part > max(
                12, min(37, float(np.percentile(part, 98)) * 0.27)
            )
    else:
        ink = delta > max(12, float(delta.max()) * 0.24)
    ink[ink.mean(axis=1) > 0.78] = False
    px = ink.sum(axis=0)
    on = np.flatnonzero(px)
    if len(on) < 8:
        return []
    breaks = np.flatnonzero(np.diff(on) >= max(5, round(0.28 * (b - y))))
    gaps = [(int(on[i]) + 1, int(on[i + 1])) for i in breaks]
    cuts = [0]
    for col in cols[:-1]:
        target = col["right"] - x
        max_d = 0.26 * (col["right"] - col["left"])
        choices = [
            (abs((a + b) / 2 - target), a, b)
            for a, b in gaps
            if a > cuts[-1] + 0.65 * v.shape[0] and abs((a + b) / 2 - target) < max_d
        ]
        if not choices:
            return []
        _, left, right = min(choices)
        cuts.append((left + right) // 2)
    cuts.append(r - x)
    result = []
    for a, z, col in zip(cuts, cuts[1:], cols):
        left, _, width, height = cv2.boundingRect(ink[:, a:z].astype(np.uint8))
        if width < 0.65 * (b - y) or height < 0.25 * (b - y):
            return []
        bounds = [x + max(a, a + left - 3), y, x + min(z, a + left + width + 3), b]
        result.append(dict(box=bounds, kind=col["kind"] or "jp_line"))
    return result


def labelled_value(gray, box, text, k):
    """Check for a Japanese label and a value fused into one detection.

    The string is only a clue to the field type and approximate split. A real
    inter-word space in the original raster is required to propose two crops.
    """
    match = re.fullmatch(
        r"([一-龯ぁ-ゖァ-ヺー々]{2,14})[:：]?([A-Z0-9+./,()%\-□■?]{4,25})", norm(text)
    )
    if not match:
        return None
    label, value = match.groups()
    kind = heading(label)
    if (
        kind not in ("date", "account", "id", "amount")
        or sum(c.isdigit() for c in value) < 3
    ):
        return None
    h, w = gray.shape
    upright = turn(box, w, h, k)
    x, _, r, _ = upright
    boundary = x + round((r - x) * len(label) / (len(label) + 0.56 * len(value)))
    image = np.rot90(gray, k)
    parts = _pieces(
        image,
        upright,
        [
            dict(kind="jp_line", left=x, right=boundary, label=True),
            dict(kind=kind, left=boundary, right=r),
        ],
    )
    for part in parts:
        part["box"] = turn(part["box"], image.shape[1], image.shape[0], -k)
    return parts


def columns(gray, lines, k):
    """Look for at least two independent headings, aligned rows and supporting foreground."""
    h, w = gray.shape
    image = np.rot90(gray, k)
    height, width = image.shape
    candidates = []
    for o in lines:
        rect = turn(o["_rect"], w, h, k)
        x, y = _centers(rect)
        candidates.append(
            dict(
                idx=o["_idx"],
                box=rect,
                x=x,
                y=y,
                height=rect[3] - rect[1],
                text=o["text"],
            )
        )
    layout = None
    extra = []
    by_line = {}
    for row in _bands(candidates):
        named = [heading(o["text"]) for o in row]
        y = median(o["y"] for o in row)
        th = median(o["height"] for o in row)
        if (
            len(row) <= 32
            and sum(bool(s) for s in named) >= 2
            and sum(bool(s) for s in named) >= 0.5 * len(row)
        ):
            centers = [o["x"] for o in row]
            if min(np.diff(centers)) < 1.5 * th:
                layout = None
                continue
            edges = [max(0, round(centers[0] - 0.5 * (centers[1] - centers[0])))]
            edges.extend(
                round((lft + rgt) / 2) for lft, rgt in zip(centers, centers[1:])
            )
            edges.append(
                min(width, round(centers[-1] + 0.5 * (centers[-1] - centers[-2])))
            )
            layout = [
                dict(left=a, right=b, kind=t)
                for a, b, t in zip(edges, edges[1:], named)
            ]
            last = y
            continue
        if not layout or th < 6:
            continue
        if y - last > 4.0 * th:
            layout = None
            continue
        if len(row) < 2:
            continue
        mapped = []
        for o in row:
            left, _, right, _ = o["box"]
            hits = [
                i
                for i, col in enumerate(layout)
                if min(right, col["right"]) - max(left, col["left"])
                > 0.28 * min(right - left, col["right"] - col["left"])
            ]
            mapped.append(hits)
        if len({i for hits in mapped for i in hits}) < 2:
            continue
        last = y
        occupied = set()
        for o, hits in zip(row, mapped):
            occupied.update(hits)
            if len(hits) == 1:
                kind = layout[hits[0]]["kind"]
                if kind and kind != "jp_line":
                    by_line[o["idx"]] = dict(hint=kind)
            elif hits:
                parts = _pieces(image, o["box"], [layout[i] for i in hits])
                for p in parts:
                    p["box"] = turn(p["box"], width, height, -k)
                by_line[o["idx"]] = dict(pieces=parts, spanning=True)
        for i, col in enumerate(layout):
            if i in occupied or not col["kind"] or col["kind"] == "jp_line":
                continue
            rect = [
                col["left"] + 2,
                max(0, round(y - 0.70 * th)),
                col["right"] - 2,
                min(height, round(y + 0.70 * th)),
            ]
            if rect[2] - rect[0] > 6:
                extra.append((turn(rect, width, height, -k), col["kind"]))
    return by_line, extra


def _value_patch(gray, x, end, cy, height):
    """Isolate one horizontal cluster after a caption, rejecting rules and scattered noise."""
    top = max(0, round(cy - 0.81 * height))
    bottom = min(gray.shape[0], round(cy + 0.81 * height))
    if bottom - top < 9 or end - x < 1.35 * height:
        return None
    view = gray[top:bottom, x:end]
    smooth = cv2.GaussianBlur(view, (3, 3), 0.65)
    ink = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
    mask = (ink > max(9, min(31, float(np.percentile(ink, 99.5)) * 0.27))).astype(
        np.uint8
    )
    for kernel in (
        (1, max(30, round(2.9 * height))),
        (max(9, round(height * 1.27)), 1),
    ):
        ruled = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
        mask[cv2.dilate(ruled, np.ones((3, 3), np.uint8)) > 0] = 0
    _, labels, st, _ = cv2.connectedComponentsWithStats(mask)
    keep = (st[:, 4] >= 4) & (st[:, 3] < height * 1.23)
    keep[0] = False
    mask = keep[labels].astype(np.uint8)
    xx, yy, w, h = cv2.boundingRect(mask)
    if h < max(6, 0.24 * height) or h > 1.35 * height or w < 1.35 * h or w > 23 * h:
        return None
    if (
        abs((top + yy + h / 2) - cy) > 0.48 * height
        or not 0.038 < mask.sum() / (w * h) < 0.73
    ):
        return None
    on = np.flatnonzero(mask.sum(0))
    if len(on) < 9 or np.max(np.diff(on)) > max(0.85 * height, 0.9 * h):
        return None
    pad = max(3, round(h * 0.19))
    return [
        max(x, x + xx - pad),
        max(top, top + yy - pad),
        min(end, x + xx + w + pad),
        min(bottom, top + yy + h + pad),
    ]


def beside_labels(gray, lines, k):
    """Infer an adjacent value from label position plus ink. Never create a value from a label alone."""
    w, h = gray.shape[1], gray.shape[0]
    image = np.rot90(gray, k)
    height, width = image.shape
    enabled = {"amount", "date", "id", "account"}
    boxes = [turn(o["_rect"], w, h, k) for o in lines]
    kinds = [heading(o["text"]) for o in lines]
    for p, (box, kind) in enumerate(zip(boxes, kinds)):
        if kind not in enabled:
            continue
        left, t, r, b = box
        th = b - t
        if th < 10 or r - left < 0.70 * th or r >= width - 10:
            continue
        cy = (t + b) / 2
        following = sorted(
            (a[0], i)
            for i, a in enumerate(boxes)
            if i != p and a[0] > r - 3 and abs((a[1] + a[3]) / 2 - cy) < 0.58 * th
        )
        # A complete neighbouring reading is handled directly. Look only for absent
        # or fragmented readings. An adjacent caption delimits the search area.
        end = min(width, r + round(19 * th))
        fragments = []
        for start, i in following:
            if start >= end:
                break
            a = boxes[i]
            text = norm(lines[i]["text"])
            if kinds[i] or len(text) > 3 or a[2] - a[0] > 2.3 * th:
                end = start - 3
                break
            fragments.append(i)
        if len(fragments) > 4:
            continue
        patch = _value_patch(image, r + 3, end, cy, th)
        if not patch:
            continue
        x, y, u, v = patch
        if fragments:
            if any(
                boxes[i][0] < x - 5
                or boxes[i][2] > u + 5
                or boxes[i][1] < y - 6
                or boxes[i][3] > v + 6
                for i in fragments
            ):
                continue
            if (
                len(fragments) == 1
                and u - x < (boxes[fragments[0]][2] - boxes[fragments[0]][0]) * 1.6
            ):
                continue
            # Preserve the entire detected extent in the source preview.
            x = min([x] + [boxes[i][0] for i in fragments])
            y = min([y] + [boxes[i][1] for i in fragments])
            u = max([u] + [boxes[i][2] for i in fragments])
            v = max([v] + [boxes[i][3] for i in fragments])
        yield turn([x, y, u, v], width, height, -k), kind, [lines[i] for i in fragments]


def leading_mark(gray, box, k):
    """Probe the small margin left of an amount. Only return coordinates, never a sign."""
    h, w = gray.shape
    x, y, r, b = turn(box, w, h, k)
    th = b - y
    if th < 10 or x < 4:
        return None
    left = max(0, x - round(1.14 * th))
    image = np.rot90(gray, k)
    strip = image[y:b, left : x + 2]
    med = float(np.median(strip))
    val_strip = image[y:b, x : min(image.shape[1], r)]
    val_peak = (
        float(max(0.0, np.median(val_strip) - np.percentile(val_strip, 2)))
        if val_strip.size
        else 0.0
    )
    thr = max(15.0, min(38.0, 0.32 * val_peak)) if val_peak > 0 else 38.0
    # A possible detached minus is a short isolated horizontal component near the midline.
    mask = (strip.astype(np.float32) < med - thr).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(mask)
    marks = [
        int(u)  # The field reader and JSON require native integer coordinates.
        for u, v, bw, bh, n in st[1:]
        if 0.14 * th <= bw <= 0.81 * th
        and bh <= 0.24 * th
        and bw >= 2 * bh
        and 0.32 * th <= v + bh / 2 <= 0.71 * th
        and n >= 0.6 * bw * bh
        and u > 0
        and left + u < x - 1
        and x - (left + u + bw) < 0.60 * th
    ]
    if len(marks) != 1:
        return None
    return turn(
        [max(0, left + marks[0] - 2), y, r, b], image.shape[1], image.shape[0], -k
    )
