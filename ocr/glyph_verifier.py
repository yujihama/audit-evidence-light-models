"""Shared preprocessing for isolated, evenly spaced printed text."""

import cv2
import numpy as np
import glyph_shapes


def resize(a, w, h):
    def axis(n, m):
        f = (np.arange(m) + 0.5) * (n / m) - 0.5
        base = np.floor(f).astype(int)
        return base.clip(0, n - 1), (base + 1).clip(0, n - 1), (f - base).astype(np.float32)

    x, u, fx = axis(a.shape[1], w)
    y, v, fy = axis(a.shape[0], h)
    tmp = a[:, x] * (1 - fx) + a[:, u] * fx
    return (tmp[y] * (1 - fy[:, None]) + tmp[v] * fy[:, None] + 0.5).astype(np.uint8)


def isolated_rows(rgb):
    """Use projection only if *all* foreground forms separated, monochrome rows."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 48:
        return None
    a = rgb[:, :, 1]
    if not np.array_equal(a, rgb[:, :, 0]) or not np.array_equal(a, rgb[:, :, 2]):
        return None
    ink = a < 180
    rows = np.flatnonzero(ink.any(1))
    if not rows.size:
        return None
    boxes = []
    for band in np.split(rows, np.flatnonzero(np.diff(rows) > 4) + 1):
        top, bottom = int(band[0]), int(band[-1]) + 1
        h = bottom - top
        if h < 18 or (boxes and top - boxes[-1][2][1] < h // 2):
            return None
        cols = np.flatnonzero(ink[top:bottom].any(0))
        left, right = int(cols[0]), int(cols[-1]) + 1
        if (
            not 3 * h <= right - left <= 16 * h
            or min(top, left, a.shape[0] - bottom, a.shape[1] - right) < 2
        ):
            return None
        if np.diff(cols).max() > h or a[top:bottom, left:right].min() > 100:
            return None
        boxes.append([[left, top], [right, top], [right, bottom], [left, bottom]])
    return np.asarray(boxes, np.float32)


def clean_line(rgb, q):
    if rgb is None or rgb.ndim != 3:
        return None
    x, y = np.rint(q).astype(int).T
    if abs(y[1] - y[0]) > 2 or abs(y[2] - y[3]) > 2:
        return None
    h, w = max(y) - min(y), max(x) - min(x)
    if h < 18 or w < 3 * h or w > 16 * h:
        return None
    pad = h // 6
    patch = rgb[max(0, min(y) - pad) : max(y) + pad, max(0, min(x) - pad) : max(x) + pad]
    if not patch.size:
        return None
    a = patch[:, :, 1]
    ys, xs = np.nonzero(a < 180)
    if not len(xs):
        return None
    left, right, top, bottom = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if (
        min(left, top, a.shape[0] - bottom, a.shape[1] - right) < 1
        or bottom - top < 18
        or right - left < 3 * (bottom - top)
    ):
        return None
    if not (np.array_equal(a, patch[:, :, 0]) and np.array_equal(a, patch[:, :, 2])):
        return None
    if a[0].min() < 235 or a[-1].min() < 235 or a.min() > 100 or right - left > 16 * (bottom - top):
        return None
    line = resize(
        a[top:bottom, left:right], ((right - left) * 24 + (bottom - top) // 2) // (bottom - top), 24
    )
    return cv2.copyMakeBorder(line, 4, 4, 16, 16, cv2.BORDER_CONSTANT, value=255)


def split(crop, n):
    ink = crop < 180
    cols = ink.any(0)
    xs = np.flatnonzero(cols)
    if not len(xs):
        return
    start = int(xs[0])
    width = int(xs[-1]) + 1 - start

    # Look for regular whitespace boundaries even when CTC skipped a glyph.
    def cuts(k):
        bounds = [start]
        cost = 0
        for j in range(1, k):
            x = start + (width * j + k // 2) // k
            d = next((d for d in (0, -1, 1, -2, 2, -3, 3, -4, 4) if not cols[x + d]), None)
            if d is None:
                return
            bounds.append(x + d)
            cost += abs(d)
        return cost, bounds + [start + width]

    options = []
    for k in range(max(4, n - 1), n + 2):
        if 19 * k <= width <= 32 * k:
            result = cuts(k)
            if result:
                cost, bounds = result
                options.append((cost * 2 + abs(n - k) * 3 + abs(width - 26 * k) // 4, bounds))
    if not options:
        return
    _, bounds = min(options)
    tiles = []
    for left, right in zip(bounds, bounds[1:]):
        yy, xx = np.nonzero(ink[:, left:right])
        if not len(xx):
            return
        a = crop[yy.min() : yy.max() + 1, left + xx.min() : left + xx.max() + 1]
        h, w = a.shape
        d = max(h, w)
        h, w = [max(1, (v * 22 + d // 2) // d) for v in (h, w)]
        y, x = (24 - h) // 2, (24 - w) // 2
        tile = np.zeros((24, 24), np.uint8)
        tile[y : y + h, x : x + w] = 255 - resize(a, w, h)
        tiles.append(tile)
    return tiles


def verify(session, chars, text, probs, crop, fallback, rescue_only=False):
    n = len(text)
    if not 3 <= n <= 16 or sum("一" <= c <= "鿿" for c in text) < (2 if rescue_only else 3):
        return fallback
    if rescue_only and (n < 5 or text.count("□") != 1 or "□" not in text[1:-1]):
        return fallback
    batch = split(crop, n)
    if batch is None:
        return fallback
    z = session.run(None, {"image": np.stack(batch)[:, None].astype(np.float32) / 255})[0]
    peaks = z.argmax(1)
    ps = 1 / np.exp(z - z.max(1, keepdims=True)).sum(1)
    decoded = "".join(chars[k - 1] if k else "□" for k in peaks)
    m = len(decoded)
    if rescue_only:
        # Never introduce a new unknown on a noisy crop. Restore a single slot
        # only if both the image reference and the classifier support it.
        i = text.index("□")
        if n == m and decoded[i] != "□" and ps[i] >= 0.75:
            anchors = sum(a == b and p > 0.8 for a, b, p in zip(text, decoded, ps))
            sig = glyph_shapes.signature(255 - batch[i])
            if (
                anchors >= max(3, (n + 1) // 2)
                and sig is not None
                and glyph_shapes.similarity(decoded[i], sig) >= 0.83
            ):
                return text[:i] + decoded[i] + text[i + 1 :]
        return fallback
    if n != m:
        # Reconcile an insertion or a split only with matching context.
        if sum(p > 0.90 for p in ps) < m - 1:
            return fallback
        for i in range(1, m - 1):
            if text[:i] == decoded[:i] and text[i + 1 + n - m :] == decoded[i + 1 :]:
                c = decoded[i] if ps[i] >= 0.85 else "□"
                return decoded[:i] + c + decoded[i + 1 :]
        return fallback
    if sum(a == b and p > 0.8 for a, b, p in zip(text, decoded, ps)) < max(2, n - 2):
        return fallback
    out = list(fallback)
    for i in range(1, n - 1):
        c, p = decoded[i], ps[i]
        # A second, independent match on the same tile can confirm a graphic
        # even when the neural classifier also assigns mass to a similar mark.
        if c in "△▲●○◎◆☆★×→" and p >= 0.55:
            sig = glyph_shapes.signature(255 - batch[i])
            if sig is not None and glyph_shapes.similarity(c, sig) >= 0.75:
                out[i] = c
                continue
        if c == "□" and p >= 0.95:
            out[i] = "□"
        elif c != "□" and (p >= 0.995 or (p >= 0.75 and c == text[i])):
            out[i] = c
        elif c != text[i] and c != "□" and p < 0.90 and row_gap(z[i]) < 3 and probs[i] < 0.98:
            out[i] = "□"
    return "".join(out)


def row_gap(row):
    return row.max() - row[0]
