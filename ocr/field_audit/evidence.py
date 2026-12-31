"""Primary CTC evidence and geometric arbitration shared by the demo and the ledger."""

import unicodedata


def ctc_trace(raw, chars, topk, second):
    """Keep the pre-arbitration peaks. u is a fractional position on the line, not a glyph box."""
    ids, prob = raw
    peaks, text = [], []
    start = 0
    while start < len(ids):
        end = start + 1
        while end < len(ids) and ids[end] == ids[start]:
            end += 1
        if ids[start]:
            i = start + int(prob[start:end].argmax())
            alt = gap = None
            if topk and len(peaks) < len(topk):
                cand, lp, _ = topk[len(peaks)]
                if len(cand) >= 2 and len(lp) >= 2:
                    alt, gap = chars[cand[1] - 1], float(lp[0] - lp[1])
            text.append(chars[int(ids[start]) - 1])
            peaks.append(dict(u=(i + 0.5) / len(ids), p=float(prob[i]), alt=alt, gap=gap))
        start = end
    return dict(text="".join(text), second=second, peaks=peaks)


def norm(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def bounds(quad):
    xs, ys = zip(*quad)
    return min(xs), min(ys), max(xs), max(ys)


def overlap(a, b, side=False):
    """One text band, strong containment along the reading axis. Never match by value alone."""
    left, t, r, d = a
    x, y, xx, yy = b
    if side:
        left, t, r, d = t, left, d, r
        x, y, xx, yy = y, x, yy, xx
    w, h = min(r - left, xx - x), min(d - t, yy - y)
    if w <= 0 or h <= 0 or max(d - t, yy - y) > 2 * h:
        return False
    return min(r, xx) - max(left, x) >= 0.73 * w and min(d, yy) - max(t, y) >= 0.65 * h


def reconcile_lines(lines, side=False):
    """Keep each spatial detection once. Archive competing table crops with their evidence.

    Table recovery frequently re-reads just a fraction of a perfectly good normal line.
    A table reading covering several normal fragments remains a *single* alternate.
    Do not treat a disputed crop as an additional line or silently rewrite the grid.
    """
    if not any(o.get("src") == "tab" for o in lines):
        return lines
    boxes = [bounds(o["box"]) for o in lines]
    normal = [i for i, o in enumerate(lines) if o.get("src") != "tab"]
    remove = set()
    out = list(lines)
    for k, tab in enumerate(lines):
        if tab.get("src") != "tab":
            continue
        matches = [i for i in normal if overlap(boxes[i], boxes[k], side)]
        if not matches:
            continue
        matches.sort(key=lambda i: boxes[i][int(side)])
        remove.add(k)
        a = "".join(norm(lines[i]["text"]) for i in matches)
        b = norm(tab["text"])
        for j, i in enumerate(matches):
            old = out[i]
            updated = dict(old, check=bool(old.get("check") or a != b or tab.get("check")))
            updated.setdefault("check_before_merge", old.get("check", False))
            if j == 0:
                updated["alternatives"] = [*old.get("alternatives", []), tab]
            out[i] = updated
    return [o for i, o in enumerate(out) if i not in remove]
