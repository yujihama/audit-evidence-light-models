"""Read Japanese horizontal line crops on CPU. Both outputs are review suggestions only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .image import MODEL
from .provenance import digest

ORIGINAL = MODEL.with_name("h1_clean")
ADAPTED = MODEL.with_name("line_paper_clean")
LOCK = Path(__file__).with_name("line_review.lock.json")
BASE_FILES = {"chars.txt", "line_head.npz", "line_body.onnx"}
STUDENT_FILES = {*BASE_FILES, "transfer.json"}


def verify(directory=ADAPTED, lock=LOCK):
    spec = json.loads(lock.read_text(encoding="utf8"))
    for name, base, expected in [("parent", ORIGINAL, BASE_FILES), ("student", directory, STUDENT_FILES)]:
        hashes = spec[name]
        if set(hashes) != expected or any(digest(base / f) != h for f, h in hashes.items()):
            raise ValueError("Unrecognised Japanese reader weights")
        if (base / "line_head_delta.json").exists():
            raise ValueError("An additional spelling delta is not permitted")
    data = json.loads((directory / "transfer.json").read_text(encoding="utf8"))
    components = data.get("components", [])
    if components:
        arms = {pair["arm"] for pair in components}
        valid = (
            data["source"] == "average"
            and "paper" in arms
            and arms <= {"mixed", "paper", "uniform"}
            and len(arms) == len(components) >= 2
            and all(m["aligned"] > 0 for m in components)
            and components == spec.get("components")
        )
    else:
        valid = (
            data["source"] in ("paper", "mixed")
            and data["history"][-1]["aligned"] > 0
            and not spec.get("components")
        )
    if (
        data["parent"] != spec["parent"]
        or data["body"] != spec["student"]["line_body.onnx"]
        or any(spec["student"][f] != spec["parent"][f] for f in ("line_head.npz", "chars.txt"))
        or data["input"] != spec["training"]
        or data.get("scans") != spec["scans"]
        or data.get("extra") != spec["extra"]
        or data.get("context") != spec.get("context")
        or any((data.get(k) or {}).get("input") != spec.get(k) for k in ("press", "singles"))
        or (data.get("singles") and not data.get("press"))
        or (data.get("press") and (not data.get("context") or data["source"] != "mixed"))
        or data["fonts"] != digest(MODEL / "fonts.json")
        or not data["distillation"]
        or not valid
    ):
        raise ValueError("Unexpected Japanese training lineage")
    return spec


def prepare_line(image):
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit line crop")
    h, w = image.shape
    scaled = round(32 * w / max(1, h))
    if h < 4 or scaled < 3 or scaled > 4096:
        raise ValueError("Invalid line size")
    return cv2.resize(image, (scaled, 32), interpolation=cv2.INTER_AREA if h >= 32 else cv2.INTER_CUBIC)


RETRY_BELOW = 0.96


def repeat_grid(size, edges):
    """Index repeated pixels only when a nearest-neighbour map reproduces *all* observed changes."""
    full = np.arange(size, dtype=np.int32)
    if not 14 <= size <= 32768 or len(edges) < 7:
        return full
    candidates = np.arange(max(9, (size + 2) // 3, len(edges) + 1), int(0.935 * size) + 1, dtype=np.int32)
    # Eliminate incompatible scales in small blocks, bounding memory even for full pages.
    for start in range(0, len(edges), 16):
        if not len(candidates):
            return full
        at = edges[start : start + 16, None].astype(np.int32)
        before = (at - 1) * candidates // size
        after = at * candidates // size
        candidates = candidates[np.all(before != after, axis=0)]
    return full * candidates[0] // size if len(candidates) else full


def fax_grid(image):
    """Return lossless sample indices for a strictly binary scan, before making any crops."""
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0 or max(image.shape) > 32768:
        return None
    # The common case is a grayscale or colour page. Avoid full-page work in that case.
    for part in (image[::8, ::8], image):
        if np.any((part != 0) & (part != 255)):
            return None
    axes = []
    for a in (image, image.T):
        at = np.flatnonzero(np.any(a[1:] != a[:-1], axis=1)) + 1
        axes.append(repeat_grid(len(a), at))
    return tuple(axes) if any(c[-1] + 1 < len(c) for c in axes) else None


def samples(view, grid, box=None, turn=0, span=None):
    """Keep both ends of the crop, even if it starts in the middle of a repeated sample."""
    if grid is None:
        return None
    y, x = grid
    if box is not None:
        left, top, right, bottom = box
        y, x = y[top:bottom], x[left:right]
        for _ in range(turn % 4):
            y, x = x[::-1], y
        y = y[slice(*span)]
    if view.shape != (len(y), len(x)):
        raise ValueError("Inconsistent fax sample grid")
    rows = np.r_[True, y[1:] != y[:-1]]
    cols = np.r_[True, x[1:] != x[:-1]]
    if rows.all() and cols.all():
        return None
    return view[np.ix_(rows, cols)]


def retry_crops(image, reduced=None):
    """Three sampling phases. The initial, unmodified transcript stays available."""
    h, w = image.shape
    if h != 32 or w < 3:
        raise ValueError("Expected a complete normalised line")
    if reduced is None:
        reduced = samples(image, fax_grid(image))
    if reduced is not None and min(reduced.shape) >= 4:
        for name, scale, offset in (("fax", 1.0, 0), ("fax_narrow", 0.92, 1), ("fax_wide", 1.075, 0)):
            view = cv2.resize(reduced, (int(w * scale), 32), interpolation=cv2.INTER_LINEAR)
            yield name, cv2.copyMakeBorder(view, 0, 0, offset, 0, cv2.BORDER_REPLICATE)
        return
    for name, scale, offset in (("narrow", 0.89, 1), ("wide", 1.07, 0), ("lower", 0.98, 3)):
        view = cv2.resize(image, (round(w * scale), 32), interpolation=cv2.INTER_CUBIC)
        if name == "lower":
            view = cv2.resize(view, (view.shape[1], 30), interpolation=cv2.INTER_AREA)
        yield name, cv2.copyMakeBorder(view, 32 - view.shape[0], 0, offset, 0, cv2.BORDER_REPLICATE)


def between_rules(image):
    """Return a second view of the interior only with two separate, parallel full-width rules."""
    h, w = image.shape
    if h != 32 or not 38 <= w <= 1500:
        return None
    bg = float(np.median(image))
    step = bg - int(image.min())
    if bg < 110 or step < 68:
        return None
    mask = np.uint8(image < bg - 0.48 * step)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    choices = []
    for num, (x, y, width, height, n) in enumerate(stats[1:], 1):
        if x > 1 or x + width < w - 1 or n < 0.9 * w or n > 3.7 * w or height > 15:
            continue
        yy, xx = np.nonzero(labels == num)
        count = np.bincount(xx, minlength=w)
        if (count > 0).sum() < w * 0.97 or count.max() > 4:
            continue
        p = xx.astype(float) - 0.5 * (w - 1)
        mid = yy.mean()
        slope = float(p @ (yy - mid) / (p @ p))
        residual = yy - (mid + slope * p)
        if abs(slope) > 0.066 or np.max(np.abs(residual)) > 2.2:
            continue
        choices.append((mid, slope, n / w))
    if len(choices) != 2:
        return None
    (top, s1, d1), (bottom, s2, d2) = sorted(choices)
    if top > 0.3 * h or bottom < 0.7 * h - 1 or abs(s1 - s2) * w > 1.5 or abs(d1 - d2) > 1.5:
        return None
    # Interior ends before the strokes. Do not extrapolate content or change its aspect ratio.
    margin1 = d1 * 0.5 + 0.75
    margin2 = d2 * 0.5 + 0.75
    height = int(round(bottom - top - margin1 - margin2 + 1))
    if height < 12 or 32 * w > height * 4096:
        return None
    x = np.arange(w, dtype=np.float32) - 0.5 * (w - 1)
    low = top + margin1 + s1 * x
    high = bottom - margin2 + s2 * x
    y = np.linspace(low, high, height, dtype=np.float32)
    if y.min() < 0 or y.max() > h - 1 or np.min(high - low) < 11:
        return None
    xx = np.tile(np.arange(w, dtype=np.float32), (height, 1))
    result = cv2.remap(image, xx, y, cv2.INTER_LINEAR)
    return prepare_line(result)


def rule_crops(body):
    for name, scale in (("inner", 1.0), ("inner_narrow", 0.93), ("inner_wide", 1.10)):
        yield (
            name,
            body
            if scale == 1.0
            else cv2.resize(body, (int(body.shape[1] * scale), 32), interpolation=cv2.INTER_CUBIC),
        )


def checked_read(reader, crops):
    lines, scores = reader(crops)
    p = np.asarray(scores)
    if len(lines) != len(crops) or p.shape != (len(crops),) or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Incorrect number of results or invalid line confidence")
    return lines, scores


def read_lines(reader, crops, retry=False, reduced=None):
    """Select a complete observed string with a unique plurality. Keep the first read in ties."""
    initial, confidence = checked_read(reader, crops)
    selected = list(initial)
    scores = list(map(float, confidence))
    audit = [[] for _ in crops]
    if retry:
        batch = []
        flat_interior = set()
        for i, (text, p) in enumerate(zip(initial, confidence, strict=True)):
            if p >= RETRY_BELOW:
                continue
            body = between_rules(crops[i])
            if body is not None:
                # Try even a missed line if ink survives inside both separate rules.
                # Never certify absence. Preserve the first read and every interior view.
                # Two full-width borders may themselves look like Japanese strokes. Only
                # withhold that suggestion on an almost constant, light interior.
                if text and p < 0.85 and body[3:-3].min() >= 190 and np.ptp(body[3:-3]) <= 2:
                    flat_interior.add(i)
                if not text and np.median(body) - float(body.min()) < 55:
                    continue
                views = rule_crops(body)
            elif text:
                views = retry_crops(crops[i], None if reduced is None else reduced[i])
            else:
                continue
            audit[i].append(dict(view="first", text=text, confidence=float(p)))
            batch.extend((i, name, view) for name, view in views)
        if batch:
            lines, probs = checked_read(reader, [view for _, _, view in batch])
            for (i, name, _), text, p in zip(batch, lines, probs, strict=True):
                audit[i].append(dict(view=name, text=text, confidence=float(p)))
        for i, records in enumerate(audit):
            if not records:
                continue
            if i in flat_interior and len(records) == 4 and not any(row["text"] for row in records[1:]):
                selected[i] = ""
                scores[i] = 0.0
                records[0]["withheld"] = "rule_only"
                continue
            votes = Counter(row["text"] for row in records)
            (best, count), *rest = votes.most_common()
            supporting = [row["confidence"] for row in records if row["text"] == best]
            if (
                best
                and best != initial[i]
                and count >= 2
                and (not rest or count > rest[0][1])
                and max(supporting) >= confidence[i]
                and (not records[1]["view"].startswith("inner") or max(supporting) >= 0.55)
            ):
                selected[i] = best
                scores[i] = float(np.mean(supporting))
    return selected, scores, audit


def suggest(crops, original, adapted, retry=False, reduced=None):
    """Preserve both transcripts, including when they agree. Agreement is not an automatic approval."""
    old, old_conf = checked_read(original, crops)
    new, new_conf, records = read_lines(adapted, crops, retry, reduced)
    if len(crops) != len(old) or len(crops) != len(new):
        raise ValueError("Missing line result")
    for a, b, c, d, evidence in zip(old, new, old_conf, new_conf, records, strict=True):
        if not np.isfinite([c, d]).all():
            raise ValueError("Invalid line confidence")
        yield dict(
            original=a,
            candidate=b,
            first_candidate=evidence[0]["text"] if evidence else b,
            withheld=evidence[0].get("withheld") if evidence else None,
            readings=evidence,
            agree=a == b,
            original_confidence=float(c),
            candidate_confidence=float(d),
            auto_value=None,
            status="要確認",
        )


def spacing(image):
    """Find wide blank runs between strokes in a normalized 32-pixel line, excluding the margins."""
    from .illumination import KERNEL

    background = cv2.morphologyEx(image, cv2.MORPH_CLOSE, KERNEL)
    delta = cv2.subtract(background, image)
    rows, cols = np.nonzero(delta > max(38, 0.28 * float(delta.max())))
    if not len(cols):
        return []
    body = int(rows.max() - rows.min() + 1)
    if body < 11:
        return []
    occupied = np.unique(cols)
    gaps = [
        (int(occupied[i]) + 1, int(occupied[i + 1]))
        for i in np.flatnonzero(np.diff(occupied) - 1 >= 0.75 * body)
    ]
    if any(right - left > 1.9 * body for left, right in gaps) or len(gaps) > 3:
        return []
    return gaps


def layout_hints(crops, results, reader):
    """A wide visual gap is not evidence of a specific code point. Keep the transcript unchanged."""
    parts, jobs = [], []
    for image, result in zip(crops, results, strict=True):
        text = result["candidate"]
        if len(text) < 2 or any(c.isspace() for c in text):
            continue
        gaps = spacing(image)
        if not gaps:
            continue
        edges = [0, *[(left + right) // 2 for left, right in gaps], image.shape[1]]
        if min(np.diff(edges)) < 12:
            continue
        start = len(parts)
        parts.extend(image[:, x:y] for x, y in zip(edges[:-1], edges[1:], strict=True))
        jobs.append((result, start, len(parts), gaps))
    if not jobs:
        return
    labels, scores = checked_read(reader, parts)
    for result, start, stop, gaps in jobs:
        words = labels[start:stop]
        if all(words) and "".join(words) == result["candidate"] and min(scores[start:stop]) >= 0.75:
            result["layout_candidate"] = "　".join(words)
            result["gap_hints"] = [
                dict(x=[left, right], after=sum(map(len, words[: j + 1])))
                for j, (left, right) in enumerate(gaps)
            ]


class Reviewer:
    """A reusable CPU-only reviewer for predeclared horizontal line crops."""

    def __init__(self, threads, retry=False):
        from ocr_pipe import LineReader

        spec = verify()
        self.models = {k: spec[k]["line_body.onnx"] for k in ("student", "parent")}
        self.retry = retry
        self.readers = [
            LineReader(str(d / "line_body.onnx"), threads=threads, fix=False) for d in (ORIGINAL, ADAPTED)
        ]
        if any(r.fixes or r.sess.get_providers() != ["CPUExecutionProvider"] for r in self.readers):
            raise ValueError("Expected CPU execution without text substitutions")

    def __call__(self, crops, reduced=None):
        results = list(suggest(crops, *self.readers, retry=self.retry, reduced=reduced))
        if self.retry:
            layout_hints(crops, results, self.readers[1])
        return results


def focus_line(image, margin=0.10):
    """For ledger crops only. Remove empty vertical margins, retaining the entire row width."""
    from .illumination import KERNEL

    h, w = image.shape
    if h < 18 or w < h or np.median(image) < 105:
        return image, (0, h)
    # Use local contrast for locating strokes, never for synthesising their values.
    background = cv2.morphologyEx(image, cv2.MORPH_CLOSE, KERNEL)
    delta = cv2.subtract(background, image)
    peak = int(delta.max())
    if peak < 55:
        return image, (0, h)
    mask = delta >= max(26, round(peak * 0.21))
    # A single horizontal stroke, e.g. a minus sign, cannot define a text band.
    support = mask.sum(axis=1)
    rows = np.flatnonzero(support > 0)
    if not rows.size:
        return image, (0, h)
    top, stop = int(rows[0]), int(rows[-1]) + 1
    height = stop - top
    if height < 8 or height > 0.74 * h or np.count_nonzero(support >= 5) < 5:
        return image, (0, h)
    pad = max(3, round(margin * height))
    top, stop = max(0, top - pad), min(h, stop + pad)
    if w * 32 > (stop - top) * 4096:
        return image, (0, h)
    return image[top:stop], (top, stop)


def attach(image, fields, reviewer):
    """Keep the page decision, source text and all failure states. Never fill or approve a slot."""
    candidates = [
        f
        for f in fields
        if f["kind"] == "jp_line"
        and not f.get("error")
        and f["status"] not in ("処理失敗", "確認済み空欄")
        and not f["image"]["blank"]
    ]
    grid = None
    if candidates and getattr(reviewer, "retry", False):
        grid = fax_grid(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image)
    for start in range(0, len(candidates), 64):
        crops, pending, reduced = [], [], []
        for f in candidates[start : start + 64]:
            if f["auto_value"] is not None:
                raise ValueError("A review-only Japanese line cannot have an auto value")
            x, y, right, bottom = f["box"]
            patch = image[y:bottom, x:right]
            if patch.ndim == 3:
                patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            try:
                view, span = focus_line(np.rot90(patch, f["rotation"] // 90))
                raw = samples(view, grid, f["box"], f["rotation"] // 90, span)
                crops.append(prepare_line(view))
                reduced.append(raw)
                pending.append((f, span))
            except (ValueError, cv2.error):
                f["reasons"].append("line_crop_unavailable")
        if crops:
            read = reviewer(crops, reduced) if grid is not None else reviewer(crops)
            for (f, span), reading in zip(pending, read, strict=True):
                f["line_review"] = dict(reading, upright_rows=list(span))
                f["reread"] = True
                f["reasons"].append("line_review_only")
                if reading.get("withheld") == "rule_only":
                    f["reasons"].append("line_possible_rules")


def create_reviewer(threads, retry=False, print_only=False):
    if print_only:
        from .print_only import PrintReviewer

        return PrintReviewer(threads, retry)
    return Reviewer(threads, retry)


def run(paths, threads, retry=False, print_only=False):

    cv2.setNumThreads(1)
    reviewer = create_reviewer(threads, retry, print_only)
    rows = []
    for off in range(0, len(paths), 64):
        crops, pending, reduced = [], [], []
        for path in paths[off : off + 64]:
            item = dict(path=str(path), auto_value=None, status="処理失敗")
            rows.append(item)
            try:
                data = path.read_bytes()
                item["sha256"] = hashlib.sha256(data).hexdigest()
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError("Unreadable crop")
                raw = samples(image, fax_grid(image)) if retry else None
                crops.append(prepare_line(image))
                reduced.append(raw)
                pending.append(item)
            except (OSError, ValueError, cv2.error) as e:
                item["error"] = str(e)
        if crops:
            for item, result in zip(pending, reviewer(crops, reduced), strict=True):
                item.update(result)
    return dict(
        models=reviewer.models,
        threads=threads,
        lines=rows,
        retry_below=RETRY_BELOW if retry else None,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path, help="Individual horizontal line crops or their directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--retry", action="store_true", help="Compare three extra views for low-confidence suggestions"
    )
    p.add_argument(
        "--print-only", action="store_true", help="Use only the reader trained from synthetic prints"
    )
    args = p.parse_args(argv)
    paths = []
    for path in args.inputs:
        if path.is_dir():
            paths.extend(
                sorted(
                    f
                    for f in path.iterdir()
                    if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
                )
            )
        else:
            paths.append(path)
    if not paths or args.threads < 1 or args.out.resolve() in {q.resolve() for q in paths}:
        p.error("Supply crops, a positive thread count and a separate destination")
    data = run(paths, args.threads, args.retry, args.print_only)
    args.out.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return int(any(x["status"] == "処理失敗" for x in data["lines"]))


if __name__ == "__main__":
    raise SystemExit(main())
