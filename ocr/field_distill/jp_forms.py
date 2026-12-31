"""Japanese page integration benchmark. Recognition sees the ledger but never the transcription file."""

import argparse
import os
import random
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

from field_audit.__main__ import run_documents, validate
from field_audit.bundle import load_bundle
from field_audit.engine import RustEngine
from field_audit.evidence import norm
from field_audit.line_review import create_reviewer
from field_audit.provenance import PROFILES, fingerprint, optional_heads
from .fixtures import MODES, variants
from .japanese import HOLD, faces
from .sources import digest, dump, read_json, checked

SEED = {"dev": 7928203, "exam": 5186839}
COUNT = {"dev": 8, "exam": 40}
SUBJECTS = {
    "dev": "事務所移動 書類送付 手続料金 伝票記入 月報集計 設備点検 物品受渡 会議資料",
    "exam": "教育費支給 一時利用料 社内振替 輸送費明細 車両整備 入庫処理 出張旅費 取扱手数料 書類一式 備品返却 送付先変更 契約更新",
}
SUFFIX = {
    "dev": "台帳 月別 決定 追加分 清算 部別",
    "exam": "立替 承認分 調整済 一回分 販売部 受付分 別紙 検収日",
}
METHODS = ("page", "parent", "first", "retry")


@lru_cache(maxsize=256)
def face(path, size):
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def typeset(font, text):
    """Reserve an em for each full-width space even if the face would render .notdef there."""
    x = 0
    runs = []
    boxes = []
    for part in text.split("　"):
        if part:
            a, b, c, d = font.getbbox(part)
            boxes.append((x + a, b, x + c, d))
            runs.append((x, part))
            x += round(font.getlength(part))
        x += font.size
    if not runs:
        raise ValueError("Expected at least one printable glyph")
    left, top, right, bottom = zip(*boxes, strict=True)
    return runs, (min(left), min(top), max(right), max(bottom))


def form(split, index, table):
    """A fixed template rectangle, no per-line truth boxes, with loose and compact layouts."""
    rng = random.Random(SEED[split] + index)
    held = index % 2 == 1
    choices = [k for k in table if (k in HOLD[split]) == held]
    family = choices[(index // 2) % len(choices)]
    font, chars = table[family]
    tight = index % 4 < 2
    pitch = rng.choice((40, 44, 47) if tight else (58, 64, 72))
    pix = rng.choice((17, 21, 24, 26, 28, 31))
    margin = rng.randint(24, 54)
    columns = ["id", "jp_line", "amount"]
    if (index // 4) % 2:
        columns[:2] = columns[:2][::-1]
    if split == "exam" and (index // 8) % 2:
        columns[0], columns[-1] = columns[-1], columns[0]
    start = margin
    ranges = {}
    for k in columns:
        right = start + dict(id=228, jp_line=549, amount=229)[k]
        ranges[k] = (start, right)
        start = right
    y0 = 94
    y1 = y0 + pitch * 9
    page = Image.new("L", (start + margin, y1 + margin), 255)
    draw = ImageDraw.Draw(page)
    title = "作業明細" if split == "dev" else "取引内訳"
    if set(title + "伝票番号摘要金額") - set(chars):
        raise ValueError("Missing form header glyphs")
    draw.text((margin, 10), title, font=face(font, 30), fill=12)
    for k, (x, r) in ranges.items():
        draw.text(
            (x + 10, y0 - 38),
            dict(id="伝票番号", jp_line="摘要", amount="金額")[k],
            font=face(font, 21),
            fill=26,
        )
    rule = rng.choice((44, 110, 163))
    if (index // 2) % 3:
        for x in [margin, *[b for _, b in ranges.values()]]:
            draw.line((x, y0, x, y1), fill=rule)
    for j in range(10):
        y = y0 + j * pitch
        draw.line((margin, y, start, y), fill=rule)
    expected, fields, truth = [], [], {}
    for row in range(9):
        y = y0 + row * pitch
        ids = []
        amount = rng.randrange(1, 1000000)
        code = (
            rng.choice(["HK", "WK", "MB", "TR", "QF", "BS"])
            + rng.choice(("-", "/"))
            + str(rng.randint(1000, 99999))
        )
        year, month = rng.randint(2000, 2047), rng.randint(1, 12)
        parts = [f"{rng.randint(2, 989)}件", code, f"{year}年{month}月", f"{amount:,}円"]
        phrase = rng.choice(SUBJECTS[split].split())
        if row in (1, 4, 6):
            phrase += rng.choice(SUFFIX[split].split())
        jp = phrase + ("　", ":", "・", "")[row % 4] + parts[(row + index) % 4]
        values = {
            "id": code,
            "jp_line": jp if row < 8 else "",
            "amount": ("-" if row == 2 else "") + f"{amount:,}",
        }
        for key in columns:
            text = values[key]
            x, r = ranges[key]
            if set(text) - set(chars) - {"　"}:
                raise ValueError(f"Unsupported characters: {set(text) - set(chars) - {'　'}}")
            if text:
                size = pix if key == "jp_line" else min(29, pix + 1)
                f = face(font, size)
                runs, (a, b, c, d) = typeset(f, text)
                while (c - a > r - x - 26 or d - b > pitch - 13) and size > 13:
                    size -= 1
                    f = face(font, size)
                    runs, (a, b, c, d) = typeset(f, text)
                if c - a > r - x - 20 or d - b > pitch - 9:
                    raise ValueError("Crop would truncate a reference")
                x0 = x + 12 - a if key != "amount" else r - 14 - c
                tone = rng.randint(0, 30)
                for offset, part in runs:
                    draw.text((x0 + offset, y + (pitch - d + b) // 2 - b), part, font=f, fill=tone)
            uid = f"r{row}-{key}"
            ids.append(uid)
            fields.append(
                dict(
                    id=uid,
                    row=row,
                    kind=key,
                    box=[x + 2, y + 2, r - 2, y + pitch - 2],
                    required=key != "jp_line" or row < 8,
                )
            )
            truth[uid] = text
        expected.append(dict(id=row, fields=ids))
    geometry = dict(number=1, width=page.width, height=page.height, fields=fields, expected_rows=expected)
    return (
        np.asarray(page),
        geometry,
        dict(
            pair=index,
            face=family,
            held=held,
            layout="compact" if tight else "loose",
            gap="em_v2",
            fields=truth,
        ),
    )


def generate(root, split):
    dest = root / ("forms_" + split)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(dest)
    dest.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    table = faces(split)
    docs, truth = [], {}
    for i in range(COUNT[split]):
        page, geom, ans = form(split, i, table)
        seed = SEED[split] + 11 * i
        rng = np.random.default_rng(seed)
        reduced = cv2.resize(
            page, None, fx=rng.uniform(0.53, 0.81), fy=rng.uniform(0.55, 0.79), interpolation=cv2.INTER_AREA
        )
        binary = np.uint8(reduced >= rng.uniform(130, 180)) * 255
        fax = cv2.resize(binary, (page.shape[1], page.shape[0]), interpolation=cv2.INTER_NEAREST)
        for mode, im in variants(page, fax, seed):
            uid = f"{split}-{i:03}-{mode}"
            path = dest / (uid + ".png")
            if not cv2.imwrite(str(path), im):
                raise OSError(path)
            docs.append(dict(id=uid, file=path.name, sha256=digest(path), pages=[geom]))
            truth[uid] = dict(ans, mode=mode)
    dump(dest / "manifest.json", dict(documents=docs))
    dump(dest / "truth.json", truth)
    print("Generated", len(docs), "forms", flush=True)


def inspect(root, split):
    dest = root / ("forms_" + split)
    docs = read_json(dest / "manifest.json")["documents"]
    truth = read_json(dest / "truth.json")
    hashes = {doc["sha256"] for doc in docs}
    if (
        len(docs) != COUNT[split] * len(MODES)
        or len(hashes) != len(docs)
        or {d["id"] for d in docs} != set(truth)
        or any(q.get("gap") != "em_v2" for q in truth.values())
    ):
        raise ValueError("Invalid Japanese page corpus")
    strings = {
        norm(v) for rec in truth.values() for fid, v in rec["fields"].items() if v and fid.endswith("jp_line")
    }
    if split == "exam":
        earlier = read_json(root / "forms_dev" / "manifest.json")["documents"]
        if hashes.intersection(d["sha256"] for d in earlier):
            raise ValueError("Repeated Japanese page")
        old = read_json(root / "forms_dev" / "truth.json")
        if strings.intersection(norm(v) for d in old.values() for v in d["fields"].values()):
            raise ValueError("Repeated development phrase")
    for k in ("train", "extra", "context"):
        if strings.intersection(norm(r["text"]) for r in read_json(root / k / "originals.json")):
            raise ValueError("Repeated training phrase")
    return dict(
        manifest=digest(dest / "manifest.json"),
        truth=digest(dest / "truth.json"),
        pages=len(docs),
        unique=len(strings),
    )


def dev_reviewer(folder):
    """Compare off-line development candidates without replacing the deployed reader."""
    from field_audit.line_review import Reviewer, ORIGINAL
    from field_audit.print_only import PrintReviewer
    from ocr_pipe import LineReader
    from .jp_eval import check_reader
    from .print_release import PRINT_READERS

    check_reader(folder)
    path = folder / "line_body.onnx"
    paths = [path] if folder.name in PRINT_READERS else [ORIGINAL / "line_body.onnx", path]
    readers = [LineReader(str(p), threads=4, fix=False) for p in paths]
    if any(r.fixes or r.sess.get_providers() != ["CPUExecutionProvider"] for r in readers):
        raise ValueError("Unexpected correction or device")

    if len(paths) == 1:

        class TestedPrint(PrintReviewer):
            def __init__(self):
                self.reader = readers[0]
                self.retry = True
                self.models = {"print_only": digest(path)}

        return TestedPrint()

    check_reader(ORIGINAL)

    class TestedTransfer(Reviewer):
        def __init__(self):
            self.readers = readers
            self.retry = True
            self.models = {"parent": digest(paths[0]), "student": digest(path)}

    return TestedTransfer()


def evaluate(root, split, profile, binary, out, printed=False, dev_reader=None):
    from field_audit.benchmark import cpu_usage

    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    folder = root / ("forms_" + split)
    manifest = read_json(folder / "manifest.json")
    validate(manifest)
    docs = manifest["documents"]
    for d in docs:
        checked(folder / d["file"], d["sha256"])
    t, c = time.perf_counter(), cpu_usage()
    source = fingerprint(profile, True)
    heads = optional_heads(profile)
    reader, risk, policy = load_bundle(profile, source, heads, 4, True, True)
    engine = RustEngine(binary, profile, workers=4)
    if dev_reader is not None:
        if split != "dev" or printed:
            raise ValueError("Candidate comparison is reserved for development")
        reviewer = dev_reviewer(dev_reader)
    else:
        reviewer = create_reviewer(4, True, printed)
    pages = []
    for i in range(0, len(docs), 16):
        items = docs[i : i + 16]
        records = run_documents(
            items, folder, engine, reader, risk, dpi=216, batch=16, line_reviewer=reviewer
        )
        for doc, result in zip(items, records, strict=True):
            if (
                doc["id"] != result["id"]
                or len(result["pages"]) != 1
                or result["source_sha256"] != doc["sha256"]
            ):
                raise ValueError("Image identity mismatch")
            rows = []
            for target, f in zip(doc["pages"][0]["fields"], result["pages"][0]["fields"], strict=True):
                if f["id"] != target["id"] or f["kind"] != target["kind"] or f["status"] == "処理失敗":
                    raise ValueError(f"Missing or failed field {doc['id']} {f['reasons']}")
                q = f.get("line_review", {})
                if f["kind"] == "jp_line" and (
                    f["auto_value"] is not None or q.get("auto_value") is not None
                ):
                    raise ValueError("Reference crop was auto-accepted")
                rows.append(
                    dict(
                        id=f["id"],
                        kind=f["kind"],
                        status=f["status"],
                        page=f["source_text"],
                        attempted=bool(q),
                        parent=q.get("original", ""),
                        first=q.get("first_candidate", ""),
                        retry=q.get("candidate", ""),
                        layout=q.get("layout_candidate", q.get("candidate", "")),
                        auto_value=f["auto_value"],
                        candidate=f["candidate"],
                        reasons=f["reasons"],
                    )
                )
            pages.append(dict(id=doc["id"], rows=rows))
    elapsed, proc = time.perf_counter() - t, cpu_usage() - c
    run = dict(
        reader=reviewer.models,
        profile=profile,
        source=source,
        policy=digest(policy),
        binary=digest(binary),
        wall_s=elapsed,
        cpu_s=proc,
        affinity=sorted(os.sched_getaffinity(0)),
        pages=len(pages),
        workers=4,
        manifest=digest(folder / "manifest.json"),
    )
    result = dict(run=run, pages=pages)
    dump(out, result)
    stats = score(folder, result)
    print(profile, len(pages), "pages", stats["groups"]["all"], flush=True)


def score(folder, result):
    expected = read_json(folder / "truth.json")
    manifest = read_json(checked(folder / "manifest.json", result["run"]["manifest"]))
    counts = defaultdict(Counter)
    cluster = defaultdict(Counter)
    numbers = Counter()
    for doc, page in zip(manifest["documents"], result["pages"], strict=True):
        if doc["id"] != page["id"]:
            raise ValueError("Mismatched form result")
        truth = expected[doc["id"]]
        for item, f in zip(doc["pages"][0]["fields"], page["rows"], strict=True):
            if item["id"] != f["id"] or item["kind"] != f["kind"] or f["status"] == "処理失敗":
                raise ValueError("Field result misalignment")
            raw = truth["fields"][f["id"]]
            target = norm(raw)
            if f["kind"] != "jp_line":
                auto = f["auto_value"] is not None
                numbers.update(
                    n=1,
                    accepted=int(auto),
                    correct=int(norm(f["candidate"]) == target),
                    wrong_auto=int(auto and norm(f["auto_value"]) != target),
                )
                continue
            if f["auto_value"] is not None:
                raise ValueError("Japanese field cannot be approved by the reviewer")
            row = Counter(
                n=1,
                attempted=int(f["attempted"]),
                chars=len(target),
                missed=int(f["status"] == "未検出"),
                confirmed_blank=int(f["status"] == "確認済み空欄"),
            )
            for key in METHODS:
                if key == "parent" and "print_only" in result["run"]["reader"]:
                    if f[key]:
                        raise ValueError("Unexpected second reader on a print-only crop")
                    continue
                value = norm(f[key])
                row[f"exact_{key}"] = int(value == target)
                row[f"literal_{key}"] = int(raw == f[key])
                row[f"errors_{key}"] = Levenshtein.distance(target, value)
                row[f"empty_{key}"] = int(not value)
            # Layout suggestions cannot change the decoded string. Score exact spaces separately.
            spaced = f.get("layout", f["retry"])
            if spaced.replace("　", "") != f["retry"].replace("　", ""):
                raise ValueError("Inconsistent visual spacing")
            row.update(
                literal_layout=int(spaced == raw),
                hints=int(spaced != f["retry"]),
                false_gap=int(spaced != f["retry"] and "　" not in raw),
                layout_regressions=int(raw == f["retry"] and spaced != raw),
            )
            row.update(
                fixed=int(not row["exact_page"] and row["exact_retry"]),
                regressed=int(row["exact_page"] and not row["exact_retry"]),
                retry_fixes=int(not row["exact_first"] and row["exact_retry"]),
                retry_damage=int(row["exact_first"] and not row["exact_retry"]),
                missed_recovered=int(f["status"] == "未検出" and row["exact_retry"] and bool(target)),
            )
            if not target:
                counts["blank"].update(row)
                continue
            for key in (
                "all",
                truth["mode"],
                truth["layout"],
                "held" if truth["held"] else "seen",
                "space" if "　" in raw else "nonspace",
            ):
                counts[key].update(row)
            cluster[truth["pair"]].update(row)
    if (
        len(manifest["documents"]) != len(expected)
        or counts["all"]["n"] != len(expected) * 8
        or counts["blank"]["n"] != len(expected)
    ):
        raise ValueError("Missing Japanese page or blank control")
    return dict(run=result["run"], groups=counts, numeric=numbers, cluster=cluster)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=tuple(SEED))
    p.add_argument("--generate", action="store_true")
    p.add_argument("--printed", action="store_true")
    p.add_argument("--dev-reader", type=Path)
    p.add_argument("--profile", choices=PROFILES, default="commercial_int8")
    p.add_argument("--binary", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.generate:
        generate(args.root, args.split)
        print(inspect(args.root, args.split))
    if args.out:
        evaluate(args.root, args.split, args.profile, args.binary, args.out, args.printed, args.dev_reader)
    elif not args.generate:
        p.error("Supply --generate or --out")
