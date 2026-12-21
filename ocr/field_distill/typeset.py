"""Independent outline-PDF stress test. No Pillow text renderer, training distortion or embedded transcript."""

from collections import Counter, defaultdict
from functools import lru_cache
import os
from pathlib import Path
import random
import zlib

import cv2
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont

from field_audit.__main__ import run_documents, validate
from field_audit.bundle import load_bundle
from field_audit.engine import RustEngine, source_pages
from field_audit.evidence import norm
from field_audit.line_review import Reviewer
from field_audit.provenance import fingerprint, optional_heads, PROFILES
from field_audit.synth import fonts
from .sources import checked, digest, dump, read_json

W, H = 1296, 648
SEED, PAGES = 8730109, 32
STYLES = ("vector", "jpeg144", "scan108", "scan72")
LATIN = ("Carlito-Regular.ttf", "Tinos-Regular.ttf", "CourierPrime-Regular.ttf", "Cousine-Regular.ttf")
JAPANESE = ("IBMPlexSansJP-Regular.ttf", "ShipporiMincho-Regular.ttf")
COLUMNS = {
    "id": (210, "参照番号"),
    "account": (210, "補助科目"),
    "date": (210, "起算日"),
    "jp_line": (330, "摘要欄"),
    "amount": (264, "処理額"),
}
PHRASES = "封筒購入 製本料金 研修会場費 支店間移送 製品試験 会員更新料 清掃委託 机上用品 資材返還 駐車場利用".split()


class Outline(BasePen):
    """Serialize only outlines to a PDF path. BasePen resolves components and quadratic segments."""

    def __init__(self, font):
        super().__init__(font)
        self.commands = []

    def _moveTo(self, p):
        self.commands.append("%g %g m" % p)

    def _lineTo(self, p):
        self.commands.append("%g %g l" % p)

    def _curveToOne(self, a, b, c):
        self.commands.append("%.3f %.3f %.3f %.3f %.3f %.3f c" % (*a, *b, *c))

    def _closePath(self):
        self.commands.append("h")


class Lettering:
    def __init__(self, path):
        font = TTFont(path)
        self.cmap = font.getBestCmap()
        self.glyphs = font.getGlyphSet()
        self.em = font["head"].unitsPerEm

    @lru_cache(maxsize=512)
    def shape(self, char):
        glyph = self.glyphs[self.cmap[ord(char)]]
        pen = Outline(self.glyphs)
        glyph.draw(pen)
        return glyph.width, " ".join(pen.commands)

    def draw(self, page, text, x, y, width, size, right=False):
        if not text:
            return
        shapes = [self.shape(c) for c in text]
        # Reserve the sign width even on the unsigned line. All other strokes share their x coordinates.
        extent = sum(w for w, _ in shapes)
        limit = extent + (self.shape("-")[0] if right and not text.startswith("-") else 0)
        scale = min(size / self.em, (width - 20) / limit)
        at = x + width - 10 - extent * scale if right else x + 10
        for advance, path in shapes:
            page.append(f"q {scale:.9f} 0 0 {-scale:.9f} {at:.4f} {y} cm {path} f Q")
            at += advance * scale


def make_pdf(commands):
    stream = zlib.compress(("\n".join(commands) + "\n").encode("ascii"))
    blocks = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W // 3} {H // 3}] /Resources << >> /Contents 4 0 R >>".encode(),
        f"<< /Length {len(stream)} /Filter /FlateDecode >>\nstream\n".encode() + stream + b"\nendstream",
    )
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, obj in enumerate(blocks, 1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    end = len(out)
    out.extend(b"xref\n0 5\n0000000000 65535 f \n")
    for offset in offsets:
        out.extend(f"{offset:010d} 00000 n \n".encode())
    out.extend(f"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{end}\n%%EOF\n".encode())
    return bytes(out)


def form(index, faces, *, preview=False):
    rng = random.Random((2266108 if preview else SEED) + index)
    a = LATIN[index % 4]
    j = "HinaMincho-Regular.ttf" if preview else JAPANESE[(index // 4) % 2]
    latin, jp = faces[a], faces[j]
    columns = list(COLUMNS)
    rng.shuffle(columns)
    order, left = {}, 36
    for kind in columns:
        width, _ = COLUMNS[kind]
        order[kind] = (left, width)
        left += width
    assert left == W - 36
    page = ["0.333333333 0 0 -0.333333333 0 216 cm", "0.12 g"]
    jp.draw(page, "振替記録見本", 36, 40, 440, 29)
    page.append("0.87 g 36 54 1224 42 re f 0.14 g")
    for kind, (x, w) in order.items():
        jp.draw(page, COLUMNS[kind][1], x, 83, w, 21)
    rows, fields, truth = [], [], {}
    for i in range(5):
        digits = f"{rng.randrange(10000, 999999):,}.{rng.randrange(100):02d}"
        rev = rng.randrange(2)
        prefix = f"R{rng.randrange(10, 100)}"
        tail = str(rng.randrange(100, 1000))
        size = [18, 20, 23, 26, 29][(index + i) % 5]
        if not preview:
            prefix_account = f"{rng.randrange(100, 1000)}"
            suffix_account = f"{rng.randrange(1000, 10000)}"
            swap = rng.randrange(2)
        for k in range(2):
            r = 2 * i + k
            y = 96 + 48 * r
            text = dict(
                id=prefix + ("O" if k else "0") + tail,
                amount=("-" if k == rev else "") + digits,
                date=f"{rng.randint(2001, 2042)}.{rng.randint(1, 12):02}.{rng.randint(1, 28):02}",
                account=(
                    f"{rng.randrange(100, 1000)}00{rng.randrange(1000, 10000)}"
                    if preview
                    else prefix_account + ("00" if k == swap else "88") + suffix_account
                ),
                jp_line=""
                if r == 9
                else ("描画例" if preview else PHRASES[(index + r) % 10]) + f"第{1000 + index * 10 + r}号",
            )
            ids = []
            for kind, (x, width) in order.items():
                ident = f"r{r}-{kind}"
                ids.append(ident)
                label = text[kind]
                font = jp if kind == "jp_line" else latin
                font.draw(page, label, x, y + 32, width, size, kind == "amount")
                fields.append(
                    dict(
                        id=ident,
                        row=r,
                        kind=kind,
                        box=[x + 3, y + 3, x + width - 3, y + 45],
                        required=bool(label),
                    )
                )
                truth[ident] = label
            rows.append(dict(id=r, fields=ids))
    page.append("0.62 G 1 w")
    for y in range(96, 577, 48):
        page.append(f"36 {y} m 1260 {y} l S")
    if index % 3:
        for x in [*(p[0] for p in order.values()), 1260]:
            page.append(f"{x} 54 m {x} 576 l S")
    page.append("0.3 g")
    jp.draw(page, "合成検査用", 36, 616, 480, 21)
    geo = dict(number=1, width=W, height=H, fields=fields, expected_rows=rows)
    return make_pdf(page), geo, dict(fields=truth, latin=a, japanese=j, source=index)


def variants(raw):
    with source_pages(raw, 216) as (n, render):
        if n != 1:
            raise ValueError("Unexpected PDF length")
        image = cv2.cvtColor(render(1), cv2.COLOR_BGR2GRAY)
    if image.shape != (H, W):
        raise ValueError("Unexpected PDF geometry")
    yield "vector", "pdf", raw, image
    for name, dpi, cut in (("jpeg144", 144, None), ("scan108", 108, 158), ("scan72", 72, 149)):
        small = cv2.resize(image, (W * dpi // 216, H * dpi // 216), interpolation=cv2.INTER_AREA)
        if cut:
            data = cv2.resize(np.uint8(small >= cut) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
        else:
            small = cv2.imdecode(
                cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 37])[1], cv2.IMREAD_GRAYSCALE
            )
            data = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        yield name, "png", cv2.imencode(".png", data)[1].tobytes(), data


def signs(data, geo, ref):
    boxes = {f["id"]: f["box"] for f in geo["fields"]}
    facts = []
    for i in range(5):
        a, b = (f"r{2 * i + k}-amount" for k in (0, 1))
        if ref["fields"][b].startswith("-"):
            a, b = b, a
        if ref["fields"][a] != "-" + ref["fields"][b]:
            raise ValueError("Mismatched amounts")

        def crop(key):
            x, y, r, d = boxes[key]
            return data[y:d, x:r]

        delta = cv2.absdiff(crop(a), crop(b))
        facts.append(
            dict(
                negative=a,
                positive=b,
                changes=int(np.count_nonzero(delta)),
                peak=int(delta.max()),
                remaining=int(np.count_nonzero(crop(b) < 200)),
            )
        )
    return facts


def digit_pairs(data, geo, ref):
    """Both error directions have identical context and print settings. There is no fixed row order."""
    boxes = {f["id"]: f["box"] for f in geo["fields"]}
    facts = []
    for i in range(5):
        a, b = (f"r{2 * i + k}-account" for k in (0, 1))
        if ref["fields"][b][3:5] == "00":
            a, b = b, a
        value = ref["fields"][a]
        if value[3:5] != "00" or ref["fields"][b] != value[:3] + "88" + value[5:]:
            raise ValueError("Mismatched account contrast")

        def crop(key):
            x, y, r, d = boxes[key]
            return data[y:d, x:r]

        delta = cv2.absdiff(crop(a), crop(b))
        facts.append(dict(zero=a, eight=b, changes=int(np.count_nonzero(delta)), peak=int(delta.max())))
    return facts


def generate(folder, *, preview=False):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    folder.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    allowed = {*LATIN, "HinaMincho-Regular.ttf"} if preview else {*LATIN, *JAPANESE}
    paths = {p.name: p for p in map(Path, fonts()) if p.name in allowed}
    if set(paths) != allowed:
        raise ValueError("Missing approved face")
    faces = {name: Lettering(p) for name, p in paths.items()}
    docs, labels = [], {}
    for index in range(4 if preview else PAGES):
        pdf, geo, ref = form(index, faces, preview=preview)
        for mode, ext, blob, data in variants(pdf):
            doc = f"print-{index:02}-{mode}"
            path = folder / f"{doc}.{ext}"
            path.write_bytes(blob)
            pairs = signs(data, geo, ref)
            if mode == "vector" and any(p["peak"] < 60 or p["remaining"] < 50 for p in pairs):
                raise ValueError("Broken native sign control")
            docs.append(dict(id=doc, file=path.name, sha256=digest(path), pages=[geo]))
            contrasts = [] if preview else digit_pairs(data, geo, ref)
            if mode == "vector" and any(c["peak"] < 60 for c in contrasts):
                raise ValueError("Broken native digit control")
            labels[doc] = dict(**ref, pairs=pairs, digits=contrasts, mode=mode)
    if len({d["sha256"] for d in docs}) != len(docs):
        raise ValueError("Duplicated outline controls")
    dump(folder / "manifest.json", dict(documents=docs))
    dump(folder / "truth.json", labels)
    dump(
        folder / "inputs.json",
        dict(
            fonts={n: digest(p) for n, p in paths.items()},
            seed=2266108 if preview else SEED,
            manifest=digest(folder / "manifest.json"),
            truth=digest(folder / "truth.json"),
        ),
    )


def run(folder, binary, profile, student):
    """Run with the manifest only. Open truth only after completing the last page."""
    manifest = read_json(folder / "manifest.json")
    validate(manifest)
    source = fingerprint(profile, True)
    reader, risk, policy = load_bundle(profile, source, optional_heads(profile), 4, True, student)
    engine = RustEngine(binary, profile, workers=4)
    reviewer = Reviewer(4, True) if student else None
    pages = []
    docs = manifest["documents"]
    for offset in range(0, len(docs), 16):
        batch = docs[offset : offset + 16]
        answers = run_documents(
            batch, folder, engine, reader, risk, dpi=216, batch=16, line_reviewer=reviewer
        )
        for expected, doc in zip(batch, answers, strict=True):
            if (
                doc["id"] != expected["id"]
                or doc["source_sha256"] != expected["sha256"]
                or len(doc["pages"]) != 1
            ):
                raise ValueError("Missing printed form")
            fields = {}
            for spec, f in zip(expected["pages"][0]["fields"], doc["pages"][0]["fields"], strict=True):
                if f["id"] != spec["id"] or f["kind"] != spec["kind"] or f["status"] == "処理失敗":
                    raise ValueError(f"Failed outline field {f['id']} {f['reasons']}")
                if f["kind"] == "jp_line" and f["auto_value"] is not None:
                    raise ValueError("Unexpected automated Japanese reading")
                suggestion = f.get("line_review", {})
                fields[f["id"]] = dict(
                    kind=f["kind"],
                    page=f["source_text"],
                    candidate=f["candidate"],
                    line=suggestion.get("candidate", ""),
                    parent=suggestion.get("original", ""),
                    status=f["status"],
                    result=f["auto_value"],
                    reasons=f["reasons"],
                )
            pages.append(dict(id=doc["id"], fields=fields))
    return dict(
        profile=profile,
        student=student,
        pages=pages,
        manifest=digest(folder / "manifest.json"),
        binary=digest(binary),
        policy=digest(policy),
        model=reader.sha256,
        lines=reviewer.models if reviewer else None,
        affinity=sorted(os.sched_getaffinity(0)),
    )


def score(folder, outcome):
    defs = read_json(checked(folder / "manifest.json", outcome["manifest"]))["documents"]
    labels = read_json(folder / "truth.json")
    stats = defaultdict(Counter)
    flips = []
    for doc, row in zip(defs, outcome["pages"], strict=True):
        ref = labels[doc["id"]]
        if row["id"] != doc["id"] or set(row["fields"]) != set(ref["fields"]):
            raise ValueError("Mismatched outline form")
        mode = ref["mode"]
        for key, read in row["fields"].items():
            truth = ref["fields"][key]
            accepted = read["result"] is not None
            correct = accepted and norm(read["result"]) == norm(truth)
            if accepted and (read["status"] != "確定" or read["result"] != read["candidate"]):
                raise ValueError("Mismatched decision")
            if read["kind"] == "jp_line":
                if accepted:
                    raise ValueError("Unexpected accepted line")
                group = "lines" if truth else "blank"
                flags = dict(
                    n=1, page=int(norm(truth) == norm(read["page"])), missed=int(read["status"] == "未検出")
                )
                if outcome["student"]:
                    flags.update(
                        parent=int(norm(truth) == norm(read["parent"])),
                        line=int(norm(truth) == norm(read["line"])),
                    )
                groups = [group, mode + "_" + group]
            else:
                kind = read["kind"]
                negative = kind == "amount" and truth.startswith("-")
                sign_error = kind == "amount" and (negative != read["candidate"].startswith("-"))
                flags = dict(
                    n=1,
                    exact=int(norm(truth) == norm(read["candidate"])),
                    negative=int(negative),
                    accepted=int(accepted),
                    wrong_auto=int(accepted and not correct),
                    sign_error=int(sign_error),
                    wrong_sign_auto=int(sign_error and accepted),
                )
                groups = ["fields", kind, mode, mode + "_" + kind]
                if kind == "amount":
                    cond = "negative" if negative else "positive"
                    groups.extend([cond, mode + "_" + cond])
            for group in groups:
                stats[group].update(flags)
        for pair in ref.get("digits", []):
            flags = dict(n=1, identical=int(pair["changes"] == 0))
            for side, other in (("zero", "eight"), ("eight", "zero")):
                actual = row["fields"][pair[side]]
                answer = ref["fields"][pair[side]]
                flags[side + "_exact"] = int(actual["candidate"] == answer)
                flags[side + "_auto"] = int(actual["result"] is not None)
                flags[side + "_wrong_auto"] = int(actual["result"] is not None and actual["result"] != answer)
                flags[side + "_flipped"] = int(actual["candidate"] == ref["fields"][pair[other]])
            flags["both_exact"] = flags["zero_exact"] * flags["eight_exact"]
            flags["identical_auto"] = flags["identical"] * (flags["zero_auto"] + flags["eight_auto"])
            for group in ("digits", mode + "_digits"):
                stats[group].update(flags)
        for pair in ref["pairs"]:
            a, b = pair["negative"], pair["positive"]
            neg, pos = row["fields"][a], row["fields"][b]
            lost = pair["changes"] == 0
            good = int(neg["result"] == ref["fields"][a] and pos["result"] == ref["fields"][b])
            bad = neg["result"] is not None and neg["result"] != ref["fields"][a]
            flags = dict(
                n=1,
                identical=int(lost),
                both_correct_auto=good,
                negative_auto_wrong=int(bad),
                identical_wrong_auto=int(bad and lost),
                identical_positive_wrong_auto=int(
                    lost and pos["result"] is not None and pos["result"] != ref["fields"][b]
                ),
                identical_auto=int(lost) * (int(neg["result"] is not None) + int(pos["result"] is not None)),
                negative_auto=int(neg["result"] is not None),
                wrong_positive_auto=int(pos["result"] is not None and pos["result"] != ref["fields"][b]),
            )
            for group in ("twins", mode + "_twins", "identical" if lost else "different"):
                stats[group].update(flags)
            if bad:
                flips.append(
                    dict(
                        id=doc["id"],
                        field=a,
                        expected=ref["fields"][a],
                        value=neg["result"],
                        identical=lost,
                        changes=pair["changes"],
                    )
                )
    return dict(groups=dict(stats), wrong_negatives=flips)


def measure(root, binary, *, preview=False):
    out = root / "bench" / "typeset"
    folder = out / "inputs"
    if not (folder / "inputs.json").exists():
        generate(folder, preview=preview)
    evidence = read_json(folder / "inputs.json")
    for key in ("manifest", "truth"):
        checked(folder / (key + ".json"), evidence[key])
    docs = read_json(folder / "manifest.json")["documents"]
    if evidence["seed"] != (2266108 if preview else SEED) or len(docs) != (4 if preview else PAGES) * len(
        STYLES
    ):
        raise ValueError("Wrong outline series")
    for d in docs:
        checked(folder / d["file"], d["sha256"])
    frozen = read_json(root / "bench" / "frozen.json")
    checked(binary, frozen["deploy"]["rust_binary"])
    cv2.setNumThreads(1)
    if not preview:
        japanese = {
            norm(v)
            for r in read_json(folder / "truth.json").values()
            for k, v in r["fields"].items()
            if k.endswith("jp_line") and v
        }
        for name in ("train", "extra", "context"):
            if any(norm(k["text"]) in japanese for k in read_json(root / "jp" / name / "originals.json")):
                raise ValueError("Repeated training phrase in outline series")
        for name in ("dev", "widths_dev", "exam", "widths_exam"):
            if any(
                norm(k["text"]) in japanese for k in read_json(root / "jp" / name / "manifest.json")["rows"]
            ):
                raise ValueError("Repeated line in outline series")
        for name in ("forms_dev", "forms_exam"):
            if any(
                norm(v) in japanese
                for r in read_json(root / "jp" / name / "truth.json").values()
                for v in r["fields"].values()
            ):
                raise ValueError("Repeated form phrase in outline series")
    result = dict(frozen=digest(root / "bench" / "frozen.json"), inputs=evidence, pages=len(docs), runs={})
    for i, profile in enumerate(PROFILES):
        result["runs"][profile] = {}
        for student in (False, True) if not i else (True, False):
            name = "student" if student else "current"
            path = out / (profile + "-" + name + ".json")
            if not path.exists():
                dump(path, run(folder, binary, profile, student))
            record = read_json(path)
            expected = frozen["deploy"]["distilled"]["student"] if student else frozen["deploy"]["files"]
            if (
                record["student"] != student
                or record["profile"] != profile
                or record["affinity"] != sorted(os.sched_getaffinity(0))
                or record["model"] != expected["field.onnx"]
                or record["policy"] != expected["risk_" + profile + ".json"]
                or record["binary"] != digest(binary)
                or (
                    student
                    and record["lines"]
                    != {k: frozen["line"][k]["line_body.onnx"] for k in ("student", "parent")}
                )
            ):
                raise ValueError("Mismatched reader in outline study")
            report = score(folder, record)
            result["runs"][profile][name] = report
            print("Outline", profile, name, report["groups"]["fields"], report["groups"]["twins"], flush=True)
    dump(out / "results.json", result)
