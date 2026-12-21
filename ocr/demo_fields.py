"""Local demo adapters for the locked, CPU-only field readers. No paths from HTTP."""

import hashlib
import json
import math
from pathlib import Path
import re
import threading
import unicodedata

import cv2

from field_audit.bundle import load_bundle
from field_audit.engine import PythonEngine, source_pages
from field_audit.evidence import bounds, reconcile_lines
from field_audit.ledger import process_page
from field_audit.observe import valid_box
from field_audit.printed import Regions
from field_audit.provenance import check_engine, fingerprint, optional_heads
from field_audit.review import LABEL

EXAMPLES = Path(__file__).resolve().parent / "examples" / "field_distill"
KINDS = ("jp_line", "id", "amount", "date", "account")
PROFILE = "commercial_int8"
MAX_FIELDS = 128
MAX_PIXELS = 32_000_000
MAX_CROP_AREA = 4_000_000
MAX_JSON = 256 * 1024
# PDFium is shared by the request threads. Never overlap document lifetimes.
PDF_LOCK = threading.Lock()


def sample(name):
    if name not in ("print", "photo"):
        raise ValueError("見本を選び直してください")
    data = json.loads((EXAMPLES / "manifest.json").read_bytes())
    doc = next(d for d in data["documents"] if d["id"] == name)
    raw = (EXAMPLES / (name + ".png")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != doc["sha256"] or len(doc["pages"]) != 1:
        raise RuntimeError("見本が欄定義と一致しません")
    return raw, doc["pages"][0]


def pdf_count(raw):
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise ValueError("PDF の表示には pypdfium2 をインストールしてください") from None
    try:
        with PDF_LOCK, pdfium.PdfDocument(raw) as pdf:
            count = len(pdf)
    except pdfium.PdfiumError as exc:
        if exc.err_code == pdfium.raw.FPDF_ERR_PASSWORD:
            raise ValueError("パスワード保護された PDF には対応していません") from None
        raise ValueError("PDF を開けませんでした") from None
    if count < 1:
        raise ValueError("ページのない PDF です")
    return count


def render(raw, index, dpi):
    """Use the CLI pixel grid, including EXIF orientation and the PDF DPI cap."""
    if not raw.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8", b"%PDF-")):
        raise ValueError("指定欄OCRには PNG・JPEG・PDF をお使いください")
    with PDF_LOCK, source_pages(raw, dpi) as (count, read):
        if type(index) is not int or not 0 <= index < count:
            raise ValueError("指定のページがありません")
        image = read(index + 1)
    h, w = image.shape[:2]
    if h * w > MAX_PIXELS or max(h, w) > 16384:
        raise ValueError("画像が大きすぎます。長辺16,384画素、3,200万画素以内にしてください")
    return image


def preview(raw, index, dpi):
    ok, data = cv2.imencode(".png", render(raw, index, dpi), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("確認用画像を作成できませんでした")
    return data.tobytes()


def _key(k):
    return (type(k) is int and abs(k) < 2**53) or (
        isinstance(k, str) and 0 < len(k) <= 100 and k.isprintable() and bool(k.strip())
    )


def definition(data, index, width, height):
    if type(data) is not dict:
        raise ValueError("欄定義が必要です")
    for key, expected in (("width", width), ("height", height), ("number", index + 1)):
        if type(data.get(key)) is not int or data[key] != expected:
            raise ValueError("欄定義のページ番号または画像サイズが原本と一致しません")
    rotation = data.get("rotation", 0)
    if type(rotation) is not int or rotation not in (0, 90, 180, 270):
        raise ValueError("回転角度が不正です")
    fields = data.get("fields")
    if not isinstance(fields, list) or not 1 <= len(fields) <= MAX_FIELDS:
        raise ValueError(f"1ページに1～{MAX_FIELDS}欄を指定してください")
    page = dict(number=index + 1, width=width, height=height, rotation=rotation, fields=[])
    seen = set()
    total = 0
    for f in fields:
        if not isinstance(f, dict) or f.get("kind") not in KINDS:
            raise ValueError("欄の種類が不正です")
        name, box = f.get("id"), f.get("box")
        if not isinstance(name, str) or not _key(name) or name in seen:
            raise ValueError("欄IDの欠落または重複があります")
        seen.add(name)
        if not valid_box(box, width, height):
            raise ValueError("指定欄が画像の範囲外です")
        w, h = box[2] - box[0], box[3] - box[1]
        total += w * h
        if min(w, h) < 4 or w * h > MAX_CROP_AREA or total > MAX_PIXELS:
            raise ValueError("横書き1行の範囲を囲んでください。最小4画素、1欄400万画素までです")
        item = dict(id=name, kind=f["kind"], box=box)
        if "row" in f:
            if not _key(f["row"]):
                raise ValueError("行IDが不正です")
            item["row"] = f["row"]
        page["fields"].append(item)
    if "expected_rows" in data:
        rows = data["expected_rows"]
        if not isinstance(rows, list) or len(rows) > MAX_FIELDS:
            raise ValueError("期待行が不正です")
        page["expected_rows"] = []
        for row in rows:
            if not isinstance(row, dict) or not _key(row.get("id")):
                raise ValueError("期待行IDが不正です")
            names = row.get("fields")
            if not isinstance(names, list) or not all(isinstance(x, str) and _key(x) for x in names):
                raise ValueError("期待欄の一覧が不正です")
            page["expected_rows"].append(dict(id=row["id"], fields=names))
    return page


def _suggest_kind(text):
    # Hints for the operator, never substitute the previous transcription for a new reading.
    t = "".join(unicodedata.normalize("NFKC", text).split())
    if re.fullmatch(r"[0-9]{2,4}([./-])[0-9]{1,2}\1[0-9]{1,2}", t):
        return "date"
    if re.fullmatch(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?", t) and re.search(r"[.,+-]", t):
        return "amount"
    if re.fullmatch(r"[-0-9A-Z.,/+():%]+", t):
        return "id"
    return "jp_line"


def proposals(result, number):
    """Keep the geometric proposals separate from a declared field inventory."""
    side = bool(result.get("side"))
    rotation = 90 * int(side) + 180 * int(bool(result.get("up")))
    lines = reconcile_lines(result["lines"], side)
    w, h = result["w"], result["h"]
    fields = []
    area = 0
    for line in lines:
        # Table-only reads can straddle several cells. Use them for comparison, not as new boxes.
        if line.get("src") == "tab" or line.get("vert") or len(fields) == MAX_FIELDS:
            continue
        left, top, right, bottom = bounds(line["box"])
        x1, y1 = max(0, math.floor(left)), max(0, math.floor(top))
        x2, y2 = min(w, math.ceil(right)), min(h, math.ceil(bottom))
        a = (x2 - x1) * (y2 - y1)
        if min(x2 - x1, y2 - y1) < 4 or a > MAX_CROP_AREA or area + a > MAX_PIXELS:
            continue
        area += a
        fields.append(
            dict(id=f"line-{len(fields) + 1}", kind=_suggest_kind(line["text"]), box=[x1, y1, x2, y2])
        )
    return dict(number=number, width=w, height=h, rotation=rotation, fields=fields), len(lines) - len(fields)


class PageComparison:
    """Explicit opt-in only. Use the calibrated grid and profile, independent of the main page tab."""

    def __init__(self, threads):
        self.reader, self.risk, _ = load_bundle(
            PROFILE,
            fingerprint(PROFILE, True),
            optional_heads(PROFILE),
            threads,
            recheck=True,
            distilled=True,
        )
        self.engine = PythonEngine(PROFILE, table=True, threads=threads)

    def detect(self, image):
        result = self.engine.run({0: image})[0]
        check_engine(result, PROFILE, True)
        return result

    def compare(self, image, spec, result):
        audit = process_page(image, spec, result, self.reader, self.risk, review_amounts="all")
        if "model_calibration_mismatch" in audit["reasons"]:
            raise ValueError("照合モデルが校正時の構成と一致しません")
        # The UI has no authority to confirm entries. Only return evidence for comparison.
        return dict(
            profile=PROFILE,
            times=audit["times"],
            outside=len(audit["outside"]),
            fields=[
                {k: f.get(k) for k in ("id", "source_text", "candidate", "count_range", "reasons")}
                for f in audit["fields"]
            ],
        )


class FieldDemo:
    def __init__(self, threads=4, allow_comparison=True):
        self.threads = threads
        self.allow_comparison = allow_comparison
        self._lock = threading.Lock()
        self._printed = None
        self._comparison = None

    def read(self, raw, data, dpi=216):
        index = data["page"]
        compare, detect = data.get("compare", False), data.get("detect", False)
        if type(compare) is not bool or type(detect) is not bool:
            raise ValueError("照合方法が不正です")
        if detect and data.get("definition") is not None:
            raise ValueError("指定した欄を自動検出で置き換えることはできません")
        if (detect or compare) and not self.allow_comparison:
            raise ValueError("この起動設定ではページOCRとの照合は無効です")
        with self._lock:
            image = render(raw, index, dpi)
            h, w = image.shape[:2]
            omitted = 0
            if not detect:
                spec = definition(data.get("definition"), index, w, h)
            if detect or compare:
                if self._comparison is None:
                    self._comparison = PageComparison(self.threads)
                detected = self._comparison.detect(image)
                if detect:
                    spec, omitted = proposals(detected, index + 1)
            if self._printed is None:
                self._printed = Regions(self.threads, lines=True, retry=True)
            reader = self._printed
            page = reader(image, spec)
            run = dict(
                engine="field_audit.printed",
                threads=self.threads,
                retry_lines=True,
                dpi=dpi,
                readers=reader.readers.fingerprints,
                selector=reader.spec["selector"],
                line_review=reader.reviewer.models,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                automatic_boxes=detect,
                omitted=omitted,
            )
            response = dict(run=run, definition=spec, page=page)
            groups = [page]
            if compare or detect:
                response["comparison"] = self._comparison.compare(image, spec, detected)
                groups.append(response["comparison"])
            reasons = {r for group in groups for f in group["fields"] for r in f["reasons"]}
            response["labels"] = {r: LABEL.get(r, r) for r in sorted(reasons)}
            return response
