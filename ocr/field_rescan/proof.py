"""A separate examination with fresh OFL faces. No OCR output enters the renderer."""

import argparse
import hashlib
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from field_audit.evidence import norm
from field_audit.line_review import prepare_line
from field_distill.sources import checked, digest, dump, read_json
from field_distill.styles import get
from . import HERE, OCR, PROOF_FONTS

N = 1024
EMPTY = 128
SEED = 198194283
MODES = ("native", "tilted", "thermal", "wire", "recopy", "uneven")
WORDS = """輸出許可 実地確認 支給総額 未処理数 補助元帳 売却益 前受残高 記録媒体
備品費 棚卸数量 廃棄記録 総務課 情報部 課別内訳 回答書 時間単位 複写費用
旅費明細 検算結果 電信振替 照合番号 取消理由 口座振替 国内送金 発送内容
会計年度 登録区分 検査済 承認状況 入金区分 消込金額 預金種類 休業日
立替明細 別紙参照 入出庫 入庫伝票 空港利用 追加税額 編集担当 営業記録""".split()
KANA = """プリント ラベル テーブル コピー代 バス料金 スキャン カメラ グループ
パッケージ プラン ブラウザ スピーカー ペン先 ステープル ベルト パネル
ファイル コスト バックアップ アップロード キャビネット トナー サポート
ロール紙 ビル名 スタンプ ボタン ページ数 グレー レポート システム料
送りがな あて先 まとめ払い みなし額 お知らせ はがき かばん さしひき""".split()
NEAR = (
    "プブ",
    "ペベ",
    "ぽぼ",
    "パバ",
    "デテ",
    "カガ",
    "はば",
    "ツシ",
    "ソン",
    "ぺべ",
    "ろる",
    "へヘ",
    "口ロ",
    "一ー",
    "工エ",
    "力カ",
    "二ニ",
    "日目",
    "土士",
    "末未",
    "大小",
    "八ハ",
    "白自",
    "千万",
)
CODES = (
    "38",
    "O0",
    "71",
    "QO",
    "80",
    "95",
    "2Z",
    "69",
    "5S",
    "I1",
    "6G",
    "B8",
    ".,",
    "-+",
    ":.",
    "-一",
    "0O",
    "87",
    "46",
    "KX",
    "EF",
    "C0",
    "64",
    "UV",
)
PITCH = (15, 17, 19, 21, 23, 25, 28, 30)


def fonts(folder, download=False):
    spec = read_json(checked(HERE / "proof_fonts.lock.json", PROOF_FONTS))
    if len(spec["faces"]) != 4:
        raise ValueError("Unexpected reserved families")
    alphabet = (OCR / "models/line_print_only/chars.txt").read_text(encoding="utf8")
    train = read_json(OCR / "field_distill/styles.lock.json")
    trained = {x["sha256"] for x in train["faces"].values()}
    trained.update(x["sha256"] for x in read_json(OCR / "models/field_clean/fonts.json").values())
    result = {}
    for family, row in spec["faces"].items():
        if (
            row["usage"] != "diagnostic"
            or row["license"] != "OFL-1.1"
            or family in train["faces"]
            or row["sha256"] in trained
        ):
            raise ValueError("Unapproved diagnostic typeface")
        head = folder / family
        ofl = get(head / "OFL.txt", row["ofl"], spec["ref"], download)
        path = get(head / row["font"], row["sha256"], spec["ref"], download)
        with TTFont(path, lazy=True) as f:
            rights = f["name"].getDebugName(13) or ""
            cmap = f.getBestCmap()
            support = frozenset(c for c in alphabet if cmap.get(ord(c)))
        if (
            "SIL OPEN FONT LICENSE Version 1.1" not in ofl.read_text(encoding="utf8")
            or "SIL Open Font License" not in rights
            or "1.1" not in rights
            or len(support) != row["characters"]
        ):
            raise ValueError(f"Different license or coverage for {family}")
        result[family] = path, support
    return result


def sample(i, preview=False):
    # Both members of a matched pair get the same typographic and scan parameters.
    seed = SEED + (387113 if preview else 0)
    rng = random.Random(seed + i * 1777)
    family = i % 4
    size = PITCH[((i // 16) * 5 + (i // 16) // 8 + (i // 4 % 4) * 2 + family) % len(PITCH)]

    def prefix():
        return rng.choice(WORDS if rng.getrandbits(1) else KANA)

    if i >= N:
        return family, size, "blank", [("", v, "") for v in ("", "")]

    # Unique references, without relying on the evaluated reader's language vocabulary.
    def number(k):
        return str((500000 if preview else 240000) + ((2 * i + k) * 3751) % 199997)

    language = i // 4 % 4
    if language < 2:
        pair = []
        for k in (0, 1):
            left = prefix()
            right = rng.choice(("", "円", "件", "枚", "番", "点"))
            if language:
                code = rng.choice(("A", "B", "R", "KT", "Z", "帳")) + number(k)
                text = left + rng.choice(("-", "/", "・", ":", "")) + code + right
            else:
                amount = number(k)
                text = (
                    left
                    + rng.choice(("", ":", "", ":"))
                    + rng.choice(("-", "+", ""))
                    + amount[:3]
                    + ","
                    + amount[3:]
                    + right
                )
            pair.append((text, "", ""))
        return family, size, "ordinary", pair
    pos = (i // 16 + 5 * family) % len(NEAR)
    both = NEAR[pos] if language == 2 else CODES[pos]
    left, right = prefix(), number(0)
    if language == 2:
        left += rng.choice(("別", "外", "区", "表", "票"))
        right = rng.choice(("号", "日", "印", "表", "名")) + right
    else:
        left += right[:3]
        right = right[3:] + rng.choice(("円", "枚", "個"))
    return family, size, ("similar" if language == 2 else "code"), [(left, v, right) for v in both]


@lru_cache(maxsize=64)
def typeface(path, size):
    return ImageFont.truetype(path, 2 * size, layout_engine=ImageFont.Layout.BASIC)


def render(i, table, preview=False):
    fid, size, kind, parts = sample(i, preview)
    family = tuple(table)[fid]
    path, letters = table[family]
    font = typeface(path, size)
    if any(set("".join(p)) - letters for p in parts):
        raise ValueError("Unsupported glyph " + str([set("".join(p)) - letters for p in parts]))
    margin = max(7, round(size * 0.50))
    span = max(round(font.getlength(m)) for _, m, _ in parts)

    def advance(t):
        return round(font.getlength(t))

    width = max(advance(left) + span + advance(right) for left, _, right in parts) + 2 * margin
    if kind == "blank":
        width = size * (9 + i % 17)
    height = round(3.2 * size)
    for variant, (left, mark, right) in enumerate(parts):
        canvas = Image.new("L", (width, height), 255)
        draw = ImageDraw.Draw(canvas)
        y = round(2.32 * size)
        draw.text((margin, y), left, font=font, anchor="ls", fill=19)
        if mark:
            off = margin + advance(left)
            draw.text((off + (span - advance(mark)) // 2, y), mark, font=font, anchor="ls", fill=19)
            draw.text((off + span, y), right, font=font, anchor="ls", fill=19)
        a = np.asarray(canvas)
        if min(a[0].min(), a[-1].min(), a[:, 0].min(), a[:, -1].min()) != 255:
            raise ValueError("Letter clipping")
        if kind == "blank" and i % 3:
            draw.line([(0, 1), (width, 1)], fill=110, width=2)
            if variant:
                draw.line([(0, height - 2), (width, height - 2)], fill=110, width=2)
            a = np.asarray(canvas)
        clean = cv2.resize(a, ((width + 1) // 2, (height + 1) // 2), interpolation=cv2.INTER_AREA)
        yield (
            dict(
                group=i, variant=variant, text=left + mark + right, kind=kind, face=family, px=size, mark=mark
            ),
            clean,
        )


def scan(a, seed):
    """Independent delivery chain, including skew, local binarisation and lossy recapture."""
    rng = np.random.default_rng(seed)
    h, w = a.shape

    def jpeg(x):
        ok, raw = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(37, 76))])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)

    yield MODES[0], a
    slope = rng.uniform(-0.30, 0.30) * h
    matrix = np.float32([[1, 0, 0], [slope / w, 0.92, 0.04 * h - slope / 2]])
    tilted = cv2.warpAffine(a, matrix, (w, h), borderValue=255, flags=cv2.INTER_CUBIC)
    yield MODES[1], jpeg(tilted)
    sh = int(rng.integers(15, 24))
    sw = round(w * int(rng.integers(60, 89)) * 0.01)
    flat = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA)
    flat = cv2.GaussianBlur(flat, (3, 3), float(rng.uniform(0.25, 0.58)))
    heat = cv2.adaptiveThreshold(
        flat,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        int(rng.choice([9, 13, 17])),
        int(rng.integers(11, 32)),
    )
    yield MODES[2], cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
    f = cv2.resize(a, (round(w * 0.74), max(13, round(h * 0.53))), interpolation=cv2.INTER_AREA)
    cutoff = rng.uniform(134, 192) + rng.normal(0, 4, (len(f), 1))
    mono = 255 * (f > cutoff).astype(np.uint8)
    wire = cv2.resize(mono, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    yield MODES[3], wire
    second = cv2.resize(
        wire, (max(1, round(w * 0.61)), max(1, round(h * 0.77))), interpolation=cv2.INTER_AREA
    )
    second = jpeg(np.uint8(0.69 * second + 34))
    yield MODES[4], cv2.resize(second, (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.indices((h, w), dtype=np.float32)
    soft = np.cos(2 * np.pi * (xx / (0.92 * w) + 0.26 * yy / h + rng.random()))
    shade = 178 + 38 * soft + rng.normal(0, 3, (h, w))
    dim = shade - (255 - a) * rng.uniform(0.31, 0.62)
    yield MODES[5], jpeg(np.clip(dim, 0, 255).astype(np.uint8))


def originals(jp):
    """Retrospective exclusion only. No training or selection can see this function's output."""
    from field_distill import jp_marks
    from field_distill.ink_grid import read_sources

    _, records = read_sources(jp)
    training = [*records[0], *records[1], *records[2]]
    if len(training) != 196608:
        raise ValueError("Unexpected source ledger")
    texts = {norm(r["text"]) for r in training}
    hashes = {r["clean_sha256"] for r in training}
    paired, pixels, _ = jp_marks.audit(jp, training)
    texts.update(paired)
    hashes.update(pixels)
    for name in ("newprint", "newstyles"):
        pin = read_json(OCR / "field_distill" / (name + ".lock.json"))["sha256"]
        label = read_json(checked(jp / name / "input.json", pin))
        hashes.update(x["clean_sha256"] for x in read_json(checked(jp / name / "views.json", label["views"])))
    for name in ("dev", "widths_dev", "exam", "widths_exam", "slots_exam"):
        for r in read_json(jp / name / "manifest.json")["rows"]:
            if r["text"]:
                texts.add(norm(r["text"]))
                if "clean_sha256" in r:
                    hashes.add(r["clean_sha256"])
    for name in ("forms_dev", "forms_exam"):
        for row in read_json(jp / name / "truth.json").values():
            texts.update(norm(t) for k, t in row["fields"].items() if k.endswith("jp_line") and t)
    return texts, hashes


def frozen(root):
    from .development import compare, SELECTION
    from .readers import inventory

    path = root / "separate" / "choice.json"
    spec = read_json(path)
    if spec["code"] != {p.name: digest(p) for p in sorted(HERE.glob("*.py"))}:
        raise ValueError("Code changed during the independent comparison")
    checked(root / "jp" / "selection-frozen.json", SELECTION)
    if (
        spec["selection"] != SELECTION
        or spec["readers"] != inventory(root)
        or spec["chosen"] != compare(spec["results"])
        or set(spec["results"]) != set(spec["readers"])
    ):
        raise ValueError("Frozen rescan selection differs")
    return spec


def generate(root):
    cv2.setNumThreads(1)
    folder = root / "separate"
    frozen(root)
    table = fonts(folder / "proof_fonts")
    prior, hashes = originals(root / "jp")
    out = folder / "proof"
    out.mkdir(exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError("Proof already generated")
    labels = set()
    ties = []
    entries = []
    for i in range(N + EMPTY):
        first = {}
        for meta, im in render(i, table):
            t = norm(meta["text"])
            if i < N:
                if not t or t in prior or t in labels:
                    raise ValueError("Non-unique proof label")
                labels.add(t)
            for j, (mode, raster) in enumerate(scan(im, SEED + i * 71)):
                file = out / f"{i:04d}-{meta['variant']}-{mode}.png"
                if j >= len(MODES) or mode != MODES[j]:
                    raise ValueError("Unexpected scan order")
                ok, raw = cv2.imencode(".png", raster)
                if not ok:
                    raise ValueError("Could not encode proof image")
                if file.exists():
                    if file.read_bytes() != raw.tobytes():
                        raise ValueError("Changed partial proof set")
                else:
                    with file.open("xb") as f:
                        f.write(raw.tobytes())
                key = hashlib.sha256(prepare_line(raster).tobytes()).hexdigest()
                if t and key in hashes:
                    raise ValueError("Repeated training bitmap")
                if meta["variant"] == 0:
                    first[mode] = key
                elif t and key == first[mode]:
                    # Legitimate ties stay in the denominator, including identical glyph designs.
                    ties.append(dict(group=i, mode=mode, kind=meta["kind"]))
                entries.append(dict(**meta, path=file.name, mode=mode, sha256=digest(file), input=key))
    if len(labels) != 2 * N or len(entries) != 2 * (N + EMPTY) * len(MODES):
        raise ValueError("Incomplete proof distribution")
    dump(
        out / "manifest.json",
        dict(
            selection=digest(folder / "choice.json"),
            fonts=PROOF_FONTS,
            labels=len(labels),
            excluded=len(prior),
            ties=ties,
            rows=entries,
        ),
    )
    print("Independent proof", len(labels), len(entries), "ties", len(ties), digest(out / "manifest.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--download", action="store_true", help="Only fetch the reserved verified font files")
    args = p.parse_args()
    if args.download:
        print(list(fonts(args.root / "separate/proof_fonts", True)))
    else:
        generate(args.root)
