"""Synthetic Japanese audit lines. Build training pairs without importing any user document or OCR output."""

import argparse
import multiprocessing as mp
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import ImageFont

from field_audit.image import MODEL
from field_audit.synth import fonts

from .degrade import MODES, lost_glyphs, simulate
from .paper import load_bank
from .sources import FONTS_SHA, checked, digest, dump, read_json

HERE = Path(__file__).resolve().parent
PARENT = MODEL.with_name("h1_clean")
PINS = {
    "chars.txt": "5bc71f64e6c83ba8910bbce81cb03f194163b1583e395cb3a65d3f68a911ad62",
    "line_body.onnx": "ac7630ef6a4f460fc680b2bf073d886f2a646fb7047510a90fbac2ecc78b5f05",
    "line_head.npz": "97b6ec9d76299f8943f8a1162a908fbc2a1f6afa3c4ec206609c624ad641e29a",
}
SEEDS = {"train": 1122051, "dev": 2371809, "exam": 3224217}
SIZES = {"train": 32768, "dev": 512, "exam": 3072}
W, H = 352, 32
TRAIN_TYPE = np.dtype(
    [("clean", "u1", (H, W)), ("paper", "u1", (H, W)), ("uniform", "u1", (H, W)), ("ok", "?", 2)]
)
HOLD = {
    "dev": ("HinaMincho-Regular.ttf", "SawarabiGothic-Regular.ttf"),
    "exam": ("ShipporiMincho-Regular.ttf", "IBMPlexSansJP-Regular.ttf"),
}
# Separate vocabularies and seeds. No external text, language-model completions or copied transactions.
TITLES = {
    "train": """売上金額 入金明細 発注先 請求日 単価 部門番号 送り先 仕訳内容 管理部 番号
    値引き 消費税 小計 預り金 購入者 売掛金 有効期限 受取額 売上高 税込
    月次報告 商品名 仕入合計 本社営業 受付担当 東京支店 普通預金 確認印 不足分
    伝票番号 取引先 明細表 入金予定 在庫数量 出荷済 送料 配送料 振込手数料 工事代
    サービス 契約 更新料 交通費 宿泊費 立替経費 振替先 差引残高 請求書
    備考 書類保管 作業時間 仕入先 印刷代 事務用品 貸方 借方 電気料 締め日""",
    "dev": """期中合計 一括支払 運送会社 登録番号 納品予定 経費精算 事業者 得意先 口座名
    普通口座 倉庫保管 返品金額 電話料金 完了日 担当課 サンプル 監査対象 件数""",
    "exam": """注文番号 取引日 納付金額 支払期限 調査票 残高確認 消耗品費 受領日 課税区分
    保守料 依頼人 現金出納 領収金額 資料名 窓口 北支店 品目数 承認者 売上原価
    繰越額 当月分 申請先 手形番号 見積価格 清算済 合計欄 内訳書 買掛金
    添付資料 受注数量 入庫日 保険料 銀行口座 社内利用 通信費""",
}
SUFFIXES = {
    "train": "本店 営業所 支店 担当 へ振込 で受取 済 予定 から発送 未処理 の合計 は別紙を参照 様 合同会社",
    "dev": "営業部 まで有効 を確認 当日 振込済み 御中 管理課 で保管",
    "exam": "支社 工場 資材課 から入荷 納品済み への支出 を再確認 株式会社 別途 までに提出",
}


def parent():
    for file, pin in PINS.items():
        checked(PARENT / file, pin)
    return (PARENT / "chars.txt").read_text(encoding="utf-8")


def faces(split):
    chars = parent()
    checked(MODEL / "fonts.json", FONTS_SHA)
    approved = {}
    for path in fonts():
        name = Path(path).name
        with TTFont(path, lazy=True) as f:
            cmap = f.getBestCmap()
            available = "".join(c for c in chars if cmap.get(ord(c)) and c not in "□")
            if all(c in available for c in "あア漢字日円"):
                approved[name] = (path, available)
    reserved = {n for values in HOLD.values() for n in values}
    if not reserved <= set(approved):
        raise ValueError("Missing held-out typeface")
    return {
        name: entry for name, entry in approved.items() if name not in reserved or name in HOLD.get(split, ())
    }


def phrase(split, rng, chars, random_text=None):
    if random_text is None:
        random_text = rng.random() < 0.38
    if random_text:
        left = "".join(rng.choices(chars[60:], k=rng.randint(3, 11)))
        return left + rng.choice(("", str(rng.randrange(1000)), rng.choice("「」、。」"))), "random"

    def choose(words):
        return rng.choice([word for word in words[split].split() if set(word).issubset(chars)])

    date = f"{rng.randint(1995, 2051)}年{rng.randint(1, 12)}月{rng.randint(1, 28)}日"
    amount = f"{rng.randint(20, 9999999):,}円"
    code = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=rng.randint(1, 3)))
    code += rng.choice(("", "-", "/")) + str(rng.randint(10, 999999))
    title = choose(TITLES)
    extra = choose(SUFFIXES)
    tail = rng.choice((date, code, code, amount, amount, extra, extra, choose(TITLES)))
    return title + rng.choice(("", "", ":", "・")) + tail, "form"


@lru_cache(maxsize=32)
def face(path):
    return ImageFont.truetype(path, 40, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=65536)
def glyph(path, ch):
    f = face(path)
    mask, (x, y) = f.getmask2(ch, mode="L", anchor="ls")
    im = np.asarray(mask, dtype=np.uint8).reshape(mask.size[::-1])
    left, top, width, height = cv2.boundingRect(im)
    return im[top : top + height, left : left + width], x + left, y + top, round(f.getlength(ch))


def render(path, text, rng):
    # Keep a common baseline even for dots, punctuation and small kana.
    parts = []
    pos, spacing = 0, rng.choice((0, 0, 0, 1, 2, 3))
    for ch in text:
        ink, left, top, width = glyph(path, ch)
        if not ink.size:
            return None
        parts.append((ink, pos + left, top))
        pos += width + spacing
    x0 = min(x for _, x, _ in parts)
    y0 = min(y for _, _, y in parts)
    bw = max(x + a.shape[1] for a, x, _ in parts) - x0
    bh = max(y + a.shape[0] for a, _, y in parts) - y0
    pixels = np.zeros((bh, bw), np.uint8)
    boxes = []
    for im, x, y in parts:
        x, y = x - x0, y - y0
        x1, y1 = x + im.shape[1], y + im.shape[0]
        np.maximum(pixels[y:y1, x:x1], im, out=pixels[y:y1, x:x1])
        boxes.append([x, y, x1, y1])
    h = rng.randint(19, 28)
    w = min(W - 14, max(18, round(bw * h / bh * rng.uniform(0.82, 1.12))))
    margin, offset = rng.randint(3, 8), rng.randint(1, H - h - 1)
    h_native = rng.randint(14, 34)
    w_native = max(10, round(w * h_native / h))
    native = cv2.resize(pixels, (w_native, h_native), interpolation=cv2.INTER_AREA)
    pixels = cv2.resize(native, (w, h), interpolation=cv2.INTER_CUBIC)
    a = np.full((H, W), 255, np.uint8)
    a[offset : offset + h, margin : margin + w] = 255 - pixels
    rects = np.rint(np.asarray(boxes) * [w / bw, h / bh, w / bw, h / bh]).astype(int)
    rects += [margin, offset, margin, offset]
    if lost_glyphs(a, 255 - a, rects):
        return None
    return a, rects


def original(split, i, table):
    rng = random.Random(SEEDS[split] + i)
    unseen = split != "train" and bool(i % 2)
    choices = [k for k in table if (k in HOLD.get(split, ())) == unseen]
    name = rng.choice(choices)
    path, chars = table[name]
    for _ in range(100):
        text, kind = phrase(split, rng, chars, random_text=None if split == "train" else i % 4 >= 2)
        if not set(text).issubset(chars) or len(text) > 19:
            continue
        line = render(path, text, rng)
        if line is not None:
            return (*line, dict(text=text, face=name, style="held" if unseen else "seen", kind=kind))
    raise ValueError("No readable original")


def init(folder, table, bank):
    global _array, _faces, _paper
    cv2.setNumThreads(1)
    _array = np.load(folder / "lines.npy", allow_pickle=False, mmap_mode="r+")
    _faces, _paper = table, bank


def build_pair(i):
    clean, boxes, meta = original("train", i, _faces)
    row = _array[i]
    row["clean"] = clean
    mode = MODES[i % len(MODES)]
    meta["mode"] = mode
    for j, name in enumerate(("paper", "uniform")):
        material = _paper[(37 * i) % len(_paper)] if j == 0 else None
        damaged, signal = simulate(clean, mode, SEEDS["train"] * 23 + i, material)
        row[name] = damaged
        row["ok"][j] = not lost_glyphs(clean, signal, boxes)
    meta["clean_sha256"] = sha_pixels(clean)
    return meta


def sha_pixels(line):
    import hashlib

    return hashlib.sha256(line.tobytes()).hexdigest()


def build(folder, workers):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    table = faces("train")
    folder.mkdir(parents=True, exist_ok=True)
    n = SIZES["train"]
    paper = read_json(HERE / "paper.lock.json")["sha256"]
    bank = load_bank(HERE / "material_bank", paper)
    path = folder / "lines.npy"
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=TRAIN_TYPE, shape=(n,))
    with mp.Pool(workers, initializer=init, initargs=(folder, table, bank)) as pool:
        rows = list(pool.imap(build_pair, range(n), chunksize=96))
    arr.flush()
    good = arr["ok"].sum(0).tolist()
    metadata = dict(
        fonts_sha256=FONTS_SHA,
        faces=list(table),
        paper=paper,
        parent=PINS,
        sha256=digest(path),
        seed=SEEDS["train"],
        lines=n,
        legible=good,
        unique=len({r["clean_sha256"] for r in rows}),
        distribution=Counter(r["kind"] for r in rows),
    )
    dump(folder / "originals.json", rows)
    metadata["labels"] = digest(folder / "originals.json")
    dump(folder / "input.json", metadata)
    print(metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    build(args.folder, args.workers)
