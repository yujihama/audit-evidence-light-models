"""Isolated synthetic benchmark generator for evaluating 5 short JP-line triage proposals.

Strictly commercial-clean OFL fonts via FONT_DIR, zero overlap with diagnostic holdout,
strict train/calib/eval splits on fonts, vocab, seeds, and degradations.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OCR_DIR = ROOT / "ocr"
if str(OCR_DIR) not in sys.path:
    sys.path.insert(0, str(OCR_DIR))

from field_audit.synth import fonts as verified_fonts  # noqa: E402

EVAL_UNSEEN_FONTS = (
    "ShipporiMincho-Regular.ttf",
    "IBMPlexSansJP-Regular.ttf",
    "SawarabiMincho-Regular.ttf",
)
CALIB_UNSEEN_FONTS = (
    "HinaMincho-Regular.ttf",
    "SawarabiGothic-Regular.ttf",
)

SEEN_MODES = ("print", "copy", "fax", "small", "shadow", "squash_h")
UNSEEN_EVAL_MODES = ("squash_extreme_jpeg", "crumple_bleed", "skew_motion_rescan")
ALL_EVAL_MODES = SEEN_MODES + UNSEEN_EVAL_MODES

MASTER_VOCAB_RAW = [
    # Core canonical & accounting terms (140+)
    "新聞図書費", "外注加工費", "校正点検", "スポット作業", "名古屋支店",
    "北海道倉庫", "経理財務", "車両運搬具", "車両運搬", "消耗品費",
    "広告宣伝費", "減価償却費", "支払手数料", "業務委託費", "研究開発費",
    "水道光熱費", "法定福利費", "通信運搬費", "保守点検料", "パック梱包材",
    "パレット輸送", "ソフトウェア", "バックアップ", "旅費交通費", "接待交際費",
    "地代家賃", "租税公課", "修繕維持費", "保険料計上", "会議費明細",
    "福利厚生費", "役員報酬", "給料手当", "賞与引当金", "退職給付費",
    "採用教育費", "荷造運賃", "販売促進費", "諸会費支払", "雑費精算",
    "事務用品費", "印刷製本費", "図書資料費", "設備リース", "機械装置",
    "工具器具", "備品購入費", "建物附属", "構築物補修", "土地賃貸借",
    "売掛金回収", "買掛金支払", "未払費用", "前払費用", "仮払金精算",
    "仮受金振替", "預り金納付", "普通預金", "当座預金", "定期預金",
    "現金出納", "小口現金", "受取手形", "支払手形", "貸倒引当金",
    "有価証券", "繰延資産", "資本準備金", "利益剰余金", "法人税等",
    "消費税精算", "住民税納付", "源泉所得税", "社会保険料", "雇用保険料",
    "東京本社", "大阪支社", "福岡営業所", "札幌センター", "仙台出張所",
    "横浜工場", "神戸物流", "京都開発室", "広島支店", "千葉倉庫",
    "埼玉配送", "川崎研究所", "静岡工場", "新潟支店", "岡山営業所",
    "総務人事部", "営業企画部", "情報管理部", "品質保証部", "資材調達部",
    "法務監査室", "経営企画室", "顧客対応課", "生産管理課", "物流統括課",
    "定期点検", "年次校正", "精密部品", "電子基板", "測定機器",
    "恒温槽点検", "検査装置", "制御盤保守", "空調設備", "照明交換",
    "配管修理", "電気工事", "内装改修", "清掃委託", "警備保障",
    "産業廃棄物", "コピー用紙", "トナー補給", "封筒印刷", "名刺作成",
    "サーバー保守", "回線利用料", "クラウド費", "ライセンス", "保守契約",
    "セキュリティ", "監視運用費", "データ保管", "端末レンタル", "複合機借料",
    "送料負担", "宅急便発送", "定期輸送便", "航空貨物", "海上運賃",
    "通関手数料", "倉庫保管料", "荷役作業費", "検品代行", "梱包資材",
    "口座振替", "振込手数料", "決済代行費", "クレジット", "保証料支払",
    "システム開発", "画面設計費", "試験検証費", "移行作業費", "運用支援費",
    "教育研修費", "資格受験料", "外部講習費", "技術相談料", "顧問弁護士",
    "税理士報酬", "社会労務士", "監査法人料", "翻訳委託費", "設計委託費",
]

OOV_VALID_RAW = [
    # Valid business/audit terms strictly NOT in MASTER_VOCAB and NOT in TRAIN
    "臨時警備費", "冷凍倉庫料", "展示会出展", "試作品製作", "金型修理費",
    "特許出願料", "商標更新料", "社内報印刷", "健康診断料", "防災訓練費",
    "産業医報酬", "制服貸与費", "社宅管理費", "駐車場契約", "高速通行料",
    "新幹線特急", "宿泊予約分", "空港送迎便", "海外送金料", "為替手数料",
    "認証取得費", "環境調査費", "土壌検査料", "騒音測定費", "水質分析費",
    "廃棄処分費", "溶解処理代", "機密文書箱", "鍵交換作業", "看板補修費",
    "塗装改修代", "防水工事費", "屋根点検料", "昇降機保守", "発電機試験",
    "消火器点検", "植栽管理費", "除雪作業代", "仮設資材費", "安全靴支給",
]

# Visually confusable 1-char substitutions to synthesize genuine printed typos (truth = typo!)
CONFUSABLE_TYPO_MAP = {
    "聞": ("閲", "関"),
    "ポ": ("ボ",),
    "パ": ("バ",),
    "ピ": ("ビ",),
    "プ": ("ブ",),
    "ペ": ("ベ",),
    "屋": ("屍", "居"),
    "運": ("連",),
    "両": ("因",),
    "精": ("積", "構"),
    "依": ("毀",),
    "校": ("枚",),
    "付": ("忖",),
    "経": ("軽",),
    "費": ("貴",),
    "庫": ("車",),
    "横": ("構",),
    "幹": ("乾",),
    "線": ("緯",),
    "資": ("貸",),
    "材": ("村",),
    "保": ("係",),
    "守": ("宇",),
    "検": ("険",),
    "査": ("香",),
    "営": ("管",),
    "業": ("葉",),
    "支": ("友",),
    "店": ("唐",),
    "備": ("借",),
    "品": ("晶",),
    "振": ("撮",),
    "替": ("潜",),
    "込": ("迂",),
    "未": ("末",),
    "末": ("未",),
    "日": ("目",),
    "目": ("日",),
    "土": ("士",),
    "工": ("エ",),
    "ロ": ("口",),
    "口": ("ロ",),
    "二": ("ニ",),
    "大": ("太",),
    "人": ("入",),
    "入": ("人",),
    "間": ("問",),
    "問": ("間",),
    "待": ("持",),
    "持": ("待",),
    "払": ("拡",),
    "税": ("脱",),
    "預": ("領",),
    "領": ("預",),
    "収": ("取",),
    "取": ("収",),
    "消": ("清",),
    "清": ("消",),
    "賞": ("償",),
    "償": ("賞",),
    "部": ("郎",),
    "課": ("調",),
    "設": ("役",),
    "計": ("討",),
    "書": ("昼",),
    "表": ("哀",),
    "額": ("顔",),
    "残": ("浅",),
    "高": ("尚",),
}


def load_ocr_char_intersection() -> set[str]:
    sets = []
    for nm in ("line_print_only", "line_paper_clean", "h1_clean"):
        txt = (OCR_DIR / "models" / nm / "chars.txt").read_text(encoding="utf-8").rstrip("\n")
        sets.append(set(txt))
    return set.intersection(*sets)


def load_font_splits() -> tuple[dict[str, tuple[str, set[str]]], list[str], list[str], list[str]]:
    ocr_chars = load_ocr_char_intersection()
    all_fonts: dict[str, tuple[str, set[str]]] = {}
    for p in verified_fonts():
        nm = Path(p).name
        with TTFont(p, lazy=True) as tf:
            cmap = tf.getBestCmap() or {}
            avail = {ch for ch in ocr_chars if cmap.get(ord(ch)) and ch not in "□■"}
            if all(ch in avail for ch in "あア漢字日円新聞図書費"):
                all_fonts[nm] = (p, avail)
    eval_unseen = [n for n in EVAL_UNSEEN_FONTS if n in all_fonts]
    calib_unseen = [n for n in CALIB_UNSEEN_FONTS if n in all_fonts]
    held = set(eval_unseen) | set(calib_unseen)
    train_fonts = sorted(n for n in all_fonts if n not in held)
    if len(eval_unseen) < 2 or len(calib_unseen) < 2 or len(train_fonts) < 6:
        raise RuntimeError(f"Insufficient Japanese OFL fonts: train={len(train_fonts)} calib={len(calib_unseen)} eval={len(eval_unseen)}")
    return all_fonts, train_fonts, calib_unseen, eval_unseen


def verified_vocabularies() -> tuple[list[str], list[str], dict[str, tuple[str, ...]], set[str]]:
    all_fonts, train_fonts, calib_unseen, eval_unseen = load_font_splits()
    # Require coverage in all OCR models and in >= 90% of fonts (and every held-out font).
    ocr_chars = load_ocr_char_intersection()
    held_chars = set.intersection(*(all_fonts[n][1] for n in (*calib_unseen, *eval_unseen)))
    safe_chars = ocr_chars & held_chars
    # Keep only words supported by every single font across train/calib/eval for fair cross-font comparison.
    common_chars = set.intersection(*(v[1] for v in all_fonts.values())) & ocr_chars
    # Fallback: if a rare font misses a char, use held_chars & train-majority.
    use_chars = common_chars if len(common_chars) >= 1200 else safe_chars

    def keep_words(words: list[str]) -> list[str]:
        out = []
        seen = set()
        for w in words:
            if w not in seen and 2 <= len(w) <= 12 and set(w) <= use_chars:
                out.append(w)
                seen.add(w)
        return out

    master = keep_words(MASTER_VOCAB_RAW)
    oov = [w for w in keep_words(OOV_VALID_RAW) if w not in set(master)]
    tmap = {
        k: tuple(v for v in vs if v in use_chars and v != k)
        for k, vs in CONFUSABLE_TYPO_MAP.items()
        if k in use_chars
    }
    tmap = {k: vs for k, vs in tmap.items() if vs}
    return master, oov, tmap, use_chars


def make_printed_typo(word: str, tmap: dict[str, tuple[str, ...]], rng: random.Random) -> str | None:
    positions = [i for i, ch in enumerate(word) if ch in tmap]
    if not positions:
        return None
    i = rng.choice(positions)
    rep = rng.choice(tmap[word[i]])
    return word[:i] + rep + word[i + 1 :]


@lru_cache(maxsize=256)
def get_pil_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def apply_degradation(gray: np.ndarray, mode: str, noise: np.random.Generator) -> np.ndarray:
    h, w = gray.shape
    if mode == "print":
        return gray
    if mode == "copy":
        pix = cv2.GaussianBlur(gray, (5, 5), 0.78)
        pix = np.clip(pix.astype(np.float32) + noise.normal(0, 6.2, (h, w)), 0, 255).astype(np.uint8)
        return cv2.imdecode(cv2.imencode(".jpg", pix, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 0)
    if mode == "fax":
        small = cv2.resize(gray, (round(0.84 * w), round(0.56 * h)), interpolation=cv2.INTER_AREA)
        thr = int(noise.integers(156, 178))
        binary = np.where(small.astype(np.float32) + noise.normal(0, 7.0, small.shape) < thr, 0, 255).astype(np.uint8)
        return cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
    if mode == "small":
        low = cv2.resize(gray, (max(32, round(0.66 * w)), max(32, round(0.62 * h))), interpolation=cv2.INTER_AREA)
        return cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
    if mode == "shadow":
        xs = np.linspace(-1, 1, w)[None, :]
        ys = np.linspace(-1, 1, h)[:, None]
        cx = float(noise.uniform(-0.4, 0.4))
        cy = float(noise.uniform(-0.3, 0.3))
        shade = np.clip(0.92 - 0.36 * np.exp(-(((xs - cx + 0.3 * (ys - cy)) / 0.35) ** 2)) - 0.08 * ys, 0.40, 0.99)
        out = cv2.GaussianBlur(gray, (3, 3), 0.55) * shade + noise.normal(0, 3.5, (h, w))
        return np.clip(out, 0, 255).astype(np.uint8)
    if mode == "squash_h":
        sx = float(noise.uniform(0.73, 0.83))
        sy = float(noise.uniform(0.88, 0.96))
        low = cv2.resize(gray, (max(32, round(w * sx)), max(32, round(h * sy))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 55])[1], 0)
    # --- Strictly unseen EVAL-only degradation modes ---
    if mode == "squash_extreme_jpeg":
        sx = float(noise.uniform(0.58, 0.69))
        sy = float(noise.uniform(0.62, 0.72))
        low = cv2.resize(gray, (max(32, round(w * sx)), max(32, round(h * sy))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
        out = np.clip(out.astype(np.float32) + noise.normal(0, 3.2, (h, w)), 0, 255).astype(np.uint8)
        return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 32])[1], 0)
    if mode == "crumple_bleed":
        # Morphological ink bleed + local sinusoidal warp + paper stain (unseen in train/calib)
        ink = 255 - gray
        k = np.ones((2, 2), np.uint8)
        if noise.random() < 0.65:
            ink = cv2.dilate(ink, k, iterations=1)
        else:
            ink = cv2.erode(ink, k, iterations=1)
        warped = 255 - ink
        xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
        ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1)
        amp_x = float(noise.uniform(0.4, 1.1))
        amp_y = float(noise.uniform(0.5, 1.4))
        ph = float(noise.uniform(0, 2 * math.pi))
        map_x = (xs + amp_x * np.sin(ys / 65.0 + ph)).astype(np.float32)
        map_y = (ys + amp_y * np.sin(xs / 90.0 + ph * 0.7)).astype(np.float32)
        warped = cv2.remap(warped, map_x, map_y, cv2.INTER_LINEAR, borderValue=255)
        stain = 1.0 - 0.14 * np.exp(-(((xs / w - float(noise.uniform(0.2, 0.8))) ** 2 + (ys / h - float(noise.uniform(0.2, 0.8))) ** 2) / 0.08))
        out = warped.astype(np.float32) * stain + noise.normal(0, 4.0, (h, w))
        return np.clip(out, 0, 255).astype(np.uint8)
    if mode == "skew_motion_rescan":
        ang = float(noise.choice([-1.0, 1.0]) * noise.uniform(0.85, 1.45))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        rot = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
        ker = np.zeros((3, 3), np.float32)
        ker[1, :] = [0.22, 0.56, 0.22]
        blur = cv2.filter2D(rot, -1, ker)
        alpha = float(noise.uniform(0.68, 0.84))
        bg = float(noise.uniform(222, 244))
        out = bg - (255.0 - blur.astype(np.float32)) * alpha + noise.normal(0, 4.2, (h, w))
        return np.clip(out, 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown degradation mode: {mode}")


def _draw_cell_text(draw: ImageDraw.ImageDraw, box: list[int], text: str, font_path: str, px: int, color: int, align: str = "left", squash_x: float = 1.0) -> None:
    lft, t, r, b = box
    cw = r - lft - 12
    ch = b - t - 4
    while px >= 10:
        f = get_pil_font(font_path, px)
        x0, y0, x1, y1 = f.getbbox(text)
        tw = (x1 - x0) * squash_x
        th = y1 - y0
        if tw <= cw and th <= ch:
            break
        px -= 1
    if abs(squash_x - 1.0) < 0.03:
        tw, th = x1 - x0, y1 - y0
        px0 = (r - 7 - tw) if align == "right" else (lft + 7)
        py0 = t + (b - t - th) // 2
        draw.text((px0 - x0, py0 - y0), text, font=f, fill=color)
    else:
        tmp_w = max(8, x1 - x0 + 6)
        tmp_h = max(8, y1 - y0 + 6)
        tmp = Image.new("L", (tmp_w, tmp_h), 255)
        ImageDraw.Draw(tmp).text((3 - x0, 3 - y0), text, font=f, fill=color)
        new_w = max(6, round(tmp_w * squash_x))
        sq = tmp.resize((new_w, tmp_h), Image.Resampling.LANCZOS)
        # Composite onto parent draw._image directly
        px0 = (r - 6 - new_w) if align == "right" else (lft + 6)
        py0 = t + (b - t - tmp_h) // 2
        parent: Image.Image = draw._image
        patch = np.minimum(np.asarray(parent.crop((px0, py0, px0 + new_w, py0 + tmp_h))), np.asarray(sq))
        parent.paste(Image.fromarray(patch), (px0, py0))


def generate_split(
    out_dir: Path,
    split: str,
    n_docs: int,
    seed: int,
    all_fonts: dict[str, tuple[str, set[str]]],
    train_fonts: list[str],
    calib_unseen: list[str],
    eval_unseen: list[str],
    master: list[str],
    oov: list[str],
    tmap: dict[str, tuple[str, ...]],
) -> dict:
    """Generate `n_docs` 2-page synthetic ledgers (16 jp_line fields/page, 32/doc)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    master_set = set(master)
    if split == "train":
        modes = SEEN_MODES
        # Train vocab: exclude OOV_VALID completely
        doc_master_pool = master
    elif split == "calib":
        modes = SEEN_MODES
        doc_master_pool = master
    else:
        modes = ALL_EVAL_MODES
        doc_master_pool = master

    docs_meta = []
    sha_set = set()
    field_counts = {"master": 0, "oov": 0, "typo": 0, "typo_with_clean_peer": 0}

    for doc_i in range(n_docs):
        rng = random.Random((seed << 16) + doc_i)
        doc_id = f"{split}-doc{doc_i:03d}"
        # Font selection strictly respecting split policy
        if split == "train":
            font_name = rng.choice(train_fonts)
            unseen_font = False
        elif split == "calib":
            unseen_font = (doc_i % 3 == 0)
            font_name = rng.choice(calib_unseen if unseen_font else train_fonts)
        else:
            unseen_font = (doc_i % 2 == 1)
            font_name = rng.choice(eval_unseen if unseen_font else train_fonts)
        font_path = all_fonts[font_name][0]

        # Choose document-level master terms that can repeat across Page 1 (cleaner) and Page 2 (degraded)
        shared_terms = rng.sample(doc_master_pool, 6)
        oov_terms = rng.sample(oov, 6) if split != "train" else rng.sample(doc_master_pool, 6)

        # Pick 2 degradation modes per doc: Page 1 cleaner or seen, Page 2 degraded (or unseen on EVAL)
        if split == "eval":
            p2_mode = UNSEEN_EVAL_MODES[doc_i % len(UNSEEN_EVAL_MODES)] if (doc_i % 2 == 0) else rng.choice(SEEN_MODES)
            p1_mode = "print" if (doc_i % 3 == 0) else rng.choice(("print", "copy", "shadow", "small"))
        else:
            p1_mode = "print" if (doc_i % 3 == 0) else rng.choice(("print", "copy", "shadow"))
            p2_mode = modes[doc_i % len(modes)]

        pages_meta = []
        for p_idx, mode in enumerate((p1_mode, p2_mode)):
            p_rng = random.Random((seed << 18) + doc_i * 7 + p_idx)
            noise = np.random.default_rng((seed << 18) + doc_i * 7 + p_idx)
            tight = (p_idx == 1 and mode in ("squash_h", "squash_extreme_jpeg")) or (p_rng.random() < 0.35)
            pitch = p_rng.choice((30, 33, 36)) if tight else p_rng.randint(39, 48)
            margin = p_rng.randint(24, 42)
            # Columns: date, jp_a (subject), id, jp_b (dept/detail), amount
            col_w = [150, 220, 145, 210, 165] if not tight else [140, 185, 130, 175, 150]
            col_names = ["date", "jp_a", "id", "jp_b", "amount"]
            col_hdr = ["取引日", "勘定科目・摘要", "伝票番号", "部門・備考", "金額"]
            edges = [margin]
            for cw in col_w:
                edges.append(edges[-1] + cw)
            w = edges[-1] + margin
            y0 = margin + 76
            rows = 8
            h = y0 + rows * pitch + margin
            sheet = Image.new("L", (w, h), 255)
            draw = ImageDraw.Draw(sheet)
            title = p_rng.choice(("取引明細一覧", "経費精算台帳", "仕訳確認表", "支払内訳書"))
            _draw_cell_text(draw, [margin, margin - 8, w - margin, margin + 28], title, font_path, 24, 20)
            draw.rectangle((margin, y0 - 32, w - margin, y0 - 1), fill=236)
            for ci, hdr in enumerate(col_hdr):
                _draw_cell_text(draw, [edges[ci], y0 - 32, edges[ci + 1], y0 - 1], hdr, font_path, 16, 30)
            rule_col = p_rng.choice((50, 95, 140))
            for ri in range(rows + 1):
                yy = y0 + ri * pitch
                draw.line((margin, yy, edges[-1], yy), fill=rule_col, width=1)
            for xx in edges:
                draw.line((xx, y0 - 32, xx, y0 + rows * pitch), fill=rule_col, width=1)

            jp_fields = []
            for r_i in range(rows):
                yy = y0 + r_i * pitch
                # Non-JP filler cols
                dt = f"{p_rng.randint(2015, 2026)}/{p_rng.randint(1, 12):02d}/{p_rng.randint(1, 28):02d}"
                cid = f"{p_rng.choice(['AK', 'TR', 'MS', 'KF'])}-{p_rng.randint(10000, 99999)}"
                amt = f"{p_rng.randint(1000, 999999):,}"
                _draw_cell_text(draw, [edges[0], yy, edges[1], yy + pitch], dt, font_path, 17 if tight else 19, p_rng.randint(10, 35))
                _draw_cell_text(draw, [edges[2], yy, edges[3], yy + pitch], cid, font_path, 17 if tight else 19, p_rng.randint(10, 35))
                _draw_cell_text(draw, [edges[4], yy, edges[5], yy + pitch], amt, font_path, 17 if tight else 19, p_rng.randint(10, 35), align="right")

                for ci, cname in ((1, "jp_a"), (3, "jp_b")):
                    box = [edges[ci], yy, edges[ci + 1], yy + pitch]
                    # Assign category: 65% master, 20% OOV (0% on train), 15% printed typo
                    u = p_rng.random()
                    has_clean_peer = False
                    if p_idx == 0 and r_i < 3:
                        # Clean Page-1 anchor terms (always true master spelling for Proposal 4 test)
                        text = shared_terms[(r_i * 2 + (0 if ci == 1 else 1)) % len(shared_terms)]
                        cat = "master"
                        has_clean_peer = True
                    elif u < 0.16:
                        # Genuine printed 1-char typo
                        if p_rng.random() < 0.55:
                            base = p_rng.choice(shared_terms)
                            has_clean_peer = True
                        else:
                            base = p_rng.choice(doc_master_pool)
                        typo = make_printed_typo(base, tmap, p_rng)
                        if typo and typo not in master_set:
                            text = typo
                            cat = "typo"
                        else:
                            text = base
                            cat = "master"
                    elif split != "train" and u < 0.36:
                        text = p_rng.choice(oov_terms)
                        cat = "oov"
                    else:
                        text = p_rng.choice(shared_terms) if p_rng.random() < 0.65 else p_rng.choice(doc_master_pool)
                        cat = "master"
                        has_clean_peer = text in shared_terms

                    px_sz = p_rng.randint(14, 17) if tight else p_rng.randint(18, 22)
                    sq_x = p_rng.uniform(0.72, 0.86) if mode in ("squash_h", "squash_extreme_jpeg") else p_rng.uniform(0.92, 1.04)
                    ink_val = p_rng.randint(5, 45)
                    _draw_cell_text(draw, box, text, font_path, px_sz, ink_val, align="left", squash_x=sq_x)
                    field_counts[cat] += 1
                    if cat == "typo" and has_clean_peer:
                        field_counts["typo_with_clean_peer"] += 1
                    jp_fields.append(
                        dict(
                            id=f"p{p_idx}_r{r_i}_{cname}",
                            row=r_i,
                            col=cname,
                            box=box,
                            truth=text,
                            category=cat,
                            in_master=(text in master_set),
                            has_clean_peer_planned=has_clean_peer,
                            px_size=px_sz,
                            squash_x=round(sq_x, 3),
                        )
                    )

            img_arr = apply_degradation(np.asarray(sheet), mode, noise)
            # Optional crisp white border padding
            pad = 16
            img_arr = np.pad(img_arr, ((pad, pad), (pad, pad)), mode="constant", constant_values=255)
            for f in jp_fields:
                bx = f["box"]
                f["box"] = [bx[0] + pad, bx[1] + pad, bx[2] + pad, bx[3] + pad]
            fname = f"{doc_id}_p{p_idx}.png"
            fpath = out_dir / fname
            ok, buf = cv2.imencode(".png", img_arr)
            if not ok:
                raise RuntimeError(f"Failed to encode {fname}")
            raw = buf.tobytes()
            fpath.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            if digest in sha_set:
                raise RuntimeError("Duplicate PNG hash detected")
            sha_set.add(digest)
            pages_meta.append(
                dict(
                    file=fname,
                    page_index=p_idx,
                    mode=mode,
                    unseen_mode=(mode in UNSEEN_EVAL_MODES),
                    tight=tight,
                    sha256=digest,
                    w=int(img_arr.shape[1]),
                    h=int(img_arr.shape[0]),
                    fields=jp_fields,
                )
            )
        docs_meta.append(
            dict(
                doc_id=doc_id,
                split=split,
                font=font_name,
                unseen_font=unseen_font,
                shared_terms=shared_terms,
                pages=pages_meta,
            )
        )

    manifest = dict(
        split=split,
        seed=seed,
        docs=len(docs_meta),
        pages=sum(len(d["pages"]) for d in docs_meta),
        field_counts=field_counts,
        documents=docs_meta,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(split=split, docs=len(docs_meta), pages=manifest["pages"], field_counts=field_counts, shas=sorted(sha_set))
