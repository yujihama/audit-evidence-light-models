"""Permanent commercial-clean color, unlearned-icon, pill-badge, and footnote benchmark."""

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OCR_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(OCR_DIR)
if OCR_DIR not in sys.path:
    sys.path.insert(0, OCR_DIR)

import free_fonts as FF


def _resolve_open_fonts(font_dir=None):
    """Resolve open fonts strictly from FONT_DIR (zero system/Windows font fallback)."""
    cands = [
        font_dir,
        os.environ.get("FONT_DIR", "").strip() or None,
        os.path.join(REPO_ROOT, "data", "fonts_free"),
        r"C:\Users\nyham\work\audit-evidence-light-models\data\fonts_free",
    ]
    fdir = next((os.path.abspath(p) for p in cands if p and os.path.isdir(p)), None)
    if not fdir:
        raise FileNotFoundError("Open font directory not found; pass --font-dir or set FONT_DIR.")
    jp, _, _ = FF.listing(fdir)
    if not jp:
        raise FileNotFoundError(f"No open Japanese fonts found in {fdir}")

    def _pick(names, fallback):
        for nm in names:
            p = os.path.join(fdir, nm)
            if os.path.isfile(p):
                return os.path.abspath(p)
        return os.path.abspath(fallback)

    jp_fallback = jp[0][0] if isinstance(jp[0], (tuple, list)) else jp[0]
    reg = _pick(["NotoSansJP_wght.ttf", "BIZUDGothic-Regular.ttf", "IBMPlexSansJP-Regular.ttf"], jp_fallback)
    bold = _pick(["NotoSansJP_wght.ttf", "BIZUDGothic-Bold.ttf", "MPLUS1p-Bold.ttf"], reg)
    mincho = _pick(["NotoSerifJP_wght.ttf", "BIZUDMincho-Regular.ttf", "ShipporiMincho-Regular.ttf"], reg)
    fonts = {"font_dir": fdir, "reg": reg, "bold": bold, "mincho": mincho}
    for k in ("reg", "bold", "mincho"):
        if os.path.commonpath([fdir, fonts[k]]) != fdir:
            raise RuntimeError(f"Font outside open font_dir rejected: {fonts[k]}")
    return fonts


def _fnt(path, sz, bold=False):
    fo = ImageFont.truetype(path, sz)
    if "wght" in os.path.basename(path).lower() and hasattr(fo, "get_variation_axes"):
        try:
            axes = fo.get_variation_axes()
            fo.set_variation_by_axes([700 if bold else 500 for _ in axes])
        except Exception:
            pass
    return fo


def norm_s(s):
    """NFKC-normalize OCR text and collapse whitespace for token assertions."""
    t = unicodedata.normalize("NFKC", s or "")
    for a, b in [("￥", "¥"), ("\\", "¥"), ("ー", "-"), ("－", "-"), ("‐", "-")]:
        t = t.replace(a, b)
    return "".join(c for c in t if not c.isspace())


def hit_tokens(res, expected_list):
    """Return {token: matched} across both detected lines and table cells."""
    all_txt = norm_s("".join(l["text"] for l in res.get("lines", [])))
    for tb in res.get("tables", []) or []:
        for cell in tb.get("cells", []):
            all_txt += norm_s(cell.get("text", ""))
    return {tok: (norm_s(tok) in all_txt) for tok in expected_list}, all_txt


def _draw_round_seal(img_pil, mincho_font, cx, cy, r, top_txt, bot_txt, color=(208, 38, 30)):
    ov = Image.new("RGBA", img_pil.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*color, 215), width=max(2, r // 11))
    d.line([cx - r + 4, cy, cx + r - 4, cy], fill=(*color, 195), width=max(1, r // 16))
    fs = max(10, int(r * 0.56))
    fo = _fnt(mincho_font, fs)
    d.text((cx - int(fo.getlength(top_txt) / 2), cy - fs - 2), top_txt, fill=(*color, 215), font=fo)
    d.text((cx - int(fo.getlength(bot_txt) / 2), cy + 2), bot_txt, fill=(*color, 215), font=fo)
    return Image.alpha_composite(img_pil.convert("RGBA"), ov).convert("RGB")


def _paste_icon(base_im, xy, kind, sz=28):
    s = 56
    ic = Image.new("L", (s, s), 255)
    dc = ImageDraw.Draw(ic)
    c = s / 2.0
    if kind == "badge_excl":
        dc.ellipse([4, 4, s - 4, s - 4], fill=15)
        dc.rectangle([c - 3, 12, c + 3, 33], fill=255)
        dc.ellipse([c - 4, 38, c + 4, 46], fill=255)
    elif kind == "outline_check":
        dc.rounded_rectangle([6, 6, s - 6, s - 6], radius=8, outline=15, width=5)
        dc.line([(15, 29), (24, 39), (41, 18)], fill=15, width=5)
    elif kind == "outline_env":
        dc.rectangle([5, 11, s - 5, s - 11], outline=15, width=5)
        dc.line([(6, 12), (c, 32), (s - 6, 12)], fill=15, width=4)
    elif kind == "solid_lock":
        dc.arc([16, 6, 40, 30], 180, 360, fill=15, width=6)
        dc.rounded_rectangle([10, 22, s - 10, s - 6], radius=6, fill=15)
    elif kind == "outline_bell":
        dc.arc([12, 6, s - 12, 34], 180, 360, fill=15, width=5)
        dc.polygon([(12, 22), (s - 12, 22), (s - 7, 42), (7, 42)], outline=15, width=5)
    elif kind == "solid_gear":
        for i in range(8):
            a = 2 * math.pi * i / 8
            px, py = c + 19 * math.cos(a), c + 19 * math.sin(a)
            dc.ellipse([px - 5, py - 5, px + 5, py + 5], fill=15)
        dc.ellipse([11, 11, s - 11, s - 11], fill=15)
        dc.ellipse([20, 20, s - 20, s - 20], fill=255)
    elif kind == "oov_glyph":
        # Non-CJK 6-point starburst + hollow center ring (clearly outside JIS/ASCII)
        pts = [
            (
                c + (23 if i % 2 == 0 else 9) * math.cos(-math.pi / 2 + i * math.pi / 6),
                c + (23 if i % 2 == 0 else 9) * math.sin(-math.pi / 2 + i * math.pi / 6),
            )
            for i in range(12)
        ]
        dc.polygon(pts, fill=15)
        dc.ellipse([c - 6, c - 6, c + 6, c + 6], fill=255)
    ic_res = ic.resize((sz, sz), Image.Resampling.LANCZOS).convert("RGB")
    base_im.paste(ic_res, xy)


def build_suite(out_dir, fonts_info):
    """Generate test images and expected specs in out_dir using open fonts only."""
    os.makedirs(out_dir, exist_ok=True)
    fo_title = _fnt(fonts_info["bold"], 26, bold=True)
    fo_text = _fnt(fonts_info["reg"], 24, bold=False)
    fo_small = _fnt(fonts_info["reg"], 16, bold=False)
    fo_kpi = _fnt(fonts_info["bold"], 34, bold=True)
    fo_pill = _fnt(fonts_info["bold"], 16, bold=True)

    # Page 1: C01..C06 colored text on white
    im_c1 = Image.new("RGB", (1240, 860), (255, 255, 255))
    d1 = ImageDraw.Draw(im_c1)
    d1.text((70, 42), "色文字認識テスト票（白背景）", fill=(20, 24, 32), font=fo_title)
    c01_06 = [
        ("C01_red_on_white",    (205, 32, 28),  "赤字修正金額: ¥125,000",     ["赤字修正金額", "125,000"]),
        ("C02_orange_on_white", (215, 110, 15), "納期変更日: 2026-12-25",      ["納期変更日", "2026-12-25"]),
        ("C03_green_on_white",  (24, 148, 62),  "検収完了ステータス: 完了",     ["検収完了ステータス", "完了"]),
        ("C04_cyan_on_white",   (18, 152, 178), "外部IF認証コード: TOK9042",   ["外部IF認証コード", "TOK9042"]),
        ("C05_blue_on_white",   (28, 78, 212),  "承認決裁番号: RNG2026",       ["承認決裁番号", "RNG2026"]),
        ("C06_purple_on_white", (138, 42, 185), "特別承認条件: 例外規定",       ["特別承認条件", "例外規定"]),
    ]
    for i, (_, col, txt, _) in enumerate(c01_06):
        d1.text((76, 120 + i * 95), txt, fill=col, font=fo_text)
    p_c1 = os.path.join(out_dir, "color_01_06.png")
    im_c1.save(p_c1)

    # Page 2: C07..C11 white on badges + C13..C15 colored-on-colored
    im_c2 = Image.new("RGB", (1240, 1120), (255, 255, 255))
    d2 = ImageDraw.Draw(im_c2)
    d2.text((70, 40), "色背景・反転文字認識テスト票", fill=(20, 24, 32), font=fo_title)
    c07_11 = [
        ("C07_white_on_red",    (198, 38, 34),  (252, 252, 252), "未承認アラート確認",     ["未承認アラート確認"]),
        ("C08_white_on_green",  (26, 138, 64),  (252, 252, 252), "承認完了済ステータス",   ["承認完了済ステータス"]),
        ("C09_white_on_navy",   (22, 46, 108),  (252, 252, 252), "監査書類管理台帳",       ["監査書類管理台帳"]),
        ("C10_white_on_orange", (218, 108, 18), (252, 252, 252), "要差戻確認案件一覧",     ["要差戻確認案件一覧"]),
        ("C11_white_on_purple", (124, 46, 168), (252, 252, 252), "特権権限アクセスログ",   ["特権権限アクセスログ"]),
    ]
    for i, (_, bg, fg, txt, _) in enumerate(c07_11):
        y0 = 110 + i * 92
        d2.rounded_rectangle([72, y0, 560, y0 + 58], radius=8, fill=bg)
        d2.text((96, y0 + 14), txt, fill=fg, font=fo_text)

    c13_15 = [
        ("C13_yellow_on_navy", (20, 40, 105),  (248, 224, 38), "重要監査指摘事項一覧", ["重要監査指摘事項一覧"]),
        ("C14_red_on_pink",    (250, 212, 218), (185, 22, 24), "不備検出件数: 3件",   ["不備検出件数"]),
        ("C15_blue_on_cyan",   (182, 238, 248), (18, 52, 168), "情報系統制確認済",     ["情報系統制確認済"]),
    ]
    for i, (_, bg, fg, txt, _) in enumerate(c13_15):
        y0 = 610 + i * 96
        d2.rounded_rectangle([72, y0, 620, y0 + 58], radius=8, fill=bg)
        d2.text((96, y0 + 14), txt, fill=fg, font=fo_text)
    p_c2 = os.path.join(out_dir, "color_07_15.png")
    im_c2.save(p_c2)

    # Page 3: C12 dark KPI banner + C16 colored table + C17 highlighter + seal
    im_c3 = Image.new("RGB", (1240, 1520), (255, 255, 255))
    d3 = ImageDraw.Draw(im_c3)
    d3.text((70, 40), "月次内部監査サマリーレポート", fill=(20, 24, 32), font=fo_title)
    d3.rounded_rectangle([70, 105, 1170, 445], radius=12, fill=(24, 32, 48))
    cards = [
        (100, 130, 420, 420, (32, 48, 76), "合計承認件数", "1,284件", (240, 246, 255), (120, 220, 255)),
        (455, 130, 775, 420, (24, 62, 54), "統制達成割合", "98.4%",   (240, 255, 248), (248, 226, 72)),
        (810, 130, 1140, 420, (62, 34, 48), "異常検知件数", "12件",   (255, 244, 248), (255, 198, 120)),
    ]
    for x0, y0, x1, y1, bgc, lbl, val, c_lbl, c_val in cards:
        d3.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=bgc)
        d3.text((x0 + 28, y0 + 36), lbl, fill=c_lbl, font=fo_text)
        d3.text((x0 + 28, y0 + 125), val, fill=c_val, font=fo_kpi)

    tx0, ty0 = 70, 520
    col_ws, row_h = [220, 560, 280], 60
    rows_c16 = [
        ["統制コード", "点検手続内容", "検証金額"],
        ["CTL-01", "特権ID権限棚卸作業", "¥450,000"],
        ["CTL-02", "監査ログ長期保管設定", "¥820,000"],
        ["CTL-03", "外部API証明書検証", "¥310,000"],
    ]
    xe = [tx0]
    for w in col_ws:
        xe.append(xe[-1] + w)
    ye = [ty0 + i * row_h for i in range(len(rows_c16) + 1)]
    for r_i, row in enumerate(rows_c16):
        bg = (28, 68, 138) if r_i == 0 else ((234, 243, 254) if r_i % 2 == 1 else (255, 255, 255))
        fg = (255, 255, 255) if r_i == 0 else (20, 26, 36)
        d3.rectangle([xe[0], ye[r_i], xe[-1], ye[r_i + 1]], fill=bg)
        for c_i, v in enumerate(row):
            d3.text((xe[c_i] + 16, ye[r_i] + 16), v, fill=fg, font=fo_text)
    for y_l in ye:
        d3.line([xe[0], y_l, xe[-1], y_l], fill=(70, 86, 112), width=2)
    for x_l in xe:
        d3.line([x_l, ye[0], x_l, ye[-1]], fill=(70, 86, 112), width=2)

    d3.rectangle([74, 888, 520, 930], fill=(255, 245, 92))
    d3.text((78, 892), "承認金額合計: ¥5,400,000", fill=(18, 20, 24), font=fo_text)
    d3.rectangle([74, 968, 540, 1010], fill=(255, 200, 224))
    d3.text((78, 972), "決裁対象先: 東都システム", fill=(18, 20, 24), font=fo_text)
    im_c3 = _draw_round_seal(im_c3, fonts_info["mincho"], 445, 990, 38, "佐藤", "確認", color=(208, 38, 30))
    p_c3 = os.path.join(out_dir, "color_12_16_17.png")
    im_c3.save(p_c3)

    # Page 4: U1..U6 Unlearned icons + learned symbol negative control
    im_u = Image.new("RGB", (1240, 960), (255, 255, 255))
    du = ImageDraw.Draw(im_u)
    du.text((70, 40), "未学習アイコン判定テスト票", fill=(18, 22, 30), font=fo_title)

    _paste_icon(im_u, (74, 128), "badge_excl", 24)
    du.text((104, 122), "セキュリティ警告通知", fill=(18, 22, 30), font=fo_text)

    _paste_icon(im_u, (74, 198), "outline_check", 24)
    du.text((104, 192), "点検項目確認済", fill=(18, 22, 30), font=fo_text)

    _paste_icon(im_u, (74, 268), "outline_env", 24)
    du.text((104, 262), "請求書送付完了", fill=(18, 22, 30), font=fo_text)

    du.text((74, 336), "重要", fill=(18, 22, 30), font=fo_text)
    _paste_icon(im_u, (132, 342), "solid_lock", 24)
    du.text((164, 336), "優先対応事項", fill=(18, 22, 30), font=fo_text)

    du.text((74, 410), "添付参照", fill=(18, 22, 30), font=fo_text)
    _paste_icon(im_u, (178, 416), "outline_bell", 24)

    du.text((74, 484), "対象", fill=(18, 22, 30), font=fo_text)
    _paste_icon(im_u, (130, 490), "badge_excl", 24)
    _paste_icon(im_u, (158, 490), "outline_env", 24)
    du.text((190, 484), "通知送信", fill=(18, 22, 30), font=fo_text)

    _paste_icon(im_u, (880, 135), "solid_gear", 42)
    _paste_icon(im_u, (1040, 280), "badge_excl", 44)
    _paste_icon(im_u, (880, 470), "outline_env", 44)

    du.text((74, 590), "1. ○確認済 ●重要指標 △保留 ①承認済 ※備考欄", fill=(18, 22, 30), font=fo_text)
    p_u = os.path.join(out_dir, "unlearned_icons.png")
    im_u.save(p_u)

    # Page 5: Colored Pill Badges + Footnotes + Dense Kanji (0 false icons, 0 false ■)
    im_p = Image.new("RGB", (1240, 920), (255, 255, 255))
    dp = ImageDraw.Draw(im_p)
    dp.text((70, 38), "ピルバッジ・注記・高密度漢字テスト票", fill=(18, 22, 30), font=fo_title)

    pill_rows = [
        ("案件優先度-01", "高", (254, 226, 226), (153, 27, 27), (220, 175, 175)),
        ("案件優先度-02", "中", (254, 243, 199), (146, 64, 14), (224, 200, 140)),
        ("案件優先度-03", "低", (220, 252, 231), (22, 101, 52), (165, 218, 182)),
        ("承認ステータス-04", "済", (219, 234, 254), (30, 64, 175), (165, 192, 238)),
        ("統制判定-05", "OK", (22, 163, 74), (255, 255, 255), None),
        ("統制判定-06", "NG", (220, 38, 38), (255, 255, 255), None),
        ("処理状況-07", "完了", (209, 250, 229), (6, 95, 70), (152, 220, 194)),
        ("決裁状況-08", "承認", (224, 231, 255), (55, 48, 163), (176, 186, 236)),
        ("監査保留-09", "保留", (243, 232, 255), (107, 33, 168), (204, 178, 235)),
    ]
    # Lay pills out in 3 well-separated horizontal pill lanes per row so DBNet never chains them vertically
    for idx, (lbl, tok, bg, fg, bd) in enumerate(pill_rows):
        y0 = 110 + idx * 54
        dp.text((80, y0 + 6), lbl, fill=(24, 28, 36), font=fo_text)
        px0 = 460 + (idx % 3) * 210
        tw = int(fo_pill.getlength(tok))
        pw = max(56, tw + 34) if bd is None else max(42, tw + 26)
        rad = 8 if bd is None else 14
        ph = 32 if bd is None else 30
        dp.rounded_rectangle([px0, y0 + 2, px0 + pw, y0 + 2 + ph], radius=rad, fill=bg, outline=bd, width=1 if bd else 0)
        dp.text((px0 + (pw - tw) // 2, y0 + 7), tok, fill=fg, font=fo_pill)

    dp.text((74, 640), "※月次・予算列は合計、進捗率は平均とする。", fill=(22, 26, 34), font=fo_small)
    dp.text((74, 688), "最終確認者: 池田 恒（内部監査室）", fill=(22, 26, 34), font=fo_text)
    dp.text((74, 740), "達成率 = 累計実績 ÷ 年間予算 (誤差許容 ±0.5%)", fill=(22, 26, 34), font=fo_text)
    dp.text((74, 792), "稟議書・統制憑証 閾値点検記録", fill=(22, 26, 34), font=fo_text)
    p_pills = os.path.join(out_dir, "pill_badges_footnotes.png")
    im_p.save(p_pills)

    # Page 6: U7 True OOV unlearned glyphs & U8 unreadable corrupted blobs
    im_oov = Image.new("RGB", (1240, 720), (255, 255, 255))
    doov = ImageDraw.Draw(im_oov)
    doov.text((70, 38), "OOV・判読不能領域検証票", fill=(18, 22, 30), font=fo_title)

    # U7a: Inline Cyrillic/Greek OOV glyphs in NotoSansJP
    doov.text((74, 128), "確認事項: ДЖЩФ 完了", fill=(18, 22, 30), font=fo_text)
    # U7b: Inline procedural unlearned OOV glyph
    doov.text((74, 195), "分類", fill=(18, 22, 30), font=fo_text)
    _paste_icon(im_oov, (132, 199), "oov_glyph", 26)
    doov.text((166, 195), "要対応", fill=(18, 22, 30), font=fo_text)
    # U7c: Inline unseen OOV kanji outside 3,459 vocab
    doov.text((74, 260), "監査対象: 薔薇・檸檬 検収完了", fill=(18, 22, 30), font=fo_text)

    # U8: Unreadable smeared/corrupted ink blob + extreme squashed horizontal noise strip
    blob = Image.new("RGB", (180, 64), (255, 255, 255))
    db = ImageDraw.Draw(blob)
    rng = np.random.default_rng(12345)
    for _ in range(18):
        x0, y0 = int(rng.integers(10, 150)), int(rng.integers(8, 48))
        x1, y1 = min(172, x0 + int(rng.integers(12, 34))), min(56, y0 + int(rng.integers(6, 22)))
        db.rectangle([x0, y0, x1, y1], fill=(28, 30, 34))
    blob = blob.filter(ImageFilter.GaussianBlur(radius=4.5))
    im_oov.paste(blob, (80, 330))

    strip = Image.new("RGB", (46, 24), (255, 255, 255))
    ds = ImageDraw.Draw(strip)
    ds.rectangle([0, 9, 45, 13], fill=(45, 48, 52))
    ds.line([(6, 8), (18, 15), (30, 8), (40, 14)], fill=(25, 28, 32), width=2)
    im_oov.paste(strip.filter(ImageFilter.GaussianBlur(radius=1.2)), (80, 445))

    p_oov = os.path.join(out_dir, "oov_unreadable.png")
    im_oov.save(p_oov)

    return {
        "p_c1": p_c1,
        "p_c2": p_c2,
        "p_c3": p_c3,
        "p_u": p_u,
        "p_pills": p_pills,
        "p_oov": p_oov,
        "c01_06": c01_06,
        "c07_11": c07_11,
        "c13_15": c13_15,
        "pill_rows": pill_rows,
    }


def eval_profile(prof_name, suite, da_mod):
    """Evaluate a single profile across all color, icon, pill, footnote, and OOV cases."""
    os.environ["OCR_PROFILE"] = prof_name
    da_mod.PNAME = prof_name
    if prof_name in da_mod._PIPES:
        da_mod.OCRP = da_mod._PIPES[prof_name]

    r1 = da_mod.run(open(suite["p_c1"], "rb").read(), do_seal=True, do_table=False)
    r2 = da_mod.run(open(suite["p_c2"], "rb").read(), do_seal=True, do_table=False)
    r3 = da_mod.run(open(suite["p_c3"], "rb").read(), do_seal=True, do_table=True)
    ru = da_mod.run(open(suite["p_u"], "rb").read(), do_seal=True, do_table=False)
    rp = da_mod.run(open(suite["p_pills"], "rb").read(), do_seal=True, do_table=False)
    ro = da_mod.run(open(suite["p_oov"], "rb").read(), do_seal=True, do_table=False)

    # 17 color cases
    c_hits = {}
    for nm, _, _, exp in suite["c01_06"]:
        h, _ = hit_tokens(r1, exp)
        c_hits[nm] = all(h.values())
    for nm, _, _, _, exp in suite["c07_11"] + suite["c13_15"]:
        h, _ = hit_tokens(r2, exp)
        c_hits[nm] = all(h.values())
    for nm, exp in [
        ("C12_dark_kpi_banner", ["合計承認件数", "1,284", "統制達成割合", "98.4%", "異常検知件数"]),
        ("C16_color_table",     ["統制コード", "検証金額", "CTL-01", "450,000", "CTL-02", "820,000", "CTL-03"]),
        ("C17_highlighter_seal", ["承認金額合計", "5,400,000", "決裁対象先", "東都システム"]),
    ]:
        h, _ = hit_tokens(r3, exp)
        c_hits[nm] = all(h.values())

    # U1..U6 icon checks + U7 OOV + U8 corrupted blob
    u_lines = [l for l in ru["lines"] if "未学習" not in l["text"]]
    u_specs = [
        ("U1a_lead_badge",    "■セキュリティ警告通知"),
        ("U1b_lead_check",    "■点検項目確認済"),
        ("U1c_lead_env",      "■請求書送付完了"),
        ("U2_mid_lock",       "重要■優先対応事項"),
        ("U3_trail_bell",     "添付参照■"),
        ("U4_multi_collapse", "対象■通知送信"),
    ]
    u_res = {}
    for nm, target in u_specs:
        t_clean = norm_s(target)
        matched = False
        for l in u_lines:
            if t_clean in norm_s(l["text"]) and l.get("has_unknown") and l.get("check") and l.get("unknown_spans"):
                if all(0 <= a < b <= len(l["text"]) and l["text"][a:b] == "■" for a, b in l["unknown_spans"]):
                    matched = True
                    break
        u_res[nm] = matched

    u_res["U5_standalone_icons"] = (
        len(ru.get("icons", [])) >= 2
        and all(l["text"].strip() != "■" for l in u_lines)
    )
    neg_line = [l for l in u_lines if "確認済" in l["text"] and "承認済" in l["text"] and "備考欄" in l["text"]]
    u_res["U6_learned_sym_no_fp"] = bool(neg_line) and all(
        "■" not in l["text"] and not l.get("has_unknown") for l in neg_line
    )

    # U7 OOV glyphs/rune: must trigger has_unknown/■ or icons (not clean hallucination without check/unknown)
    def _ymid(box):
        if box and isinstance(box[0], (list, tuple)):
            ys = [float(p[1]) for p in box]
            return 0.5 * (min(ys) + max(ys))
        return 0.5 * (float(box[1]) + float(box[3])) if box else 0.0

    oov_lines = [l for l in ro["lines"] if "OOV" not in l["text"] and "判読不能" not in l["text"]]
    u7_oov_cyr = [l for l in oov_lines if "確認事項" in norm_s(l["text"]) or _ymid(l["box"]) < 170]
    u7_oov_rune = [l for l in oov_lines if "分類" in norm_s(l["text"]) or "要対応" in norm_s(l["text"]) or 170 <= _ymid(l["box"]) < 235]
    u7_oov_kanji = [l for l in oov_lines if "監査対象" in norm_s(l["text"]) or "検収完了" in norm_s(l["text"]) or 235 <= _ymid(l["box"]) < 305]
    cyr_ok = any(l.get("has_unknown") and ("■" in l["text"]) for l in u7_oov_cyr)
    rune_ok = any(l.get("has_unknown") and ("■" in l["text"]) for l in u7_oov_rune) or any(
        170 <= _ymid(ic["box"]) < 235 for ic in ro.get("icons", [])
    )
    kanji_ok = any(l.get("has_unknown") and ("■" in l["text"]) for l in u7_oov_kanji)
    u_res["U7_oov_unlearned_glyphs"] = bool(cyr_ok and rune_ok and kanji_ok)

    # U8 corrupted blobs (y >= 310): never hallucinated as clean high-confidence text
    blob_lines = [l for l in oov_lines if _ymid(l["box"]) >= 310]
    u_res["U8_unreadable_blob"] = all(
        l.get("check") or l.get("has_unknown") or float(l.get("conf", 0.0)) < 0.70 or "■" in l["text"]
        for l in blob_lines
    )

    # Extra suite: colored pill badges (0 false icons + text intact) & footnotes / dense kanji (no ■)
    pill_all_txt = norm_s("".join(l["text"] for l in rp["lines"]))
    pill_missing = [tok for _, tok, _, _, _ in suite["pill_rows"] if norm_s(tok) not in pill_all_txt]
    pill_has_unk = any("■" in l["text"] or l.get("has_unknown") for l in rp["lines"])
    fn_hits, _ = hit_tokens(rp, ["月次", "予算列", "合計", "池田", "恒", "累計実績", "÷", "年間予算", "稟議書", "閾値"])

    extra_res = {
        "pills_zero_false_icons": len(rp.get("icons", [])) == 0,
        "pills_tokens_intact": len(pill_missing) == 0,
        "pills_and_footnotes_no_unk": not pill_has_unk,
        "footnotes_and_dense_kanji": all(fn_hits.values()),
    }

    return {
        "color_hits": c_hits,
        "color_ok": sum(c_hits.values()),
        "color_tot": len(c_hits),
        "icon_hits": u_res,
        "icon_ok": sum(u_res.values()),
        "icon_tot": len(u_res),
        "extra_hits": extra_res,
        "extra_ok": sum(extra_res.values()),
        "extra_tot": len(extra_res),
        "ru_lines": [(l["text"], l.get("has_unknown"), l.get("unknown_spans"), l.get("check")) for l in u_lines],
        "ru_icons": ru.get("icons", []),
        "rp_icons": rp.get("icons", []),
        "pill_missing": pill_missing,
        "ro_lines": [(l["text"], round(float(l.get("conf", 0.0)), 3), l.get("has_unknown"), l.get("check"), l["box"]) for l in oov_lines],
        "ro_icons": ro.get("icons", []),
    }


def main():
    ap = argparse.ArgumentParser(description="Commercial-clean color, icon, pill-badge, and footnote OCR benchmark.")
    ap.add_argument("--profile", default="commercial", choices=["commercial", "commercial_lite", "commercial_lite_int8"])
    ap.add_argument("--all-profiles", action="store_true")
    ap.add_argument("--font-dir", default=None)
    ap.add_argument("--out-dir", default=None, help="Optional persistent output directory for generated images/report.")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero unless all color, icon/OOV, and pill/footnote checks pass.")
    args = ap.parse_args()

    fonts_info = _resolve_open_fonts(args.font_dir)
    os.environ["FONT_DIR"] = fonts_info["font_dir"]

    os.chdir(OCR_DIR)
    saved_argv = sys.argv[:]
    sys.argv = [sys.argv[0]]
    try:
        import demo_app as DA
    finally:
        sys.argv = saved_argv

    tmp_dir = None
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else tempfile.mkdtemp(prefix="eval_color_icons_")
    if not args.out_dir:
        tmp_dir = out_dir

    try:
        suite = build_suite(out_dir, fonts_info)
        profiles = ["commercial", "commercial_lite", "commercial_lite_int8"] if args.all_profiles else [args.profile]
        results = {}
        all_pass = True
        for pn in profiles:
            r = eval_profile(pn, suite, DA)
            results[pn] = r
            c_miss = [k for k, ok in r["color_hits"].items() if not ok]
            i_miss = [k for k, ok in r["icon_hits"].items() if not ok]
            e_miss = [k for k, ok in r["extra_hits"].items() if not ok]
            print(
                f"== {pn}: Color={r['color_ok']}/{r['color_tot']} "
                f"Icon+OOV={r['icon_ok']}/{r['icon_tot']} "
                f"Pill+Footnote={r['extra_ok']}/{r['extra_tot']} =="
            )
            if c_miss:
                print("   Color MISS:", c_miss)
            if i_miss:
                print("   Icon/OOV MISS:", i_miss)
            if e_miss:
                print("   Pill/Footnote MISS:", e_miss, "pill_missing=", r["pill_missing"], "rp_icons=", len(r["rp_icons"]))
            if c_miss or i_miss or e_miss:
                all_pass = False

        if args.out_dir:
            rep_path = os.path.join(out_dir, "report.json")
            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

        if args.strict and not all_pass:
            sys.exit(1)
    finally:
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
