"""100% commercial-clean spatial Icon / Unknown-Symbol branch trainer & ONNX merger for c2_clean.

Trains a lightweight spatial segmentation head (IconSegNet, width=0.75, output [B, 1, W/4])
using ONLY commercial-clean open fonts (data/fonts_free via free_fonts.py),
clean_v3 characters (3,459 chars), and procedurally generated vector icons /
unlearned graphic glyphs.

Concatenates the trained 1-channel spatial icon logits onto the frozen 8-channel
c2_clean/check.onnx subgraph via ONNX Concat(axis=1) -> logits [B, 9, W/4],
leaving channels 0..7 bit-identical (0.0 max diff).

Usage:
  python ocr/commercial_icon_check.py [--steps 6000] [--batch 96] [--out-dir ocr/models/c2_clean]
"""
import argparse
import math
import os
import subprocess
import sys
import time
import numpy as np
import cv2
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
os.environ.setdefault("FONT_DIR", os.path.abspath(os.path.join(REPO_ROOT, "data", "fonts_free")))
os.environ.setdefault("OTHER_FONT_DIR", os.path.abspath(os.path.join(REPO_ROOT, "data", "fonts_other")))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_synth as CS
import free_fonts
from ocr_pipe import _finish as _pipe_finish, _polar as _pipe_polar, project_color_crop_u8

S = CS.S
SYM_NEG = list("○●◎□■◇◆△▲▽▼☆★※×÷±+-=¥〒%&@#【】「」『』（）()[]{}<>|/\\~〜・…〃")
CIRCLED_NEG = list("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")
DENSE_AUDIT_KANJI = list("恒池田松本盾高中学低済優良可要完未保留承認稟憑閾監査証憑請求金額印鑑欄履歴領収明細決裁統制改竄毀損瑕疵乖離捏造忖度謳締結検収振込口座図回田凹凸大太天個品島器皿鈴鍵箱枠冊枚台件ヶ月無有円")
PILL_BADGE_TOKENS = [
    "高", "中", "低", "済", "優", "良", "可", "要", "完", "未",
    "OK", "NG", "A", "B", "1", "完了", "承認", "保留", "進行中", "未完了", "有", "無",
]
SINGLE_CELL_TOKENS = (
    list("0000123456789OAB高高中低済優良可要完未無有本円恒盾※÷±")
    + CIRCLED_NEG
    + ["○", "●", "△", "□", "■", "OK", "NG"]
)
FOOTNOTE_PREFIXES = ["※", "÷", "±"] + CIRCLED_NEG
HARD_NEG_TOKENS = [
    "8個", "12個", "5M", "6,300,000", "MEMO-01", "重要大優先", "図面確認", "凹凸検査",
    "回答済", "有効(不備0)", "¥12,600,000", "全銀API", "APP_01",
    "対象品目", "納品書", "備品管理", "12ヶ月", "4台", "1回", "2回", "3回", "第2回", "1式",
    "1. ○確認済 ●重要指標 △保留 ①承認済 ※備考欄",
    "status=OK", "sha256-6991A4", "elapsed=455.4s", "994,600",
    "池田恒", "松本恒一", "恒例監査", "稟議証憑", "閾値齟齬", "矛盾確認",
    "※月次・予算列は合計、進捗率は平均", "※本ファイルはダミーデータです",
    "※軽減税率対象品目はありません", "累計額 ÷ 年間予算", "±0.5%",
    "ゼロトラスト", "ゼロ", "ログ保管",
]

CYRILLIC_UNLEARNED = list("ДЖИЙЛПФЦЧШЩЪЫЬЭЮЯбвгджийлмпфцчшщъыьэюя")
GREEK_UNLEARNED = list("ΓΔΘΛΞΠΣΦΨΩγδζηθλξπσφψω")
HANGUL_UNLEARNED = list("가각간갇갈감갑강개객거건걸검것게겨견결경계고곡곤골공과관광교구국군굳굴궁권귀규균그극근글금급긍기긴길김까깨꺼께꼬꽃꾸꿈끝나낙난남납낭내냥너넉널넓넘넣네녀년념녕노녹논놀농뇌누눈눌느늑늘늙능다단달닭담답당대댁더덕던덜덤덥덩데도독돈돌동돼되두둔둘둠둡둥뒤드득든듣들듬듭듯등라락란람랍랑래랭량러럭런럴럼럽렁레려력련렬렴렵령례로록론롤롬롭롱뢰료룡루룩룬룰룸룹룻류륙률륭르륵른를름릅흥리릭린림립링마막만말맑맘맙망맞매맥맨맹머먹먼멀멈멋멍메며면멸명몇모목몬몰몸몹못몽묘무묵문묻물뭄뭇뭐미민믿밀밉바박반받발밝밤밥방배백뱀뱃뱉버번벌범법벗베벼벽변별병보복본볼봄봅봉뵈부북분불붉붐붓붕붙브블비빅빈빌빔빗빙")
THAI_UNLEARNED = list("กขคฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ")
DEVA_UNLEARNED = list("अआइईउऊएऐओऔकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह")


def _load_clean_chars():
    for rel in (
        os.path.join(HERE, "models", "g4_clean_qat_int8", "chars.txt"),
        os.path.join(HERE, "models", "g4_clean", "chars.txt"),
    ):
        if os.path.isfile(rel):
            return open(rel, encoding="utf-8").read().rstrip("\n")
    return CS.CLEAN_V3_CHARS


CLEAN_V3_VOCAB = _load_clean_chars()
CLEAN_VOCAB_POOL = [c for c in CLEAN_V3_VOCAB if c != "□" and not c.isspace()]


def _discover_script_fonts():
    font_dir = os.environ["FONT_DIR"]
    other_dir = os.path.abspath(os.environ.get("OTHER_FONT_DIR", os.path.join(REPO_ROOT, "data", "fonts_other")))
    jp, lat, hand_jp = free_fonts.listing(font_dir)
    all_fonts = [p for p, _ in jp] + list(lat)
    cyr_fonts = []
    grk_fonts = []
    test_cache = {}
    for fp in all_fonts:
        try:
            ft = ImageFont.truetype(fp, 22)
            nd = test_cache.setdefault((fp, None), bytes(ft.getmask("\uFFFE")))
            if all(bytes(ft.getmask(c)) != nd and ft.getmask(c).getbbox() is not None for c in "ДШЩЮЯ"):
                cyr_fonts.append(fp)
            if all(bytes(ft.getmask(c)) != nd and ft.getmask(c).getbbox() is not None for c in "ΔΘΣΦΨΩ"):
                grk_fonts.append(fp)
        except Exception:
            pass
    other_pools = []
    if os.path.isdir(other_dir):
        for fn, chars_list in (
            ("NotoSansKR_wght.ttf", HANGUL_UNLEARNED),
            ("NotoSansThai.ttf", THAI_UNLEARNED),
            ("NotoSansDevanagari.ttf", DEVA_UNLEARNED),
        ):
            fp = os.path.join(other_dir, fn)
            if os.path.isfile(fp) and os.path.abspath(fp).startswith(other_dir):
                other_pools.append((fn, chars_list, [fp]))
    return jp, lat, hand_jp, cyr_fonts, grk_fonts, other_pools


JP_FONTS, LAT_FONTS, HAND_JP_FONTS, CYR_FONTS, GRK_FONTS, OTHER_SCRIPT_POOLS = _discover_script_fonts()


def _glyph_ok_any(font_path, s, idx=0):
    try:
        ft = S.font(font_path, idx, 20)
        nd = bytes(ft.getmask("\uFFFE"))
        for ch in s:
            if ch.isspace():
                continue
            m = ft.getmask(ch)
            if m.getbbox() is None or bytes(m) == nd:
                return False
        return True
    except Exception:
        return False


def _pick_font_for(rng, s):
    if all(ord(c) < 128 or c.isspace() for c in s) and LAT_FONTS and rng.random() < 0.45:
        lf = str(rng.choice(LAT_FONTS))
        if _glyph_ok_any(lf, s, 0):
            return lf, 0
    for _ in range(4):
        jf = JP_FONTS[int(rng.integers(len(JP_FONTS)))]
        if S.glyph_ok(jf, s):
            return jf
    for jf in JP_FONTS[:4]:
        if S.glyph_ok(jf, s):
            return jf
    return JP_FONTS[0]


def _fit32_gray(a, max_w=640):
    h, w = a.shape[:2]
    nw = int(np.clip(round(w * 32.0 / max(h, 1)), 16, max_w))
    interp = cv2.INTER_AREA if h >= 32 else cv2.INTER_CUBIC
    return cv2.resize(a, (nw, 32), interpolation=interp)


def _poly_star(cx, cy, r_out, r_in, n_pts=5, rot=-math.pi / 2):
    pts = []
    for i in range(2 * n_pts):
        ang = rot + i * math.pi / n_pts
        r = r_out if (i % 2 == 0) else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _draw_cutout_glyph(d, cx, cy, size, kind, fill):
    lw = max(2, int(round(size * 0.12)))
    if kind == "excl":
        d.rectangle([cx - lw * 0.6, cy - size * 0.30, cx + lw * 0.6, cy + size * 0.08], fill=fill)
        r = max(2, lw * 0.65)
        d.ellipse([cx - r, cy + size * 0.22 - r, cx + r, cy + size * 0.22 + r], fill=fill)
    elif kind == "check":
        d.line([(cx - size * 0.28, cy + size * 0.02), (cx - size * 0.06, cy + size * 0.24), (cx + size * 0.30, cy - size * 0.22)], fill=fill, width=lw, joint="curve")
    elif kind == "cross":
        r = size * 0.24
        d.line([(cx - r, cy - r), (cx + r, cy + r)], fill=fill, width=lw)
        d.line([(cx + r, cy - r), (cx - r, cy + r)], fill=fill, width=lw)
    elif kind == "plus":
        r = size * 0.26
        d.line([(cx - r, cy), (cx + r, cy)], fill=fill, width=lw)
        d.line([(cx, cy - r), (cx, cy + r)], fill=fill, width=lw)
    elif kind == "info":
        r = max(2, lw * 0.65)
        d.ellipse([cx - r, cy - size * 0.26 - r, cx + r, cy - size * 0.26 + r], fill=fill)
        d.rectangle([cx - lw * 0.65, cy - size * 0.06, cx + lw * 0.65, cy + size * 0.28], fill=fill)
    elif kind == "arrow_r":
        d.line([(cx - size * 0.26, cy), (cx + size * 0.18, cy)], fill=fill, width=lw)
        d.polygon([(cx + size * 0.05, cy - size * 0.22), (cx + size * 0.30, cy), (cx + size * 0.05, cy + size * 0.22)], fill=fill)
    elif kind == "arrow_up":
        d.line([(cx, cy + size * 0.26), (cx, cy - size * 0.16)], fill=fill, width=lw)
        d.polygon([(cx - size * 0.22, cy - size * 0.02), (cx, cy - size * 0.28), (cx + size * 0.22, cy - size * 0.02)], fill=fill)
    elif kind == "phone":
        d.arc([cx - size * 0.28, cy - size * 0.28, cx + size * 0.28, cy + size * 0.28], start=195, end=345, fill=fill, width=max(3, int(round(size * 0.16))))
        d.rectangle([cx - size * 0.30, cy - size * 0.02, cx - size * 0.12, cy + size * 0.22], fill=fill)
        d.rectangle([cx + size * 0.12, cy - size * 0.02, cx + size * 0.30, cy + size * 0.22], fill=fill)
    elif kind == "question":
        d.arc([cx - size * 0.20, cy - size * 0.30, cx + size * 0.20, cy + size * 0.04], start=180, end=40, fill=fill, width=lw)
        d.line([(cx + size * 0.10, cy - size * 0.02), (cx, cy + size * 0.12)], fill=fill, width=lw)
        r = max(2, lw * 0.6)
        d.ellipse([cx - r, cy + size * 0.24 - r, cx + r, cy + size * 0.24 + r], fill=fill)
    elif kind == "play":
        d.polygon([(cx - size * 0.16, cy - size * 0.24), (cx + size * 0.26, cy), (cx - size * 0.16, cy + size * 0.24)], fill=fill)
    elif kind == "bars":
        for bi, bh in enumerate((0.22, 0.42, 0.32)):
            bx = cx - size * 0.22 + bi * size * 0.20
            d.rectangle([bx - lw * 0.45, cy + size * 0.26 - size * bh, bx + lw * 0.45, cy + size * 0.26], fill=fill)
    else:
        r = max(2, size * 0.13)
        d.ellipse([cx - r, cy - size * 0.08 - r, cx + r, cy - size * 0.08 + r], fill=fill)
        d.polygon([(cx - r * 0.7, cy), (cx + r * 0.7, cy), (cx + r * 1.1, cy + size * 0.26), (cx - r * 1.1, cy + size * 0.26)], fill=fill)


_ICON_FAMILIES = [
    # Filled badges with cutouts
    "badge_circle", "badge_rrect", "badge_tri", "badge_shield", "badge_hex", "badge_diamond",
    # Solid silhouettes
    "user_solid", "folder_solid", "padlock_solid", "home_solid", "bell_solid", "trash_solid",
    "gear_solid", "star_solid", "heart_solid", "pin_solid", "cloud_solid", "key_solid",
    "tag_solid", "cart_solid", "printer_solid", "camera_solid", "doc_solid", "chart_bar_solid",
    # Outline icons (thin/medium stroke)
    "envelope_out", "magnifier_out", "clock_out", "globe_out", "calendar_out", "chat_out",
    "extlink_out", "wifi_out", "sliders_out", "paperclip_out", "eye_out", "download_out",
    "padlock_out", "user_out", "bell_out", "gear_out", "checkbox_out", "phone_out",
    # Graphic 2D matrix / procedural unlearned glyphs
    "mini_qr", "proc_glyph",
]


_CORE_UI_FAMILIES = [
    "badge_circle", "badge_rrect", "badge_tri", "checkbox_out", "envelope_out",
    "padlock_solid", "padlock_out", "bell_out", "bell_solid", "gear_solid",
    "gear_out", "magnifier_out", "folder_solid", "user_solid", "user_out",
    "pin_solid", "star_solid", "mini_qr", "proc_glyph",
]


def draw_procedural_icon(rng, target_h, ink=0, bg=255, fam=None, keep_square_box=False):
    """Render a crisp supersampled 2D vector icon [target_h, w_out] on bg with stroke contrast ink."""
    if fam is None:
        fam = str(rng.choice(_CORE_UI_FAMILIES)) if rng.random() < 0.72 else str(rng.choice(_ICON_FAMILIES))
    S_CANVAS = 56
    c = S_CANVAS * 0.5
    pad = int(rng.integers(4, 8))
    lo, hi = pad, S_CANVAS - pad
    sz = hi - lo
    im = Image.new("L", (S_CANVAS, S_CANVAS), int(bg))
    d = ImageDraw.Draw(im)
    sw = max(3, int(round(rng.uniform(3.5, 5.8))))
    sw_thin = max(2, int(round(rng.uniform(2.5, 4.2))))
    in_c = int(ink)
    bg_c = int(bg)
    cut_kind = str(rng.choice(["excl", "check", "cross", "plus", "info", "arrow_r", "arrow_up", "phone", "question", "play", "bars", "keyhole"]))

    if fam == "badge_circle":
        d.ellipse([lo, lo, hi, hi], fill=in_c)
        _draw_cutout_glyph(d, c, c, sz, cut_kind, bg_c)
    elif fam == "badge_rrect":
        d.rounded_rectangle([lo, lo, hi, hi], radius=int(sz * 0.22), fill=in_c)
        _draw_cutout_glyph(d, c, c, sz, cut_kind, bg_c)
    elif fam == "badge_tri":
        d.polygon([(c, lo), (hi, hi), (lo, hi)], fill=in_c)
        _draw_cutout_glyph(d, c, c + sz * 0.10, sz * 0.78, str(rng.choice(["excl", "question", "plus", "check"])), bg_c)
    elif fam == "badge_shield":
        d.polygon([(lo + sz * 0.08, lo), (hi - sz * 0.08, lo), (hi - sz * 0.08, c + sz * 0.08), (c, hi), (lo + sz * 0.08, c + sz * 0.08)], fill=in_c)
        _draw_cutout_glyph(d, c, c - sz * 0.03, sz * 0.82, str(rng.choice(["check", "excl", "cross", "keyhole"])), bg_c)
    elif fam == "badge_hex":
        pts = [(c + (sz * 0.48) * math.cos(i * math.pi / 3), c + (sz * 0.48) * math.sin(i * math.pi / 3)) for i in range(6)]
        d.polygon(pts, fill=in_c)
        _draw_cutout_glyph(d, c, c, sz * 0.84, cut_kind, bg_c)
    elif fam == "badge_diamond":
        d.polygon([(c, lo), (hi, c), (c, hi), (lo, c)], fill=in_c)
        _draw_cutout_glyph(d, c, c, sz * 0.72, str(rng.choice(["excl", "question", "check", "plus"])), bg_c)
    elif fam == "user_solid":
        r_h = sz * 0.21
        d.ellipse([c - r_h, lo + sz * 0.05, c + r_h, lo + sz * 0.05 + 2 * r_h], fill=in_c)
        d.chord([lo + sz * 0.08, c + sz * 0.02, hi - sz * 0.08, hi + sz * 0.36], start=180, end=360, fill=in_c)
    elif fam == "user_out":
        r_h = sz * 0.20
        d.ellipse([c - r_h, lo + sz * 0.06, c + r_h, lo + sz * 0.06 + 2 * r_h], outline=in_c, width=sw)
        d.arc([lo + sz * 0.10, c + sz * 0.05, hi - sz * 0.10, hi + sz * 0.35], start=180, end=360, fill=in_c, width=sw)
    elif fam == "folder_solid":
        d.polygon([(lo, lo + sz * 0.12), (lo + sz * 0.42, lo + sz * 0.12), (lo + sz * 0.52, lo + sz * 0.26), (hi, lo + sz * 0.26), (hi, hi - sz * 0.08), (lo, hi - sz * 0.08)], fill=in_c)
    elif fam == "padlock_solid":
        sw_lk = max(5, int(round(rng.uniform(4.8, 6.8))))
        d.arc([lo + sz * 0.22, lo + sz * 0.02, hi - sz * 0.22, c + sz * 0.04], start=180, end=360, fill=in_c, width=sw_lk)
        d.rounded_rectangle([lo + sz * 0.11, c - sz * 0.06, hi - sz * 0.11, hi - sz * 0.03], radius=6, fill=in_c)
        if rng.random() < 0.40:
            _draw_cutout_glyph(d, c, c + sz * 0.20, sz * 0.48, "keyhole", bg_c)
    elif fam == "padlock_out":
        d.arc([lo + sz * 0.22, lo + sz * 0.02, hi - sz * 0.22, c + sz * 0.04], start=180, end=360, fill=in_c, width=sw)
        d.rounded_rectangle([lo + sz * 0.12, c - sz * 0.04, hi - sz * 0.12, hi - sz * 0.04], radius=6, outline=in_c, width=sw)
        d.line([(c, c + sz * 0.14), (c, c + sz * 0.28)], fill=in_c, width=sw_thin)
    elif fam == "home_solid":
        d.polygon([(c, lo + sz * 0.04), (hi, c), (hi - sz * 0.12, c), (hi - sz * 0.12, hi - sz * 0.04), (lo + sz * 0.12, hi - sz * 0.04), (lo + sz * 0.12, c), (lo, c)], fill=in_c)
        d.rectangle([c - sz * 0.12, c + sz * 0.12, c + sz * 0.12, hi - sz * 0.04], fill=bg_c)
    elif fam == "bell_solid":
        d.chord([lo + sz * 0.18, lo + sz * 0.10, hi - sz * 0.18, c + sz * 0.30], start=180, end=360, fill=in_c)
        d.polygon([(lo + sz * 0.18, c + sz * 0.08), (hi - sz * 0.18, c + sz * 0.08), (hi - sz * 0.06, hi - sz * 0.18), (lo + sz * 0.06, hi - sz * 0.18)], fill=in_c)
        d.ellipse([c - sz * 0.10, hi - sz * 0.18, c + sz * 0.10, hi], fill=in_c)
    elif fam == "bell_out":
        r_b = rng.random()
        if r_b < 0.45:
            y_bot = hi - sz * float(rng.uniform(0.12, 0.25))
            d.arc([lo + sz * 0.14, lo + sz * 0.04, hi - sz * 0.14, c + sz * 0.12], start=180, end=360, fill=in_c, width=sw)
            d.polygon([(lo + sz * 0.14, c - sz * 0.10), (hi - sz * 0.14, c - sz * 0.10), (hi - sz * 0.05, y_bot), (lo + sz * 0.05, y_bot)], outline=in_c, width=sw)
            if rng.random() < 0.30:
                d.arc([c - sz * 0.11, y_bot - sz * 0.04, c + sz * 0.11, min(hi, y_bot + sz * 0.14)], start=0, end=180, fill=in_c, width=sw_thin)
        elif r_b < 0.72:
            d.arc([lo + sz * 0.16, lo + sz * 0.02, hi - sz * 0.16, c + sz * 0.16], start=180, end=360, fill=in_c, width=sw)
            d.polygon([(lo + sz * 0.16, c - sz * 0.10), (hi - sz * 0.16, c - sz * 0.10), (hi - sz * 0.05, hi - sz * 0.18), (lo + sz * 0.05, hi - sz * 0.18)], outline=in_c, width=sw)
        else:
            d.arc([lo + sz * 0.20, lo + sz * 0.10, hi - sz * 0.20, c + sz * 0.25], start=180, end=360, fill=in_c, width=sw)
            d.line([(lo + sz * 0.20, c + sz * 0.04), (lo + sz * 0.08, hi - sz * 0.18), (hi - sz * 0.08, hi - sz * 0.18), (hi - sz * 0.20, c + sz * 0.04)], fill=in_c, width=sw, joint="curve")
            d.arc([c - sz * 0.12, hi - sz * 0.24, c + sz * 0.12, hi - sz * 0.02], start=0, end=180, fill=in_c, width=sw_thin)
    elif fam == "trash_solid":
        d.rectangle([lo + sz * 0.12, lo + sz * 0.14, hi - sz * 0.12, lo + sz * 0.26], fill=in_c)
        d.rectangle([c - sz * 0.16, lo + sz * 0.04, c + sz * 0.16, lo + sz * 0.16], fill=in_c)
        d.polygon([(lo + sz * 0.18, lo + sz * 0.30), (hi - sz * 0.18, lo + sz * 0.30), (hi - sz * 0.24, hi - sz * 0.04), (lo + sz * 0.24, hi - sz * 0.04)], fill=in_c)
        for sx in (-0.12, 0.0, 0.12):
            d.line([(c + sz * sx, lo + sz * 0.40), (c + sz * sx * 0.85, hi - sz * 0.14)], fill=bg_c, width=max(2, sw_thin - 1))
    elif fam in ("gear_solid", "gear_out"):
        n_t = int(rng.choice([6, 8]))
        r_o, r_i = sz * 0.46, sz * 0.33
        for ti in range(n_t):
            ang = 2 * math.pi * ti / n_t
            px, py = c + sz * 0.39 * math.cos(ang), c + sz * 0.39 * math.sin(ang)
            r_b = sz * 0.10
            d.ellipse([px - r_b, py - r_b, px + r_b, py + r_b], fill=in_c)
        if fam == "gear_solid":
            d.ellipse([c - r_i, c - r_i, c + r_i, c + r_i], fill=in_c)
            r_h = sz * 0.16
            d.ellipse([c - r_h, c - r_h, c + r_h, c + r_h], fill=bg_c)
        else:
            d.ellipse([c - r_i, c - r_i, c + r_i, c + r_i], fill=bg_c, outline=in_c, width=sw)
            r_h = sz * 0.13
            d.ellipse([c - r_h, c - r_h, c + r_h, c + r_h], outline=in_c, width=sw_thin)
    elif fam == "star_solid":
        d.polygon(_poly_star(c, c + sz * 0.03, sz * 0.47, sz * 0.20, n_pts=5), fill=in_c)
    elif fam == "heart_solid":
        r = sz * 0.23
        d.ellipse([c - sz * 0.42, lo + sz * 0.08, c - sz * 0.42 + 2 * r, lo + sz * 0.08 + 2 * r], fill=in_c)
        d.ellipse([c + sz * 0.42 - 2 * r, lo + sz * 0.08, c + sz * 0.42, lo + sz * 0.08 + 2 * r], fill=in_c)
        d.polygon([(c - sz * 0.41, lo + sz * 0.34), (c + sz * 0.41, lo + sz * 0.34), (c, hi - sz * 0.04)], fill=in_c)
    elif fam == "pin_solid":
        r = sz * 0.30
        d.ellipse([c - r, lo + sz * 0.04, c + r, lo + sz * 0.04 + 2 * r], fill=in_c)
        d.polygon([(c - r * 0.92, lo + sz * 0.40), (c + r * 0.92, lo + sz * 0.40), (c, hi - sz * 0.02)], fill=in_c)
        r_i = sz * 0.12
        d.ellipse([c - r_i, lo + sz * 0.34 - r_i, c + r_i, lo + sz * 0.34 + r_i], fill=bg_c)
    elif fam == "cloud_solid":
        d.ellipse([lo + sz * 0.04, c - sz * 0.06, lo + sz * 0.48, hi - sz * 0.14], fill=in_c)
        d.ellipse([lo + sz * 0.22, lo + sz * 0.16, hi - sz * 0.22, hi - sz * 0.16], fill=in_c)
        d.ellipse([hi - sz * 0.44, c - sz * 0.02, hi - sz * 0.04, hi - sz * 0.14], fill=in_c)
        d.rectangle([lo + sz * 0.24, c, hi - sz * 0.24, hi - sz * 0.14], fill=in_c)
    elif fam == "key_solid":
        r = sz * 0.22
        d.ellipse([lo + sz * 0.04, c - r, lo + sz * 0.04 + 2 * r, c + r], fill=in_c)
        d.ellipse([lo + sz * 0.14, c - r * 0.42, lo + sz * 0.14 + r * 0.84, c + r * 0.42], fill=bg_c)
        d.rectangle([lo + sz * 0.42, c - sz * 0.07, hi - sz * 0.04, c + sz * 0.07], fill=in_c)
        d.rectangle([hi - sz * 0.24, c + sz * 0.04, hi - sz * 0.14, c + sz * 0.22], fill=in_c)
        d.rectangle([hi - sz * 0.10, c + sz * 0.04, hi - sz * 0.04, c + sz * 0.18], fill=in_c)
    elif fam == "tag_solid":
        d.polygon([(lo + sz * 0.06, lo + sz * 0.06), (c + sz * 0.06, lo + sz * 0.06), (hi - sz * 0.04, c + sz * 0.08), (c + sz * 0.08, hi - sz * 0.04), (lo + sz * 0.06, c + sz * 0.06)], fill=in_c)
        d.ellipse([lo + sz * 0.18, lo + sz * 0.18, lo + sz * 0.34, lo + sz * 0.34], fill=bg_c)
    elif fam == "cart_solid":
        d.line([(lo + sz * 0.04, lo + sz * 0.16), (lo + sz * 0.22, lo + sz * 0.16), (lo + sz * 0.34, c + sz * 0.14), (hi - sz * 0.08, c + sz * 0.14)], fill=in_c, width=sw, joint="curve")
        d.polygon([(lo + sz * 0.26, lo + sz * 0.28), (hi - sz * 0.06, lo + sz * 0.28), (hi - sz * 0.14, c + sz * 0.12), (lo + sz * 0.34, c + sz * 0.12)], fill=in_c)
        d.ellipse([lo + sz * 0.30, hi - sz * 0.24, lo + sz * 0.46, hi - sz * 0.08], fill=in_c)
        d.ellipse([hi - sz * 0.30, hi - sz * 0.24, hi - sz * 0.14, hi - sz * 0.08], fill=in_c)
    elif fam == "printer_solid":
        d.rectangle([lo + sz * 0.22, lo + sz * 0.04, hi - sz * 0.22, lo + sz * 0.30], fill=in_c)
        d.rounded_rectangle([lo + sz * 0.04, lo + sz * 0.28, hi - sz * 0.04, c + sz * 0.22], radius=6, fill=in_c)
        d.rectangle([lo + sz * 0.22, c + sz * 0.08, hi - sz * 0.22, hi - sz * 0.04], fill=bg_c, outline=in_c, width=sw_thin)
    elif fam == "camera_solid":
        d.polygon([(lo + sz * 0.26, lo + sz * 0.18), (lo + sz * 0.36, lo + sz * 0.08), (hi - sz * 0.36, lo + sz * 0.08), (hi - sz * 0.26, lo + sz * 0.18)], fill=in_c)
        d.rounded_rectangle([lo + sz * 0.04, lo + sz * 0.20, hi - sz * 0.04, hi - sz * 0.10], radius=6, fill=in_c)
        r = sz * 0.17
        d.ellipse([c - r, c + sz * 0.06 - r, c + r, c + sz * 0.06 + r], fill=bg_c)
        r2 = sz * 0.08
        d.ellipse([c - r2, c + sz * 0.06 - r2, c + r2, c + sz * 0.06 + r2], fill=in_c)
    elif fam == "doc_solid":
        fold = sz * 0.26
        d.polygon([(lo + sz * 0.14, lo + sz * 0.04), (hi - sz * 0.14 - fold, lo + sz * 0.04), (hi - sz * 0.14, lo + sz * 0.04 + fold), (hi - sz * 0.14, hi - sz * 0.04), (lo + sz * 0.14, hi - sz * 0.04)], fill=in_c)
        for ry in (0.44, 0.62, 0.78):
            d.line([(lo + sz * 0.26, lo + sz * ry), (hi - sz * 0.26, lo + sz * ry)], fill=bg_c, width=max(3, sw_thin - 1))
    elif fam == "chart_bar_solid":
        d.line([(lo + sz * 0.08, lo + sz * 0.08), (lo + sz * 0.08, hi - sz * 0.08), (hi - sz * 0.06, hi - sz * 0.08)], fill=in_c, width=sw_thin)
        for bi, bh in enumerate((0.30, 0.62, 0.45)):
            bx0 = lo + sz * (0.20 + bi * 0.24)
            d.rectangle([bx0, hi - sz * 0.16 - sz * bh, bx0 + sz * 0.16, hi - sz * 0.14], fill=in_c)
    elif fam == "envelope_out":
        ey = sz * float(rng.uniform(0.13, 0.22))
        sw_e = max(2, int(round(rng.uniform(2.8, 5.6))))
        d.rectangle([lo + sz * 0.04, lo + ey, hi - sz * 0.04, hi - ey], outline=in_c, width=sw_e)
        d.line([(lo + sz * 0.06, lo + ey + 1), (c, c + sz * 0.06), (hi - sz * 0.06, lo + ey + 1)], fill=in_c, width=max(2, sw_e - 1), joint="curve")
    elif fam == "magnifier_out":
        r = sz * 0.28
        cx_l, cy_l = lo + sz * 0.40, lo + sz * 0.40
        d.ellipse([cx_l - r, cy_l - r, cx_l + r, cy_l + r], outline=in_c, width=sw)
        d.line([(cx_l + r * 0.68, cy_l + r * 0.68), (hi - sz * 0.06, hi - sz * 0.06)], fill=in_c, width=max(5, sw + 1))
    elif fam == "clock_out":
        d.ellipse([lo + sz * 0.06, lo + sz * 0.06, hi - sz * 0.06, hi - sz * 0.06], outline=in_c, width=sw)
        d.line([(c, lo + sz * 0.22), (c, c), (c + sz * 0.22, c + sz * 0.08)], fill=in_c, width=sw_thin, joint="curve")
    elif fam == "globe_out":
        d.ellipse([lo + sz * 0.06, lo + sz * 0.06, hi - sz * 0.06, hi - sz * 0.06], outline=in_c, width=sw_thin)
        d.ellipse([c - sz * 0.22, lo + sz * 0.06, c + sz * 0.22, hi - sz * 0.06], outline=in_c, width=max(3, sw_thin - 1))
        d.line([(lo + sz * 0.08, c), (hi - sz * 0.08, c)], fill=in_c, width=max(3, sw_thin - 1))
    elif fam == "calendar_out":
        d.rectangle([lo + sz * 0.06, lo + sz * 0.16, hi - sz * 0.06, hi - sz * 0.06], outline=in_c, width=sw_thin)
        d.line([(lo + sz * 0.06, lo + sz * 0.36), (hi - sz * 0.06, lo + sz * 0.36)], fill=in_c, width=sw_thin)
        d.line([(lo + sz * 0.28, lo + sz * 0.06), (lo + sz * 0.28, lo + sz * 0.22)], fill=in_c, width=sw_thin)
        d.line([(hi - sz * 0.28, lo + sz * 0.06), (hi - sz * 0.28, lo + sz * 0.22)], fill=in_c, width=sw_thin)
        for gx in (0.28, 0.50, 0.72):
            for gy in (0.54, 0.74):
                px, py = lo + sz * gx, lo + sz * gy
                d.rectangle([px - 2, py - 2, px + 2, py + 2], fill=in_c)
    elif fam == "chat_out":
        d.rounded_rectangle([lo + sz * 0.06, lo + sz * 0.10, hi - sz * 0.06, hi - sz * 0.24], radius=6, outline=in_c, width=sw_thin)
        d.polygon([(lo + sz * 0.24, hi - sz * 0.26), (lo + sz * 0.44, hi - sz * 0.26), (lo + sz * 0.22, hi - sz * 0.04)], fill=in_c)
    elif fam == "extlink_out":
        d.line([(c - sz * 0.04, lo + sz * 0.22), (lo + sz * 0.10, lo + sz * 0.22), (lo + sz * 0.10, hi - sz * 0.08), (hi - sz * 0.20, hi - sz * 0.08), (hi - sz * 0.20, c)], fill=in_c, width=sw_thin)
        d.line([(c - sz * 0.04, c + sz * 0.04), (hi - sz * 0.08, lo + sz * 0.08)], fill=in_c, width=sw_thin)
        d.line([(c + sz * 0.16, lo + sz * 0.08), (hi - sz * 0.08, lo + sz * 0.08), (hi - sz * 0.08, lo + sz * 0.34)], fill=in_c, width=sw_thin, joint="curve")
    elif fam == "wifi_out":
        for rad in (0.44, 0.28):
            r = sz * rad
            d.arc([c - r, hi - sz * 0.22 - r, c + r, hi - sz * 0.22 + r], start=220, end=320, fill=in_c, width=sw_thin)
        r0 = sz * 0.08
        d.ellipse([c - r0, hi - sz * 0.24 - r0, c + r0, hi - sz * 0.24 + r0], fill=in_c)
    elif fam == "sliders_out":
        for i_y, kx in enumerate((0.35, 0.68, 0.45)):
            yy = lo + sz * (0.22 + i_y * 0.28)
            d.line([(lo + sz * 0.08, yy), (hi - sz * 0.08, yy)], fill=in_c, width=sw_thin)
            r = sz * 0.09
            d.ellipse([lo + sz * kx - r, yy - r, lo + sz * kx + r, yy + r], fill=bg_c, outline=in_c, width=sw_thin)
    elif fam == "paperclip_out":
        d.arc([lo + sz * 0.24, lo + sz * 0.06, hi - sz * 0.24, lo + sz * 0.50], start=180, end=360, fill=in_c, width=sw_thin)
        d.line([(hi - sz * 0.24, lo + sz * 0.26), (hi - sz * 0.24, hi - sz * 0.20)], fill=in_c, width=sw_thin)
        d.arc([lo + sz * 0.24, c, hi - sz * 0.24, hi - sz * 0.06], start=0, end=180, fill=in_c, width=sw_thin)
        d.line([(lo + sz * 0.24, hi - sz * 0.26), (lo + sz * 0.24, lo + sz * 0.32), (c + sz * 0.06, lo + sz * 0.32), (c + sz * 0.06, hi - sz * 0.26)], fill=in_c, width=sw_thin)
    elif fam == "eye_out":
        d.arc([lo + sz * 0.04, lo + sz * 0.18, hi - sz * 0.04, hi - sz * 0.10], start=200, end=340, fill=in_c, width=sw_thin)
        d.arc([lo + sz * 0.04, lo + sz * 0.10, hi - sz * 0.04, hi - sz * 0.18], start=20, end=160, fill=in_c, width=sw_thin)
        r = sz * 0.16
        d.ellipse([c - r, c - r, c + r, c + r], fill=in_c)
    elif fam == "download_out":
        d.line([(c, lo + sz * 0.10), (c, c + sz * 0.14)], fill=in_c, width=sw)
        d.polygon([(c - sz * 0.22, c), (c + sz * 0.22, c), (c, c + sz * 0.22)], fill=in_c)
        d.line([(lo + sz * 0.10, c + sz * 0.12), (lo + sz * 0.10, hi - sz * 0.10), (hi - sz * 0.10, hi - sz * 0.10), (hi - sz * 0.10, c + sz * 0.12)], fill=in_c, width=sw_thin)
    elif fam == "checkbox_out":
        sw_cb = max(3, int(round(rng.uniform(3.4, 5.8))))
        rad_cb = int(rng.integers(4, 10))
        d.rounded_rectangle([lo + sz * 0.10, lo + sz * 0.10, hi - sz * 0.10, hi - sz * 0.10], radius=rad_cb, outline=in_c, width=sw_cb)
        d.line([(lo + sz * 0.24, c + sz * 0.04), (c - sz * 0.04, hi - sz * 0.24), (hi - sz * 0.20, lo + sz * 0.24)], fill=in_c, width=sw_cb, joint="curve")
    elif fam == "phone_out":
        d.rounded_rectangle([lo + sz * 0.24, lo + sz * 0.06, hi - sz * 0.24, hi - sz * 0.06], radius=4, outline=in_c, width=sw_thin)
        d.ellipse([c - 2, hi - sz * 0.18, c + 2, hi - sz * 0.12], fill=in_c)
    elif fam == "mini_qr":
        cells = int(rng.choice([3, 4, 7]))
        cs = sz / cells
        for gy in range(cells):
            for gx in range(cells):
                if cells <= 4:
                    on = ((gx + gy) % 2 == 0) if rng.random() < 0.4 else (rng.random() < 0.55)
                else:
                    finder = (gx < 3 and gy < 3) or (gx >= cells - 3 and gy < 3) or (gx < 3 and gy >= cells - 3)
                    if finder:
                        border = gx in (0, 2, cells - 3, cells - 1) or gy in (0, 2, cells - 3, cells - 1)
                        on = border or ((gx == 1 or gx == cells - 2) and (gy == 1 or gy == cells - 2))
                    else:
                        on = rng.random() < 0.45
                if on:
                    x0, y0 = lo + gx * cs, lo + gy * cs
                    d.rectangle([x0, y0, x0 + cs, y0 + cs], fill=in_c)
    else:  # proc_glyph (unlearned foreign/complex glyph strokes)
        n_st = int(rng.integers(3, 6))
        for _ in range(n_st):
            x0 = rng.uniform(lo + sz * 0.10, hi - sz * 0.10)
            y0 = rng.uniform(lo + sz * 0.10, hi - sz * 0.10)
            x1 = rng.uniform(lo + sz * 0.10, hi - sz * 0.10)
            y1 = rng.uniform(lo + sz * 0.10, hi - sz * 0.10)
            if rng.random() < 0.4:
                xa, xb = min(x0, x1), max(x0, x1) + 6
                ya, yb = min(y0, y1), max(y0, y1) + 6
                d.arc([xa, ya, xb, yb], start=int(rng.integers(0, 180)), end=int(rng.integers(190, 360)), fill=in_c, width=sw_thin)
            else:
                d.line([(x0, y0), (x1, y1)], fill=in_c, width=sw_thin)

    arr = np.asarray(im, dtype=np.uint8)
    mask_ink = (arr < int(0.5 * (ink + bg))) if bg > ink else (arr > int(0.5 * (ink + bg)))
    ys, xs = np.nonzero(mask_ink)
    if len(ys) < 4 or len(xs) < 4:
        return draw_procedural_icon(rng, target_h, ink=ink, bg=bg, fam="badge_circle", keep_square_box=keep_square_box)
    if keep_square_box:
        patch = arr
        out_w, out_h = int(target_h), int(target_h)
    else:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        patch = arr[max(0, y0 - 2):min(S_CANVAS, y1 + 2), max(0, x0 - 2):min(S_CANVAS, x1 + 2)]
        ph, pw = patch.shape
        out_w, out_h = max(6, int(round(pw * float(target_h) / max(ph, 1)))), int(target_h)
    r_p = rng.random()
    if r_p < 0.50:
        res = np.asarray(Image.fromarray(patch, mode="L").resize((out_w, out_h), Image.Resampling.LANCZOS), dtype=np.uint8)
    elif r_p < 0.70:
        res = np.asarray(Image.fromarray(patch, mode="L").resize((out_w, out_h), Image.Resampling.BICUBIC), dtype=np.uint8)
    else:
        res = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_AREA)
    if keep_square_box:
        cols = np.where((res < int(0.5 * (ink + bg) + 45)).any(axis=0))[0] if bg > ink else np.where((res > int(0.5 * (ink + bg) - 45)).any(axis=0))[0]
        if len(cols) >= 2:
            res = res[:, max(0, int(cols.min()) - 1) : min(res.shape[1], int(cols.max()) + 2)]
    return res


def _draw_unlearned_script_patch(rng, target_h, bg=255):
    """Render an unlearned Cyrillic/Greek/Hangul/Thai/Devanagari patch using open fonts in FONT_DIR / OTHER_FONT_DIR."""
    pool = []
    if CYR_FONTS:
        pool.append(("cyr", CYRILLIC_UNLEARNED, CYR_FONTS))
    if GRK_FONTS:
        pool.append(("grk", GREEK_UNLEARNED, GRK_FONTS))
    pool.extend(OTHER_SCRIPT_POOLS)
    if not pool:
        return draw_procedural_icon(rng, target_h, ink=int(rng.integers(0, 80)), bg=bg, fam="proc_glyph")
    _, chars_p, f_list = pool[int(rng.integers(len(pool)))]
    fp = str(rng.choice(f_list))
    txt = "".join(rng.choice(chars_p, int(rng.integers(1, 6))))
    fs = int(rng.integers(22, 36))
    ft = S.font(fp, 0, fs)
    im = Image.new("L", (int(fs * len(txt) * 1.6) + 20, fs * 2 + 12), int(bg))
    d = ImageDraw.Draw(im)
    d.text((8, int(fs * 0.3)), txt, font=ft, fill=int(rng.integers(0, 85)))
    arr = np.asarray(im, dtype=np.uint8)
    ys, xs = np.where(arr < int(bg) - 30)
    if len(ys) < 4:
        return draw_procedural_icon(rng, target_h, ink=0, bg=bg, fam="proc_glyph")
    patch = arr[max(0, int(ys.min()) - 2):int(ys.max()) + 3, max(0, int(xs.min()) - 2):int(xs.max()) + 3]
    w_out = max(10, int(round(patch.shape[1] * float(target_h) / max(patch.shape[0], 1))))
    return cv2.resize(patch, (w_out, int(target_h)), interpolation=cv2.INTER_AREA)


def _render_text_patch(rng, s, H=32, fs_range=(14, 38), pad_y_frac=None):
    jf = _pick_font_for(rng, s)
    lf = None
    if LAT_FONTS and rng.random() < 0.35:
        lf_c = str(rng.choice(LAT_FONTS))
        if _glyph_ok_any(lf_c, "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-/", 0):
            lf = lf_c
    fs = int(rng.integers(fs_range[0], fs_range[1]))
    track = int(rng.choice([0, 0, 0, 1, 2]))
    pad_l, pad_r = int(rng.integers(2, max(3, fs))), int(rng.integers(2, max(3, fs)))
    est = int(fs * (len(s) + 3) * 1.2) + pad_l + pad_r + track * len(s)
    im = Image.new("L", (max(32, est), max(36, fs * 3)), 255)
    d = ImageDraw.Draw(im)
    y0 = max(6, fs)
    _, x1 = S.draw_line(rng, d, pad_l, y0, s, fs, jf, lf, 0, track)
    a = np.asarray(im, dtype=np.uint8)
    sub = a[:, :min(a.shape[1], int(x1) + pad_r)]
    ys, xs = np.where(sub < 220)
    if len(ys) < 4:
        return None
    py = max(2, int((pad_y_frac if pad_y_frac is not None else rng.uniform(0.06, 0.24)) * fs))
    ya, yb = max(0, int(ys.min()) - py), min(sub.shape[0], int(ys.max()) + 1 + py)
    xa = max(0, int(xs.min()) - int(rng.integers(0, 8)))
    xb = min(sub.shape[1], int(xs.max()) + 1 + int(rng.integers(0, 8)))
    cropped = sub[ya:yb, xa:xb]
    if cropped.shape[0] < 6 or cropped.shape[1] < 6:
        return None
    nw = max(12, int(round(cropped.shape[1] * float(H) / cropped.shape[0])))
    return cv2.resize(cropped, (nw, H), interpolation=cv2.INTER_AREA if cropped.shape[0] >= H else cv2.INTER_CUBIC)


_PILL_PASTEL_PALETTES = [
    # (fill_rgb, text_rgb, border_rgb)
    ((254, 226, 226), (153, 27, 27), (235, 175, 175)),   # red/pink pastel (高)
    ((254, 242, 199), (145, 64, 13), (235, 200, 145)),   # amber pastel (中)
    ((223, 241, 254), (7, 88, 133), (160, 195, 225)),    # sky pastel (低)
    ((220, 250, 232), (20, 108, 52), (165, 220, 175)),   # mint pastel (済/完)
    ((242, 228, 254), (96, 36, 148), (205, 170, 228)),   # lavender pastel
    ((235, 238, 244), (36, 44, 58), (185, 192, 204)),    # neutral gray pill
]
_PILL_SOLID_PALETTES = [
    ((198, 38, 34), (252, 252, 252), (140, 24, 22)),
    ((26, 138, 64), (252, 252, 252), (18, 98, 44)),
    ((22, 46, 108), (252, 252, 252), (14, 30, 72)),
    ((218, 108, 18), (252, 252, 252), (168, 76, 10)),
    ((124, 46, 168), (252, 252, 252), (88, 30, 120)),
    ((20, 40, 105), (248, 224, 38), (12, 24, 68)),
]


def _render_pill_badge_patch(rng, max_w=288):
    """Render single/short kanji & ASCII inside colored/pastel rounded-rect or capsule pill + border,
    processed through production project_color_crop_u8 / _polar(..., 'color') so IconSegNet learns
    colored pill borders containing learned text are NOT icons (target=0.0)."""
    tok = str(rng.choice(PILL_BADGE_TOKENS))
    jf = _pick_font_for(rng, tok)
    fs = int(rng.integers(12, 28))
    ft = S.font(jf[0], jf[1], fs) if isinstance(jf, tuple) else S.font(jf, 0, fs)

    if rng.random() < 0.72:
        fill_rgb, txt_rgb, bd_rgb = _PILL_PASTEL_PALETTES[int(rng.integers(len(_PILL_PASTEL_PALETTES)))]
        if rng.random() < 0.35:
            # Random pastel variant
            fill_rgb = tuple(int(v) for v in rng.integers(196, 255, 3))
            txt_rgb = tuple(int(v) for v in rng.integers(10, 115, 3))
            bd_rgb = tuple(max(0, c - int(rng.integers(25, 60))) for c in fill_rgb)
    else:
        fill_rgb, txt_rgb, bd_rgb = _PILL_SOLID_PALETTES[int(rng.integers(len(_PILL_SOLID_PALETTES)))]

    page_bg = (250, 246, 244) if rng.random() < 0.6 else (234, 243, 254)
    tmp = Image.new("RGB", (max(48, fs * (len(tok) + 3)), fs * 3), page_bg)
    dt = ImageDraw.Draw(tmp)
    bbox = dt.textbbox((10, fs), tok, font=ft)
    tw = max(8, bbox[2] - bbox[0])
    th = max(8, bbox[3] - bbox[1])

    pad_px = int(rng.integers(4, max(6, int(0.55 * fs))))
    pad_py = int(rng.integers(3, max(5, int(0.35 * fs))))
    pw = max(tw + 2 * pad_px, int(th * (1.25 if len(tok) == 1 else 1.5)))
    ph = th + 2 * pad_py
    outer_m = int(rng.integers(4, 14))
    cw, ch = pw + 2 * outer_m, ph + 2 * outer_m
    im = Image.new("RGB", (cw, ch), page_bg)
    d = ImageDraw.Draw(im)

    is_capsule = bool(rng.random() < 0.50)
    rad = max(3, ph // 2) if is_capsule else int(rng.choice([0, 3, 4, 6, 8, min(10, max(4, ph // 3))]))
    bd_w = int(rng.choice([0, 1, 1, 2, 3]))
    d.rounded_rectangle(
        [outer_m, outer_m, outer_m + pw, outer_m + ph],
        radius=rad,
        fill=fill_rgb,
        outline=(bd_rgb if bd_w > 0 else None),
        width=bd_w,
    )
    tx = outer_m + (pw - tw) * 0.5 - (bbox[0] - 10)
    ty = outer_m + (ph - th) * 0.5 - (bbox[1] - fs)
    d.text((tx, ty), tok, font=ft, fill=txt_rgb)

    rgb = np.asarray(im, dtype=np.uint8)
    bgr = rgb[:, :, ::-1].copy()

    # Vary crop framing: full pill with margin vs tight/slightly clipped pill border matching d4_clean
    mode = rng.random()
    if mode < 0.45:
        c_bgr = bgr
    elif mode < 0.80:
        mx = max(0, outer_m - int(rng.integers(0, 4)))
        my = max(0, outer_m - int(rng.integers(0, 4)))
        c_bgr = bgr[my : ch - my, mx : cw - mx]
    else:
        # Tight text-centered crop touching/clipping pill top/bottom border
        pad_c = int(rng.integers(1, 5))
        y0 = max(0, outer_m + pad_py - pad_c)
        y1 = min(ch, outer_m + ph - pad_py + pad_c)
        x0 = max(0, outer_m + pad_px // 2 - pad_c)
        x1 = min(cw, outer_m + pw - pad_px // 2 + pad_c)
        c_bgr = bgr[y0:y1, x0:x1]

    if c_bgr.shape[0] < 8 or c_bgr.shape[1] < 8:
        c_bgr = bgr
    g_crop = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2GRAY)
    if rng.random() < 0.20:
        out = _pipe_finish(_pipe_polar(g_crop, "color"), trim_v=float(np.median(g_crop)) < 165.0)
    else:
        proj_u8, trim_v, skip = project_color_crop_u8(c_bgr, g_crop, pol="color")
        if skip or proj_u8 is None:
            out = _pipe_finish(_pipe_polar(g_crop, "color"), trim_v=float(np.median(g_crop)) < 165.0)
        else:
            out = _pipe_finish(proj_u8, trim_v=trim_v)
    if out.shape[1] > max_w:
        out = cv2.resize(out, (max_w, 32), interpolation=cv2.INTER_AREA)
    return _apply_degradations(rng, out, allow_seal=False, allow_lowres=True)


def _render_single_cell_patch(rng, max_w=288):
    """Render single digits ('0','3','4','8',...), symbols ('※','÷','±','①..⑳'), or single kanji
    centered in narrow/padded table cells (matching k=463 '0' in 26x32px) as target=0.0."""
    tok = str(rng.choice(SINGLE_CELL_TOKENS))
    jf = _pick_font_for(rng, tok)
    fs = int(rng.integers(9, 28))
    ft = S.font(jf[0], jf[1], fs) if isinstance(jf, tuple) else S.font(jf, 0, fs)
    im = Image.new("L", (fs * 4, fs * 4), 255)
    d = ImageDraw.Draw(im)
    d.text((fs, fs), tok, font=ft, fill=0)
    arr = np.asarray(im, dtype=np.uint8)
    ys, xs = np.where(arr < 220)
    if len(ys) < 4:
        return None
    gy0, gy1 = int(ys.min()), int(ys.max()) + 1
    gx0, gx1 = int(xs.min()), int(xs.max()) + 1
    gh, gw = gy1 - gy0, gx1 - gx0
    # Cell-style padding (often taller vertical margin so small glyph sits centered in 24..36px)
    py_t = int(rng.integers(max(2, int(0.15 * gh)), max(5, int(0.85 * gh))))
    py_b = int(rng.integers(max(2, int(0.15 * gh)), max(5, int(0.85 * gh))))
    px_l = int(rng.integers(max(2, int(0.20 * gw)), max(5, int(0.95 * gw))))
    px_r = int(rng.integers(max(2, int(0.20 * gw)), max(5, int(0.95 * gw))))
    sub = arr[max(0, gy0 - py_t):min(arr.shape[0], gy1 + py_b), max(0, gx0 - px_l):min(arr.shape[1], gx1 + px_r)].copy()
    if sub.shape[0] < 6 or sub.shape[1] < 4:
        return None
    if rng.random() < 0.25:
        bd = int(rng.integers(150, 218))
        if rng.random() < 0.5:
            sub[0, :] = bd
            sub[-1, :] = bd
        else:
            sub[:, 0] = bd
            sub[:, -1] = bd
    nw = int(np.clip(round(sub.shape[1] * 32.0 / max(sub.shape[0], 1)), 16, max_w))
    out = cv2.resize(sub, (nw, 32), interpolation=cv2.INTER_AREA if sub.shape[0] >= 32 else cv2.INTER_CUBIC)
    return _apply_degradations(rng, out, allow_seal=False, allow_lowres=True)


def _apply_degradations(rng, a, allow_seal=False, allow_lowres=True):
    h, w = a.shape
    bg = float(rng.uniform(208, 255))
    ink = float(rng.uniform(0, min(85.0, bg - 95.0)))
    f = ink + (a.astype(np.float32) / 255.0) * (bg - ink)
    if allow_seal and rng.random() < 0.25:
        im_s = Image.fromarray(np.clip(f, 0, 255).astype(np.uint8), mode="L")
        ds = ImageDraw.Draw(im_s)
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(10, 24))
        ds.ellipse([cx - r, cy - r, cx + r, cy + r], outline=int(rng.integers(115, 195)), width=int(rng.integers(1, 3)))
        f = np.asarray(im_s, dtype=np.float32)
    if rng.random() < 0.28 and w >= 12:
        k = np.ones((2, 2), np.uint8)
        if rng.random() < 0.65:
            f = cv2.erode(f, k)
        else:
            f = cv2.dilate(f, k)
    if rng.random() < 0.55:
        f = cv2.GaussianBlur(f, (0, 0), float(rng.uniform(0.25, 0.95)))
    if allow_lowres and rng.random() < 0.22 and w >= 24:
        h2 = int(rng.integers(11, 22))
        w2 = max(8, int(round(w * h2 / 32.0)))
        sm = cv2.resize(f, (w2, h2), interpolation=cv2.INTER_AREA)
        f = cv2.resize(sm, (w, 32), interpolation=cv2.INTER_CUBIC if rng.random() < 0.7 else cv2.INTER_LINEAR)
    if rng.random() < 0.65:
        f = f + rng.normal(0, float(rng.uniform(0.8, 7.5)), f.shape)
    out = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.55:
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 96))])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return out


def _hard_neg_text(rng):
    k = rng.random()
    if k < 0.18:
        return str(rng.choice(HARD_NEG_TOKENS))
    if k < 0.36:
        # Leading footnote symbols ('※', '÷', '±', '①'..'⑳') and inline symbols
        c1 = str(rng.choice(FOOTNOTE_PREFIXES if rng.random() < 0.65 else (CIRCLED_NEG + SYM_NEG)))
        if rng.random() < 0.28:
            return c1
        w = CS.jp_word_clean(rng) if rng.random() < 0.6 else CS.rand_line_clean(rng, max_chars=20)
        if c1 in ("÷", "±") and rng.random() < 0.55:
            return f"{CS.jp_word_clean(rng)} {c1} {CS.jp_word_clean(rng)}"
        return f"{c1}{w}" if rng.random() < 0.55 else f"{c1} {w}"
    if k < 0.56:
        # Dense Kanji & audit OOV phrases ('恒', '池田恒', '稟', '憑', '閾', '齟', '齬', '盾', etc.)
        if rng.random() < 0.35:
            return str(rng.choice(["池田恒", "松本恒一", "恒例点検", "池田 恒", "稟議閾値", "証憑齟齬", "矛盾解消", "ゼロトラスト", "ゼロ"]))
        n_k = int(rng.integers(1, 8))
        s = "".join(rng.choice(DENSE_AUDIT_KANJI, n_k))
        if rng.random() < 0.4:
            s = s + str(rng.choice(["書", "確認", "欄", "済", " 01", " ¥12,000"]))
        return s
    if k < 0.70:
        # Dense Kanji from full 3,459 CLEAN_V3_VOCAB
        return "".join(rng.choice(CLEAN_VOCAB_POOL, int(rng.integers(2, 10))))
    if k < 0.85:
        # Realistic audit codes / amounts / short tokens / symbols
        return CS.rand_line_clean(rng, max_chars=28)
    # Single or 2-3 symbol/kanji short tokens
    s1 = str(rng.choice(SYM_NEG + CIRCLED_NEG + DENSE_AUDIT_KANJI[:32] + ["1", "0", "8", "A", "B", "済", "印", "有", "無", "高", "中", "低", "恒", "※", "÷"]))
    return s1 if rng.random() < 0.6 else f"{s1}{str(rng.choice(SYM_NEG[:18]))}"


def _pure_neg_noise(rng):
    W = int(rng.integers(32, 320))
    H = 32
    k = rng.random()
    if k < 0.40:
        # Table borders / double lines / leader dots / underlines / empty cell frames
        a = np.full((H, W), int(rng.integers(220, 255)), np.uint8)
        for _ in range(int(rng.integers(1, 4))):
            col = int(rng.integers(0, 120))
            if rng.random() < 0.6:
                y = int(rng.integers(1, H - 1))
                cv2.line(a, (0, y), (W, y), col, int(rng.integers(1, 3)))
            else:
                x = int(rng.integers(2, W - 2))
                cv2.line(a, (x, 0), (x, H), col, int(rng.integers(1, 3)))
        if rng.random() < 0.35:
            for xx in range(6, W - 6, int(rng.integers(4, 9))):
                a[H // 2 : H // 2 + 2, xx : xx + 2] = int(rng.integers(20, 90))
        return _apply_degradations(rng, a, allow_seal=False, allow_lowres=False)
    if k < 0.75:
        # Bleed-through reversed faint text
        a, _ = CS.line_sample_clean(rng, max_w=min(W + 32, 420))
        bg = float(np.median(a))
        f = bg - (bg - a[:, ::-1].astype(np.float32)) * rng.uniform(0.10, 0.38)
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.5, 1.3))
        return np.clip(f, 0, 255).astype(np.uint8)[:, :480]
    # Fast paper grain / speckle / seal arc noise
    a = rng.normal(float(rng.uniform(225, 250)), float(rng.uniform(4, 14)), (H, W)).astype(np.float32)
    if rng.random() < 0.45:
        q = rng.random((H, W)) < rng.uniform(0.004, 0.03)
        a[q] = rng.uniform(40, 160)
    if rng.random() < 0.4:
        a = cv2.GaussianBlur(a, (0, 0), float(rng.uniform(0.4, 1.4)))
    return np.clip(a, 0, 255).astype(np.uint8)


def sample_icon_seg(rng, max_w=288):
    """Return (img_u8 [32, W], target_f32 [T4], sample_weight_f32 [T4]) where T4 = (W+3)//4."""
    p = rng.random()
    boxes = []

    if p < 0.46:
        # Pure learned text (pill badges + single cells + footnotes/dense kanji 9-15px + condensed logs + CS clean)
        img = None
        for _ in range(10):
            rk = rng.random()
            if rk < 0.28:
                a = _render_pill_badge_patch(rng, max_w=max_w)
            elif rk < 0.50:
                a = _render_single_cell_patch(rng, max_w=max_w)
            elif rk < 0.68:
                # Leading footnote symbol lines ('※', '÷', '±', '①'..'⑳') & dense kanji at 9-15px and normal sizes
                r_fn = rng.random()
                if r_fn < 0.45:
                    pre = str(rng.choice(FOOTNOTE_PREFIXES))
                    tail = CS.jp_word_clean(rng) if rng.random() < 0.55 else CS.rand_line_clean(rng, max_chars=18)
                    txt = f"{pre}{tail}" if rng.random() < 0.65 else f"{pre} {tail}"
                    if pre in ("÷", "±") and rng.random() < 0.5:
                        txt = f"{CS.jp_word_clean(rng)} {pre} {CS.jp_word_clean(rng)}"
                else:
                    txt = str(rng.choice(["池田恒", "松本恒一", "恒例監査", "稟議証憑", "閾値齟齬", "盾確認", "ゼロトラスト"])) if rng.random() < 0.5 else "".join(rng.choice(DENSE_AUDIT_KANJI, int(rng.integers(2, 7))))
                is_sm = bool(rng.random() < 0.50)
                a = _render_text_patch(rng, txt, H=32, fs_range=(9, 16) if is_sm else (16, 36))
                if a is not None:
                    a = _apply_degradations(rng, a, allow_seal=False, allow_lowres=True)
            elif rk < 0.80:
                d_n = int(rng.integers(1, 29))
                h_n = int(rng.integers(1, 9))
                b_n = int(rng.integers(1000000, 99999999999))
                el = round(float(rng.uniform(12.0, 499.9)), 1)
                hx = "".join(rng.choice(list("0123456789abcdef")) for _ in range(12))
                full_log = (
                    f"2025-12-{d_n:02d}T02:00:0{int(rng.integers(0, 9))}Z [INFO] "
                    f"job=BK-202512{d_n:02d}-0{h_n} host=DB0{h_n} status=OK "
                    f"bytes={b_n:,} sha256-{hx} elapsed={el}s {el}タ 対象ノード:DB0{h_n}/SV-002"
                )
                seg_len = int(rng.integers(30, min(86, len(full_log) + 1)))
                s0 = int(rng.integers(0, max(1, len(full_log) - seg_len + 1)))
                txt = full_log[s0 : s0 + seg_len].strip() or full_log[:seg_len]
                a = _render_text_patch(rng, txt, H=32)
                if a is not None:
                    fx = float(rng.uniform(0.38, 0.76))
                    nw = min(max_w, max(24, int(round(a.shape[1] * fx))))
                    a = cv2.resize(a, (nw, 32), interpolation=cv2.INTER_AREA)
                    a = _apply_degradations(rng, a, allow_seal=False, allow_lowres=True)
            elif rk < 0.92:
                txt = _hard_neg_text(rng) if rng.random() < 0.72 else CS.rand_line_clean(rng, max_chars=22)
                a = _render_text_patch(rng, txt, H=32)
                if a is not None:
                    if rng.random() < 0.14:
                        a = a.copy()
                        for yy in (int(rng.integers(0, 5)), int(rng.integers(27, 32))):
                            if rng.random() < 0.65:
                                cv2.line(a, (0, yy), (a.shape[1], yy), int(rng.integers(20, 120)), 1)
                    a = _apply_degradations(rng, a, allow_seal=True, allow_lowres=True)
            else:
                a, _ = CS.line_sample_clean(rng, max_w=min(384, max_w), max_chars=22)
            if a is not None and 12 <= a.shape[1] <= max_w:
                img = a
                break
        if img is None:
            img, _ = CS.line_sample_clean(rng, max_w=min(384, max_w), max_chars=22)
        cls_kind = "neg_text"
    elif p < 0.55:
        # Non-text structural noise / ruled lines / bleed-through (must also be target=0)
        img = _pure_neg_noise(rng)[:, :max_w]
        cls_kind = "neg_noise"
    elif p < 0.83:
        # Mixed text + 1..3 inline icons (leading / middle / trailing / multi with tight kerning)
        t_left = CS.rand_line_clean(rng, max_chars=int(rng.integers(1, 6))) if rng.random() < 0.72 else ""
        t_right = CS.rand_line_clean(rng, max_chars=int(rng.integers(1, 7))) if rng.random() < 0.78 else ""
        if not t_left and not t_right:
            t_right = CS.rand_line_clean(rng, max_chars=6)
        parts = []
        if t_left:
            pl = _render_text_patch(rng, t_left, H=32)
            if pl is not None:
                parts.append(("txt", pl))
        n_ic = int(rng.choice([1, 1, 2, 2, 3]))
        for ii in range(n_ic):
            keep_sq = bool(rng.random() < 0.55)
            ih = int(rng.integers(17, 28)) if keep_sq else int(rng.integers(14, 29))
            ic_ink = int(rng.integers(0, 105)) if rng.random() < 0.85 else int(rng.integers(105, 138))
            ic_p = _draw_unlearned_script_patch(rng, ih, bg=255) if rng.random() < 0.14 else draw_procedural_icon(rng, ih, ink=ic_ink, bg=255, keep_square_box=keep_sq)
            rem_h = max(1, 32 - ic_p.shape[0])
            pad_t = 0 if ic_p.shape[0] >= 32 else int(rng.integers(min(3, rem_h), max(min(3, rem_h) + 1, rem_h)))
            pad_b = max(0, 32 - ic_p.shape[0] - pad_t)
            ic_32 = cv2.copyMakeBorder(ic_p, pad_t, pad_b, 0, 0, cv2.BORDER_CONSTANT, value=255)[:32]
            parts.append(("ic", ic_32))
            if ii + 1 < n_ic:
                parts.append(("gap", np.full((32, int(rng.integers(1, 7))), 255, np.uint8)))
        if t_right:
            pr = _render_text_patch(rng, t_right, H=32)
            if pr is not None:
                if parts and parts[-1][0] == "ic":
                    g_tr = int(rng.integers(1, 5)) if rng.random() < 0.55 else int(rng.integers(1, 9))
                    parts.append(("gap", np.full((32, g_tr), 255, np.uint8)))
                parts.append(("txt", pr))
        if not any(k == "ic" for k, _ in parts):
            ic_32 = cv2.copyMakeBorder(draw_procedural_icon(rng, 22, ink=0, bg=255), 5, 5, 2, 2, cv2.BORDER_CONSTANT, value=255)[:32]
            parts = [("ic", ic_32)]
        # Stitch left->right
        pad_start = int(rng.integers(1, 10))
        stitched = [np.full((32, pad_start), 255, np.uint8)]
        x_cur = pad_start
        for kind_p, patch in parts:
            if kind_p == "ic":
                boxes.append((x_cur, x_cur + patch.shape[1]))
            stitched.append(patch)
            x_cur += patch.shape[1]
            if kind_p == "txt":
                g_w = int(rng.integers(1, 5)) if rng.random() < 0.55 else int(rng.integers(1, 9))
                stitched.append(np.full((32, g_w), 255, np.uint8))
                x_cur += g_w
        stitched.append(np.full((32, int(rng.integers(1, 10))), 255, np.uint8))
        img = np.concatenate(stitched, axis=1)
        if img.shape[1] > max_w:
            ic_mid = (boxes[0][0] + boxes[0][1]) // 2 if boxes else (max_w // 2)
            xw = max(0, min(img.shape[1] - max_w, ic_mid - max_w // 2))
            img = img[:, xw : xw + max_w]
            boxes = [(max(0, a - xw), min(max_w, b - xw)) for a, b in boxes if (min(max_w, b - xw) - max(0, a - xw)) >= 8]
        img = _apply_degradations(rng, img, allow_seal=False, allow_lowres=True)
        cls_kind = "mixed"
    else:
        # Standalone icon(s) crop [32, W] (including tight margins down to 1..4px)
        n_ic = int(rng.choice([1, 1, 1, 2, 3]))
        pad_l = int(rng.integers(1, 15))
        pad_r = int(rng.integers(1, 15))
        stitched = [np.full((32, pad_l), 255, np.uint8)]
        x_cur = pad_l
        for ii in range(n_ic):
            keep_sq = bool(rng.random() < 0.50)
            ih = int(rng.integers(16, 33))
            ic_ink = int(rng.integers(0, 105)) if rng.random() < 0.85 else int(rng.integers(105, 138))
            ic_p = _draw_unlearned_script_patch(rng, ih, bg=255) if rng.random() < 0.16 else draw_procedural_icon(rng, ih, ink=ic_ink, bg=255, keep_square_box=keep_sq)
            pad_t = 0 if ih >= 32 else int(rng.integers(0, max(1, 33 - ih)))
            pad_b = max(0, 32 - ih - pad_t)
            ic_32 = cv2.copyMakeBorder(ic_p, pad_t, pad_b, 0, 0, cv2.BORDER_CONSTANT, value=255)[:32]
            boxes.append((x_cur, x_cur + ic_32.shape[1]))
            stitched.append(ic_32)
            x_cur += ic_32.shape[1]
            if ii + 1 < n_ic:
                gw = int(rng.integers(3, 18))
                stitched.append(np.full((32, gw), 255, np.uint8))
                x_cur += gw
        stitched.append(np.full((32, pad_r), 255, np.uint8))
        img = np.concatenate(stitched, axis=1)
        if img.shape[1] > max_w:
            img = img[:, :max_w]
            boxes = [(a, min(max_w, b)) for a, b in boxes if (min(max_w, b) - a) >= 8]
        if img.shape[1] < 20:
            img = cv2.copyMakeBorder(img, 0, 0, 2, max(2, 20 - img.shape[1]), cv2.BORDER_CONSTANT, value=255)
            boxes = [(a + 2, b + 2) for a, b in boxes]
        img = _apply_degradations(rng, img, allow_seal=False, allow_lowres=True)
        cls_kind = "standalone"

    W = img.shape[1]
    t4 = max(1, (W + 3) // 4)
    tgt = np.zeros(t4, dtype=np.float32)
    base_w = 2.8 if cls_kind == "neg_text" else (2.2 if cls_kind == "mixed" else (2.0 if cls_kind == "neg_noise" else 1.4))
    wgt = np.full(t4, base_w, dtype=np.float32)
    for x0, x1 in boxes:
        if x0 >= W or x1 <= 0:
            continue
        # Core icon columns -> positive (1.0); 1-frame soft transition border gets lower weight
        f0 = max(0, min(t4 - 1, int((x0 + 1) // 4)))
        f1 = min(t4, int((x1 + 2) // 4))
        if f1 <= f0:
            f1 = min(t4, f0 + 1)
        tgt[f0:f1] = 1.0
        wgt[f0:f1] = 2.0
        if 0 < f0 < t4:
            wgt[f0 - 1] = min(wgt[f0 - 1], 0.35)
        if f1 < t4:
            wgt[f1] = min(wgt[f1], 0.35)

    # 50% 180-deg flip (LineChecker executes prior to page up / line flip!)
    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[::-1, ::-1])
        tgt = np.ascontiguousarray(tgt[::-1])
        wgt = np.ascontiguousarray(wgt[::-1])

    return img, tgt, wgt, cls_kind


def ds(i, o, s=(1, 1)):
    return nn.Sequential(
        nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False),
        nn.BatchNorm2d(i),
        nn.ReLU(inplace=True),
        nn.Conv2d(i, o, 1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class IconSegNet(nn.Module):
    """Spatial [B, 1, 32, W] -> [B, 1, W/4] matching LineCheck2 downsampling factor."""

    def __init__(self, w=0.75):
        super().__init__()
        c = lambda n: int(round(n * w / 8) * 8)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, c(16), 3, 2, 1, bias=False),
            nn.BatchNorm2d(c(16)),
            nn.ReLU(inplace=True),
            ds(c(16), c(32), (2, 2)),
            ds(c(32), c(64)),
            ds(c(64), c(96), (2, 1)),
            ds(c(96), c(96)),
            ds(c(96), c(128), (2, 1)),
            nn.Conv2d(c(128), c(128), (2, 1), bias=False),
            nn.BatchNorm2d(c(128)),
            nn.ReLU(inplace=True),
        )
        c1 = c(128)
        self.seq = nn.Sequential(
            nn.Conv1d(c1, c1, 7, padding=3, groups=c1, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.Conv1d(c1, c1, 1, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.Conv1d(c1, c1, 7, padding=3, groups=c1, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.Conv1d(c1, c1, 1, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv1d(c1, 1, 1)

    def forward(self, x):
        return self.out(self.seq(self.cnn(x).squeeze(2)))


class IconStream(torch.utils.data.IterableDataset):
    def __init__(self, seed):
        self.seed = seed

    def __iter__(self):
        CS.verify_clean_lineage()
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1009 + (wi.id if wi else 0))
        while True:
            yield sample_icon_seg(rng)


def collate_icon(b):
    w = (max(s[0].shape[1] for s in b) + 15) // 16 * 16
    t4_max = w // 4
    bs = len(b)
    x = torch.ones((bs, 1, 32, w), dtype=torch.float32)
    y = torch.zeros((bs, t4_max), dtype=torch.float32)
    wt = torch.zeros((bs, t4_max), dtype=torch.float32)
    ws = torch.tensor([s[0].shape[1] for s in b], dtype=torch.long)
    for i, (im, tg, wg, _) in enumerate(b):
        wi = im.shape[1]
        ti = len(tg)
        x[i, 0, :, :wi] = torch.from_numpy(im.astype(np.float32) / 255.0)
        y[i, :ti] = torch.from_numpy(tg)
        wt[i, :ti] = torch.from_numpy(wg)
    return x, y, wt, ws


def _extract_spans(prob_1d, min_len=2, lo_th=0.50, peak_th=0.75):
    spans = []
    n = len(prob_1d)
    f = 0
    while f < n:
        if prob_1d[f] >= lo_th:
            e = f + 1
            while e < n and prob_1d[e] >= lo_th:
                e += 1
            if (e - f) >= min_len and float(prob_1d[f:e].max()) >= peak_th:
                spans.append((f, e))
            f = e
        else:
            f += 1
    return spans


def _load_base8_model(check_onnx_path):
    """Return an onnx ModelProto of the original 8-channel c2_clean model, idempotently."""
    sess = ort.InferenceSession(check_onnx_path, providers=["CPUExecutionProvider"])
    probe = sess.run(None, {"image": np.ones((1, 1, 32, 64), np.float32)})[0]
    if probe.shape[1] == 8:
        return onnx.load(check_onnx_path)
    m = onnx.load(check_onnx_path)
    if any(n.name == "concat_c2_icon9" for n in m.graph.node):
        kept_nodes = [n for n in m.graph.node if not n.name.startswith("icon9_") and n.name != "concat_c2_icon9"]
        kept_inits = [i for i in m.graph.initializer if not i.name.startswith("icon9_")]
        kept_vis = [v for v in m.graph.value_info if not v.name.startswith("icon9_") and v.name != "base_logits8"]
        for n in kept_nodes:
            for idx, val in enumerate(n.output):
                if val == "base_logits8":
                    n.output[idx] = "logits"
            for idx, val in enumerate(n.input):
                if val == "base_logits8":
                    n.input[idx] = "logits"
        del m.graph.node[:]
        m.graph.node.extend(kept_nodes)
        del m.graph.initializer[:]
        m.graph.initializer.extend(kept_inits)
        del m.graph.value_info[:]
        m.graph.value_info.extend(kept_vis)
        del m.graph.output[:]
        m.graph.output.append(helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, ["b", 8, "t"]))
        onnx.checker.check_model(m)
        return m
    raw = subprocess.check_output(["git", "show", "HEAD:ocr/models/c2_clean/check.onnx"], cwd=REPO_ROOT)
    return onnx.load_model_from_string(raw)


def _merge_icon_into_check_onnx(base8_model, icon_onnx_path, out_onnx_path):
    """Concatenate icon_logits [B,1,T] onto frozen base8_model [B,8,T] -> logits [B,9,T]."""
    m8 = onnx.ModelProto()
    m8.CopyFrom(base8_model)
    m9 = onnx.load(icon_onnx_path)

    # Rename base8 output tensor to base_logits8 (keeping exact input name "image")
    orig_out_name = m8.graph.output[0].name
    if orig_out_name == "logits":
        base_out = "base_logits8"
        for node in m8.graph.node:
            for idx, val in enumerate(node.output):
                if val == orig_out_name:
                    node.output[idx] = base_out
            for idx, val in enumerate(node.input):
                if val == orig_out_name:
                    node.input[idx] = base_out
        for vi in m8.graph.value_info:
            if vi.name == orig_out_name:
                vi.name = base_out
    else:
        base_out = orig_out_name

    # Namespace all icon9 internal tensors/nodes/initializers while wiring input -> m8 input ("image")
    m8_in_name = m8.graph.input[0].name
    m9_in_name = m9.graph.input[0].name
    m9_out_name = m9.graph.output[0].name
    pref = "icon9_"
    rename = {m9_in_name: m8_in_name, m9_out_name: "icon9_logits"}
    for init in m9.graph.initializer:
        if init.name not in rename:
            rename[init.name] = pref + init.name
    for vi in m9.graph.value_info:
        if vi.name not in rename:
            rename[vi.name] = pref + vi.name
    for node in m9.graph.node:
        for val in list(node.input) + list(node.output):
            if val and val not in rename:
                rename[val] = pref + val

    for init in m9.graph.initializer:
        c_init = numpy_helper.from_array(numpy_helper.to_array(init), name=rename[init.name])
        m8.graph.initializer.append(c_init)
    for ni, node in enumerate(m9.graph.node):
        new_node = helper.make_node(
            node.op_type,
            inputs=[rename.get(x, x) if x else "" for x in node.input],
            outputs=[rename.get(x, x) for x in node.output],
            name=f"{pref}{node.name or node.op_type}_{ni}",
        )
        new_node.attribute.extend(node.attribute)
        m8.graph.node.append(new_node)

    concat_node = helper.make_node(
        "Concat",
        inputs=[base_out, "icon9_logits"],
        outputs=["logits"],
        name="concat_c2_icon9",
        axis=1,
    )
    m8.graph.node.append(concat_node)

    del m8.graph.output[:]
    m8.graph.output.append(
        helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, ["b", 9, "t"])
    )
    onnx.checker.check_model(m8)
    onnx.save(m8, out_onnx_path)
    return base8_model


def train_and_merge(out_dir, steps=6000, bs=96, width=0.75, workers=0):
    CS.verify_clean_lineage()
    torch.set_num_threads(6 if workers > 0 else min(12, os.cpu_count() or 4))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = IconSegNet(width).to(dev)
    print(f"IconSegNet params: {sum(p.numel() for p in net.parameters()):,} | dev={dev} | CYR={len(CYR_FONTS)} GRK={len(GRK_FONTS)} OTHER={len(OTHER_SCRIPT_POOLS)}", flush=True)

    rng_v = np.random.default_rng(202612)
    val_items = [sample_icon_seg(rng_v) for _ in range(900)]
    dl = torch.utils.data.DataLoader(
        IconStream(31),
        batch_size=bs,
        num_workers=workers,
        collate_fn=collate_icon,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=max(steps, 4), pct_start=0.06)
    t0 = time.time()
    loss_acc = 0.0

    for step, (x, y, wt, ws) in enumerate(dl, 1):
        lg = net(x.to(dev)).squeeze(1)  # [B, T4]
        t4 = lg.shape[1]
        loss_raw = F.binary_cross_entropy_with_logits(lg, y.to(dev)[:, :t4], reduction="none")
        w_t = wt.to(dev)[:, :t4]
        loss = (loss_raw * w_t).sum() / w_t.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        loss_acc += float(loss.item())

        if step % 500 == 0 or step == steps:
            n_ = 500 if step % 500 == 0 else (step % 500)
            print(f"step {step}/{steps} loss={loss_acc / n_:.4f} ({step / max(time.time() - t0, 1e-6):.1f} it/s)", flush=True)
            loss_acc = 0.0

        if step % 2000 == 0 or step == steps:
            net.eval()
            fp_pure_frames = 0
            tot_pure_frames = 0
            fp_pure_crops = 0
            n_pure_crops = 0
            hit_icon_crops = 0
            n_icon_crops = 0
            with torch.no_grad():
                for i in range(0, len(val_items), 128):
                    sub = val_items[i : i + 128]
                    xb, yb, _, wsb = collate_icon(sub)
                    pr = torch.sigmoid(net(xb.to(dev)).squeeze(1)).cpu().numpy()
                    for bi, (_, tg, _, ckind) in enumerate(sub):
                        tlen = int((int(wsb[bi]) + 3) // 4)
                        p_arr = pr[bi, :tlen]
                        if ckind in ("neg_text", "neg_noise"):
                            n_pure_crops += 1
                            tot_pure_frames += tlen
                            fp_pure_frames += int((p_arr >= 0.50).sum())
                            if _extract_spans(p_arr):
                                fp_pure_crops += 1
                        else:
                            n_icon_crops += 1
                            sp = _extract_spans(p_arr)
                            pos_idx = np.where(tg > 0.5)[0]
                            if len(pos_idx) and sp:
                                # Check at least one predicted span overlaps positive GT icon columns
                                ok_ic = any(max(s0, int(pos_idx[0])) < min(s1, int(pos_idx[-1]) + 1) for s0, s1 in sp)
                                if ok_ic:
                                    hit_icon_crops += 1
            net.train()
            print(
                f"  val: pure_neg_frame_fp={fp_pure_frames / max(tot_pure_frames, 1):.4%} "
                f"pure_neg_span_fp={fp_pure_crops / max(n_pure_crops, 1):.3%} ({fp_pure_crops}/{n_pure_crops}) | "
                f"icon_recall={hit_icon_crops / max(n_icon_crops, 1):.3%} ({hit_icon_crops}/{n_icon_crops})",
                flush=True,
            )
        if step >= steps:
            break

    net.eval().cpu()
    tmp_icon_onnx = os.path.join(out_dir, "_tmp_icon9_head.onnx")
    check_onnx_path = os.path.join(out_dir, "check.onnx")
    base8 = _load_base8_model(check_onnx_path)
    try:
        torch.onnx.export(
            net,
            torch.ones(1, 1, 32, 320),
            tmp_icon_onnx,
            input_names=["image"],
            output_names=["icon9_logits"],
            dynamic_axes={"image": {0: "b", 3: "w"}, "icon9_logits": {0: "b", 2: "t"}},
            opset_version=17,
            dynamo=False,
        )
        _merge_icon_into_check_onnx(base8, tmp_icon_onnx, check_onnx_path)
    finally:
        if os.path.exists(tmp_icon_onnx):
            os.remove(tmp_icon_onnx)

    # Bit-exactness verification on channels 0..7
    tmp_b8_path = os.path.join(out_dir, "_tmp_b8.onnx")
    try:
        onnx.save(base8, tmp_b8_path)
        s8 = ort.InferenceSession(tmp_b8_path, providers=["CPUExecutionProvider"])
        s9 = ort.InferenceSession(check_onnx_path, providers=["CPUExecutionProvider"])
        rng_chk = np.random.default_rng(7)
        x_test = rng_chk.uniform(0.0, 1.0, (4, 1, 32, 224)).astype(np.float32)
        o8 = s8.run(None, {"image": x_test})[0]
        o9 = s9.run(None, {"image": x_test})[0]
        diff8 = float(np.max(np.abs(o9[:, :8, :] - o8)))
        assert o9.shape == (4, 9, 56), f"Unexpected merged output shape: {o9.shape}"
        assert diff8 == 0.0, f"Channel 0..7 drift detected: {diff8}"
        print(f"MERGED {check_onnx_path} ({os.path.getsize(check_onnx_path) / 1024:.1f} KB) | ch0..7 max_abs_diff={diff8:.1e}", flush=True)
    finally:
        if os.path.exists(tmp_b8_path):
            os.remove(tmp_b8_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--width", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "models", "c2_clean"))
    args = ap.parse_args()
    train_and_merge(args.out_dir, steps=args.steps, bs=args.batch, width=args.width, workers=args.workers)
