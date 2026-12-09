"""100% 商用クリーンな高難度デモプリセット画像 (8 枚) を生成し ocr/demo_samples/ に保存する。

ライセンス要件:
  - 書体は FONT_DIR (既定 ../data/fonts_free、SIL OFL-1.1 / Apache-2.0 のみ) だけを使用する。
  - C:/Windows/Fonts・ocrsynth・sealsynth・wordfreq.json・検証データは一切参照しない。
  - 劣化合成は noisesynth の数値処理プリミティブのみを利用する。

usage: python make_demo_samples.py [--out demo_samples] [--seed 20261207]
"""
import argparse
import os
import sys

os.environ.setdefault("COMMERCIAL_CLEAN_ONLY", "1")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import noisesynth as NS

DEFAULT_FONT_DIR = os.path.abspath(os.path.join(HERE, "..", "data", "fonts_free"))
INK_COLORS = (
    (218, 42, 34),
    (205, 52, 38),
    (225, 36, 48),
    (36, 78, 178),
)


def _font_dir():
    fd = os.environ.get("FONT_DIR") or DEFAULT_FONT_DIR
    low = fd.replace("\\", "/").lower()
    if "windows/fonts" in low or "/fonts/win" in low:
        raise RuntimeError(f"Forbidden font directory: {fd}")
    if not os.path.isdir(fd):
        raise FileNotFoundError(f"Missing FONT_DIR: {fd}")
    return fd


def _load_font(fd, name, size):
    p = os.path.join(fd, name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing open font {name} in {fd}")
    return ImageFont.truetype(p, max(8, int(size)))


def _draw_jitter_text(draw, x, y, text, font, rng, color=(18, 18, 22)):
    """1 文字ずつわずかな上下・横間隔の揺らぎを入れて手書き風の配置にする。"""
    cx = float(x)
    for ch in text:
        dy = float(rng.uniform(-2.2, 2.2))
        dx = float(rng.uniform(-0.8, 0.8))
        draw.text((cx + dx, y + dy), ch, font=font, fill=color)
        adv = font.getlength(ch)
        cx += adv * float(rng.uniform(0.95, 1.07))


def _draw_table(draw, x0, y0, col_widths, row_heights, headers, rows, font_hdr, font_cell, rng=None, merged_rows=None, cell_fonts=None, align_right_cols=()):
    """罫線付きの表を描画する。merged_rows: [(row_idx, [(c_start, c_span, text), ...]), ...]。"""
    xs = [x0]
    for w in col_widths:
        xs.append(xs[-1] + w)
    ys = [y0]
    all_rows = [headers] + list(rows)
    for h in row_heights:
        ys.append(ys[-1] + h)
    # ヘッダー網掛け
    draw.rectangle([xs[0], ys[0], xs[-1], ys[1]], fill=(236, 240, 246))
    for r, row in enumerate(all_rows):
        y_top, y_bot = ys[r], ys[r + 1]
        draw.line([(xs[0], y_top), (xs[-1], y_top)], fill=(25, 25, 28), width=2)
        if merged_rows and r in merged_rows:
            for c0, span, txt in merged_rows[r]:
                xa, xb = xs[c0], xs[c0 + span]
                draw.line([(xa, y_top), (xa, y_bot)], fill=(25, 25, 28), width=2)
                f = font_hdr if r == 0 else font_cell
                tb = draw.textbbox((0, 0), txt, font=f)
                tw = tb[2] - tb[0]
                tx = xb - tw - 12 if c0 >= len(col_widths) - 1 else xa + 10
                draw.text((tx, (y_top + y_bot) // 2), txt, font=f, fill=(18, 18, 22), anchor="lm")
            draw.line([(xs[-1], y_top), (xs[-1], y_bot)], fill=(25, 25, 28), width=2)
            continue
        for c, val in enumerate(row):
            xa, xb = xs[c], xs[c + 1]
            draw.line([(xa, y_top), (xa, y_bot)], fill=(25, 25, 28), width=2)
            f = font_hdr if r == 0 else (cell_fonts.get((r - 1, c), font_cell) if cell_fonts else font_cell)
            txt = str(val)
            if txt:
                if r > 0 and rng is not None and cell_fonts and (r - 1, c) in cell_fonts:
                    _draw_jitter_text(draw, xa + 10, y_top + (y_bot - y_top) * 0.25, txt, f, rng)
                elif r > 0 and c in align_right_cols:
                    draw.text((xb - 10, (y_top + y_bot) // 2), txt, font=f, fill=(18, 18, 22), anchor="rm")
                else:
                    draw.text((xa + 10, (y_top + y_bot) // 2), txt, font=f, fill=(18, 18, 22), anchor="lm")
        draw.line([(xs[-1], y_top), (xs[-1], y_bot)], fill=(25, 25, 28), width=2)
    draw.line([(xs[0], ys[-1]), (xs[-1], ys[-1])], fill=(25, 25, 28), width=2)
    return xs, ys


def _center_text(draw, cx, cy, txt, font):
    b = draw.textbbox((0, 0), txt, font=font)
    draw.text((cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2), txt, font=font, fill=255)


def _make_seal_rgba(fd, rng, kind, text="", dept="", date_txt="", sur="", angle=0.0, size=100, color=(216, 44, 34), fade_strength=0.35):
    """商用クリーン書体だけで認印・日付印・角印・四角スタンプの RGBA 画像を作る。"""
    W = int(size)
    H = int(size if kind in ("round", "date", "square") else size * 0.42)
    pad = max(12, int(size * 0.22))
    im = Image.new("L", (W + 2 * pad, H + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = pad, pad, pad + W, pad + H
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    lw = max(2, int(round(size * 0.036)))

    f_serif = lambda sz: _load_font(fd, "BIZUDMincho-Bold.ttf", sz)
    f_sans = lambda sz: _load_font(fd, "BIZUDGothic-Bold.ttf", sz)

    if kind in ("round", "date"):
        d.ellipse([x0, y0, x1, y1], outline=255, width=lw)
        if kind == "round":
            s = text or "高橋"
            n = len(s)
            fs = size * (0.58 if n == 1 else 0.36 if n == 2 else 0.27)
            f = f_serif(fs)
            for k, ch in enumerate(s):
                _center_text(d, cx, cy + (k - (n - 1) / 2.0) * fs * 1.0, ch, f)
        else:
            dy = size * 0.18
            xr = np.sqrt(max((size / 2.0) ** 2 - dy ** 2, 1.0))
            for sgn in (-1, 1):
                d.line([(cx - xr, cy + sgn * dy), (cx + xr, cy + sgn * dy)], fill=255, width=max(1, lw - 1))
            _center_text(d, cx, cy - size * 0.31, dept or "経理課", f_sans(size * 0.14))
            _center_text(d, cx, cy, date_txt or "26.8.18", f_sans(size * 0.17))
            _center_text(d, cx, cy + size * 0.31, sur or "佐藤", f_sans(size * 0.17))
    elif kind == "square":
        d.rectangle([x0, y0, x1, y1], outline=255, width=lw)
        d.rectangle([x0 + 2 * lw, y0 + 2 * lw, x1 - 2 * lw, y1 - 2 * lw], outline=255, width=1)
        s = (text or "霧島機械之印")[:9]
        n = 3 if len(s) > 4 else 2
        fs = (size * 0.78) / n
        f = f_serif(fs)
        for k, ch in enumerate(s[:n * n]):
            gx = x1 - (k // n + 0.5) * (W / n)
            gy = y0 + (k % n + 0.5) * (H / n)
            _center_text(d, gx, gy, ch, f)
    else:
        d.rectangle([x0, y0, x1, y1], outline=255, width=lw)
        _center_text(d, cx, cy - (H * 0.18 if date_txt else 0), text or "検収済", f_sans(H * (0.36 if date_txt else 0.52)))
        if date_txt:
            _center_text(d, cx, cy + H * 0.22, date_txt, f_sans(H * 0.26))

    if angle:
        im = im.rotate(angle, resample=Image.BICUBIC, expand=False)
    alpha = np.asarray(im, np.float32) / 255.0
    # かすれ・にじみむら
    tex = cv2.GaussianBlur(rng.random(alpha.shape).astype(np.float32), (0, 0), 3.2)
    tex = (tex - tex.min()) / (np.ptp(tex) + 1e-6)
    alpha = alpha * np.clip((tex - fade_strength * 0.5) * 3.5 + 0.45, 0.15, 1.0)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.45) * rng.uniform(0.75, 0.95)
    return alpha, color


def _stamp(rgb_u8, alpha, color, cx, cy):
    """ページ (uint8 RGB) の中心 (cx, cy) に印影インクを乗算風に重ねる。"""
    H, W = rgb_u8.shape[:2]
    sh, sw = alpha.shape
    x0, y0 = int(round(cx - sw / 2)), int(round(cy - sh / 2))
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(W, x0 + sw), min(H, y0 + sh)
    if xa >= xb or ya >= yb:
        return
    a = alpha[ya - y0:yb - y0, xa - x0:xb - x0, None]
    roi = rgb_u8[ya:yb, xa:xb].astype(np.float32)
    ink = np.array(color, np.float32).reshape(1, 1, 3)
    # 紙色に乗算合成して黒文字との重なりも自然に見せる
    blended = roi * (1.0 - a) + np.minimum(roi, ink) * a
    rgb_u8[ya:yb, xa:xb] = np.clip(blended, 0, 255).astype(np.uint8)


def _skew_rgb(rgb_u8, deg, bg=255):
    H, W = rgb_u8.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), deg, 1.0)
    return cv2.warpAffine(rgb_u8, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(bg, bg, bg))


def _apply_gray_op(rgb_u8, op_fn, rng):
    """noisesynth のグレースケール劣化を色比率を保ったまま RGB ページに適用する。"""
    g = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g2 = np.clip(op_fn(rng, g.copy()), 0, 255)
    ratio = g2 / np.maximum(g, 1.0)
    # 明るい紙領域や暗くなった汚れを自然反映
    out = rgb_u8.astype(np.float32) * ratio[:, :, None]
    dark_mask = g2 < g
    out = np.where(dark_mask[:, :, None] & (g[:, :, None] > 235), np.minimum(out, g2[:, :, None]), out)
    return np.clip(out, 0, 255).astype(np.uint8)


def _highlighter(rgb_u8, x0, y0, x1, y1, color=(255, 242, 130)):
    roi = rgb_u8[y0:y1, x0:x1].astype(np.float32)
    tint = np.array(color, np.float32).reshape(1, 1, 3) / 255.0
    rgb_u8[y0:y1, x0:x1] = np.clip(roi * tint, 0, 255).astype(np.uint8)


def _save_jpg(path, rgb_u8, quality=88):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    buf.tofile(path)


def make_01_print(fd, rng):
    W, H = 1240, 1754
    im = Image.new("RGB", (W, H), (253, 253, 252))
    d = ImageDraw.Draw(im)
    f_title = _load_font(fd, "BIZUDMincho-Bold.ttf", 44)
    f_sub = _load_font(fd, "BIZUDGothic-Bold.ttf", 22)
    f_body = _load_font(fd, "BIZUDGothic-Regular.ttf", 20)
    f_code = _load_font(fd, "MPLUS1Code_wght.ttf", 19)
    f_small = _load_font(fd, "BIZUDMincho-Regular.ttf", 14)

    d.text((W // 2, 84), "請求書兼検収明細書", font=f_title, fill=(18, 18, 22), anchor="mm")
    d.line([(90, 122), (W - 90, 122)], fill=(30, 35, 45), width=2)

    d.text((95, 146), "御中: 霧島精密機械株式会社  経理部 財務監査課 殿", font=f_sub, fill=(18, 18, 22))
    meta = [
        ("伝票番号:", "INV-2026-0089-O0"),
        ("発行日付:", "2026年08月19日"),
        ("登録番号:", "T8010001098045"),
        ("契約番号:", "CNT-RO1032 / LOT-10O8-B0"),
    ]
    for i, (k, v) in enumerate(meta):
        d.text((95, 194 + i * 32), k, font=f_body, fill=(45, 50, 60))
        d.text((205, 194 + i * 32), v, font=f_code, fill=(18, 18, 22))

    # 発行者欄＋赤色非印影ダミーロゴ
    d.text((735, 148), "東和クラウドシステムズ株式会社", font=f_sub, fill=(18, 18, 22))
    d.text((735, 182), "東京都港区海岸1-0-8 (受付: O04窓口)", font=f_body, fill=(35, 35, 42))
    d.text((735, 212), "TEL: 03-5501-O092 / 担当: 渡辺 央雄", font=f_body, fill=(35, 35, 42))
    # 承認印欄 3列小表
    _draw_table(
        d, 740, 250, [130, 130, 145], [32, 92],
        ["作成", "審査", "承認"], [["", "", ""]],
        _load_font(fd, "BIZUDGothic-Bold.ttf", 16), f_body,
    )

    headers = ["品番 / 管理ID", "品名・作業内容 (サーバー・データ移行)", "ロット / 区分", "数量", "単価 (円)", "金額 (円)"]
    rows = [
        ["SN-O018-A0", "データ移行およびDB01整合検証", "L0T-2608-I1", "1 式", "480,000", "480,000"],
        ["SW-10O2-BX", "サーバー保守監視 (SV-O02 / 24h)", "保守 / 月次", "12 ヶ月", "42,500", "510,000"],
        ["CBL-908O-C", "光通信トランシーバ SFP+ 10GBASE", "本体 / 納品", "8 個", "18,400", "147,200"],
        ["SSD-4TB-IO", "冗長ストレージ増設モジュール IO04", "増設 / 予備", "4 台", "64,000", "256,000"],
        ["FW-RULE-0O", "脆弱性緊急パッチ適用・再起動確認", "スポット作業", "2 回", "55,000", "110,000"],
        ["DOC-VER-09", "証憑アーカイブ暗号化キー再発行", "電子帳簿対応", "1 件", "38,500", "38,500"],
        ["TRV-O12-K", "現地据付調整費 (第2工場ラインB)", "出張実費精算", "3 名", "16,000", "48,000"],
        ["", "", "", "", "", ""],
        ["", "", "", "", "", ""],
        ["", "", "", "", "", ""],
    ]
    merged = {
        8: [(0, 4, "小計 (税抜)"), (4, 1, "値引 ¥0"), (5, 1, "¥1,589,700")],
        9: [(0, 5, "消費税等 (10%対象額 ¥1,589,700 / 登録番号確認済)"), (5, 1, "¥158,970")],
        10: [(0, 5, "ご請求合計金額 (税込・振込手数料貴社負担)"), (5, 1, "¥1,748,670")],
    }
    _draw_table(
        d, 88, 412, [168, 372, 168, 92, 128, 136], [42] + [60] * 10,
        headers, rows,
        _load_font(fd, "BIZUDGothic-Bold.ttf", 17), f_body,
        merged_rows=merged, align_right_cols=(3, 4, 5),
    )

    notes = [
        "備考・検収特記事項:",
        "1. 上記明細のうち「データ移行およびDB01整合検証」については、令和7年(2025年)実績の移行後チェックリスト No.CL-0O49 に基づき",
        "   本番系 (SV-O02) および待機系 (DB-001B) のハッシュ一致率 100.0% を確認のうえ検収完了としています。",
        "2. 保守作業時間帯のログ証跡 (syslog-20260819-0O.tar.gz) は監査共有フォルダへ別途格納済みです。改ざん防止ハッシュ: 9f0O8a1e7c44.",
        "3. 本請求書記載の「0(ゼロ)」および「O(オー)」、ならびに長音「ー」とハイフン「-」はシステム出力に従い厳密に表記しています。",
    ]
    for i, line in enumerate(notes):
        d.text((92, 1136 + i * 28), line, font=f_sub if i == 0 else f_small, fill=(32, 36, 44))

    d.rectangle([92, 1310, W - 92, 1600], outline=(80, 88, 100), width=1)
    fine = [
        "【振込先指定口座・契約条項 (細字注記)】",
        "振込先: みずほ台銀行 海岸通支店 普通 0O84912 名義: トウワクラウドシステムズ(カ)  ※支払期日: 2026年9月30日(末締翌月末払)",
        "・検収異議申立期限は納品日から10営業日以内とし、期間内に書面通知がない場合は基本契約第14条第2項により異議なく検収完了とみなします。",
        "・天災地変、電力供給停止、通信事業者回線障害その他不可抗力による遅延については、基本契約第21条の免責規定が適用されます。",
        "・下請代金支払遅延等防止法適用取引の場合、受領日から起算して60日以内の期日を優先適用します。(管理コード: SC-880O1 / Ver.4.2)",
        "・インボイス制度対応適格請求書: 税率10%対象額 ¥1,589,700 / 消費税 ¥158,970 / 8%軽減税率対象 ¥0 (該当なし)。",
    ]
    for i, line in enumerate(fine):
        d.text((108, 1326 + i * 36), line, font=_load_font(fd, "BIZUDMincho-Regular.ttf", 14 if i > 0 else 16), fill=(40, 44, 52))

    # 非印影の赤丸ロゴダミー
    d.ellipse([668, 148, 722, 202], fill=(205, 42, 38))
    d.text((695, 175), "TC", font=_load_font(fd, "Arimo_wght.ttf", 22), fill=(252, 252, 252), anchor="mm")

    arr = np.array(im, np.uint8)
    a1, c1 = _make_seal_rgba(fd, rng, "round", text="渡辺", angle=9, size=82, color=INK_COLORS[0], fade_strength=0.35)
    a2, c2 = _make_seal_rgba(fd, rng, "date", dept="監査", date_txt="26.8.19", sur="中村", angle=-6, size=94, color=INK_COLORS[1], fade_strength=0.45)
    _stamp(arr, a1, c1, 804, 326)
    _stamp(arr, a2, c2, 1072, 328)
    arr = _skew_rgb(arr, 1.5, bg=252)
    arr = _apply_gray_op(arr, NS.specks, rng)
    arr = _apply_gray_op(arr, lambda r, x: NS.shadow(r, x) if True else x, rng)
    return arr


def make_02_handwritten(fd, rng):
    W, H = 1240, 1754
    im = Image.new("RGB", (W, H), (252, 250, 245))
    d = ImageDraw.Draw(im)
    f_title = _load_font(fd, "BIZUDGothic-Bold.ttf", 40)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 19)
    f_pr = _load_font(fd, "BIZUDGothic-Regular.ttf", 19)
    hf1 = _load_font(fd, "Yomogi-Regular.ttf", 21)
    hf2 = _load_font(fd, "ZenKurenaido-Regular.ttf", 22)
    hf3 = _load_font(fd, "KleeOne-Regular.ttf", 20)
    hf4 = _load_font(fd, "YujiSyuku-Regular.ttf", 21)
    hf_en = _load_font(fd, "Caveat_wght.ttf", 27)

    d.text((W // 2, 86), "立替経費精算書・証憑確認票", font=f_title, fill=(20, 22, 26), anchor="mm")
    d.text((92, 146), "申請所属: 営業第一部  申請日: 2026年 8月 18日", font=f_pr, fill=(25, 28, 34))
    _draw_jitter_text(d, 740, 142, "申請者: 高橋 美咲 (No. A048)", hf3, rng)
    d.text((92, 190), "整理番号: EX-2026-0818  支払方法: 給与口座振込", font=f_pr, fill=(25, 28, 34))

    headers = ["利用日", "訪問先・摘要 (手書き記入欄)", "科目", "証憑番号", "金額 (円)"]
    rows = [
        ["8/12", "東和食品 第2工場 設備打合せ", "旅費交通費", "JR-0O41", "¥14,820"],
        ["8/14", "桐生製鋼(株) 納期調整 会食(3名)", "会議接待費", "RC-8820", "¥18,600"],
        ["8/15", "診断検証用 USBケーブル他", "消耗品費", "AMZ-091I", "¥3,480"],
        ["8/16", "霧島機械 与信資料 製本・郵送", "通信運搬費", "YP-550O", "¥2,140"],
        ["8/17", "深夜対応タクシー (SV-O02障害)", "深夜交通費", "TX-3092", "¥6,750"],
        ["8/18", "予備費・訂正分 (上段参照)", "雑費", "MEMO-01", "¥1,200"],
        ["", "", "", "合計請求額", "¥45,790"],
    ]
    cfonts = {}
    hlist = [hf1, hf2, hf3, hf4]
    for r in range(len(rows)):
        for c in range(len(headers)):
            if r == 6 and c == 3:
                continue
            cfonts[(r, c)] = hf_en if (c == 3 and r < 5) else hlist[(r + c) % len(hlist)]

    _draw_table(
        d, 86, 252, [106, 514, 158, 145, 145], [46] + [112] * 7,
        headers, rows, f_hdr, f_pr, rng=rng, cell_fonts=cfonts,
    )

    # 6行目の訂正線（二重取り消し線）＋正しい記入メモ
    y_strike = 252 + 46 + 5 * 112 + 52
    d.line([(972, y_strike - 4), (1120, y_strike - 2)], fill=(45, 45, 50), width=3)
    d.line([(972, y_strike + 5), (1120, y_strike + 7)], fill=(45, 45, 50), width=3)
    _draw_jitter_text(d, 212, y_strike + 30, "← 二重計上のため削除 (8/18 訂正)", hf2, rng, color=(45, 48, 56))

    # 欄外手書き監査メモ
    d.rectangle([86, 1120, W - 86, 1460], outline=(90, 96, 108), width=2)
    d.text((104, 1136), "監査室・上長確認メモ (自由記入):", font=f_hdr, fill=(25, 28, 34))
    _draw_jitter_text(d, 116, 1190, "※領収書原本すべて照合済 8/19 経理・監査室", hf1, rng, color=(20, 42, 110))
    _draw_jitter_text(d, 116, 1254, "・8/17 タクシー領収書は障害対応報告書 #DB01-0817 と一致確認。", hf3, rng, color=(22, 24, 30))
    _draw_jitter_text(d, 116, 1318, "・訂正行 ¥1,200 除外後の支払承認額 ¥45,790 で決裁OK。", hf4, rng, color=(22, 24, 30))
    _draw_jitter_text(d, 116, 1384, "Signed: M.Takahashi / Verified by K.Nakamura (2026-08-19)", hf_en, rng, color=(22, 34, 80))

    arr = np.array(im, np.uint8)
    _highlighter(arr, 200, 418, 700, 466, color=(235, 242, 220))
    _highlighter(arr, 110, 1184, 730, 1228, color=(225, 242, 255))

    a1, c1 = _make_seal_rgba(fd, rng, "round", text="訂正", angle=-14, size=62, color=INK_COLORS[0], fade_strength=0.3)
    a2, c2 = _make_seal_rgba(fd, rng, "round", text="高橋", angle=12, size=84, color=INK_COLORS[1], fade_strength=0.4)
    a3, c3 = _make_seal_rgba(fd, rng, "date", dept="監査", date_txt="26.8.19", sur="中村", angle=5, size=102, color=INK_COLORS[0], fade_strength=0.42)
    _stamp(arr, a1, c1, 1110, y_strike - 22)
    _stamp(arr, a2, c2, 920, 1380)
    _stamp(arr, a3, c3, 1068, 1384)
    arr = _skew_rgb(arr, -1.2, bg=248)
    return _apply_gray_op(arr, NS.grain, rng)


def make_03_fax(fd, rng):
    W, H = 1240, 1754
    im = Image.new("RGB", (W, H), (254, 254, 254))
    d = ImageDraw.Draw(im)
    f_fax = _load_font(fd, "DotGothic16-Regular.ttf", 22)
    f_title = _load_font(fd, "BIZUDGothic-Bold.ttf", 40)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 19)
    f_body = _load_font(fd, "BIZUDGothic-Regular.ttf", 20)
    f_code = _load_font(fd, "MPLUS1Code_wght.ttf", 20)

    d.text((88, 42), "2026-08-19 17:42   FROM: KIRYU STEEL 03-5501-9940   P.02/02   STD-FAX", font=f_fax, fill=(10, 10, 10))
    d.line([(80, 74), (W - 80, 74)], fill=(0, 0, 0), width=3)
    d.text((W // 2, 132), "FAX 注文請書兼出荷回答書", font=f_title, fill=(10, 10, 10), anchor="mm")

    d.text((92, 196), "発注書番号: JU2509-0194 / 貴社担当: 桐生 誠一 様", font=f_body, fill=(10, 10, 10))
    d.text((92, 232), "納期回答日: 2026年08月25日 (午前便・路線便にて直送予定)", font=f_body, fill=(10, 10, 10))
    d.text((92, 268), "納品場所  : 茨城県日立市港町 4-12-O8 第3資材センター", font=f_body, fill=(10, 10, 10))

    headers = ["品目コード", "品名・規格 (JIS / 材質)", "発注数", "回答納期", "金額 (税抜)"]
    rows = [
        ["BRG-6204ZZ", "深溝玉軸受ベアリング 6204ZZ", "120 個", "08/25 完納", "¥74,400"],
        ["BOLT-M12-S", "六角高力ボルト M12x45 SUS304", "400 本", "08/25 完納", "¥48,000"],
        ["PLT-0O8-A2", "ベースプレート t=9.0 孔加工済", "16 枚", "08/26 分納", "¥62,400"],
        ["VLV-DN50-B", "電動バタフライ弁 50A (AC200V)", "4 台", "08/27 直送", "¥144,000"],
        ["GSK-10K50", "ノンアスベストジョイントシート", "25 枚", "08/25 完納", "¥12,500"],
        ["CHK-DOC-01", "ミルシート・材料検査成績書一式", "1 式", "PDF添付済", "¥0"],
    ]
    _draw_table(d, 88, 330, [185, 425, 135, 165, 152], [46] + [82] * 6, headers, rows, f_hdr, f_body, align_right_cols=(2, 4))

    d.rectangle([88, 920, W - 88, 1280], outline=(10, 10, 10), width=2)
    fax_notes = [
        "【特記事項・FAX 送信通信文】",
        "・上記 PLT-0O8-A2 については熱処理工程検査のため 8月26日着の分納とさせていただきます。",
        "・受領印欄に記名・押印のうえ、FAX 03-5501-9940 までご返送ください。(担当直通: 内線 4082)",
        "・請求書は電子インボイス (T4020001051920) にて月末締めで発行いたします。金額計 ¥341,300(税抜)",
    ]
    for i, t in enumerate(fax_notes):
        d.text((108, 944 + i * 54), t, font=f_hdr if i == 0 else f_body, fill=(10, 10, 10))

    d.text((100, 1360), "返送用確認印欄:", font=f_hdr, fill=(10, 10, 10))
    _draw_table(d, 300, 1330, [160, 160, 160], [38, 118], ["営業", "出荷", "受領確認"], [["", "", ""]], f_hdr, f_body)

    arr = np.array(im, np.uint8)
    # 白黒FAX向けの濃色印影
    a1, c1 = _make_seal_rgba(fd, rng, "round", text="桐生", angle=-8, size=88, color=(42, 42, 46), fade_strength=0.45)
    a2, c2 = _make_seal_rgba(fd, rng, "date", dept="業務", date_txt="26.8.19", sur="鈴木", angle=4, size=104, color=(46, 46, 50), fade_strength=0.5)
    _stamp(arr, a1, c1, 380, 1425)
    _stamp(arr, a2, c2, 540, 1428)

    arr = _skew_rgb(arr, -1.8, bg=250)
    # FAX 特有の濃淡劣化（横すじ＋薄い網点＋感熱かすれ＋ごま塩）を文字可読域に調整して重ねる
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    # 横すじ・白抜け線 (細い 1-2px)
    for _ in range(42):
        y = int(rng.integers(0, h - 2))
        x0 = int(rng.integers(0, w // 2))
        x1 = min(w, x0 + int(rng.integers(120, w)))
        t = int(rng.choice([1, 1, 2]))
        if rng.random() < 0.72:
            keep = rng.random((t, x1 - x0)) < 0.65
            g[y:y + t, x0:x1][keep] = np.minimum(g[y:y + t, x0:x1][keep], rng.uniform(55, 140))
        else:
            g[y:y + t, x0:x1] = 248.0
    # 感熱むら + 細かいかすれ点
    fld = NS.field(rng, h, w, 6)
    g = 255.0 - (255.0 - g) * (0.55 + 0.45 * fld)
    speck_m = rng.random((h, w)) < 0.018
    g[speck_m] = np.where(rng.random(speck_m.sum()) < 0.75, rng.uniform(25, 110), 245.0)
    # 2x2 網点風の軽いザラつき
    bayer = np.tile(np.array([[0, 12], [18, 6]], np.float32), (h // 2 + 1, w // 2 + 1))[:h, :w]
    g = np.clip(g - bayer * 0.9, 0, 255)
    g = cv2.GaussianBlur(g, (0, 0), 0.45)
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def make_04_crumpled(fd, rng):
    W, H = 1240, 1754
    im = Image.new("RGB", (W, H), (249, 246, 239))
    d = ImageDraw.Draw(im)
    f_title = _load_font(fd, "BIZUDMincho-Bold.ttf", 44)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 19)
    f_body = _load_font(fd, "BIZUDMincho-Regular.ttf", 20)
    f_code = _load_font(fd, "MPLUS1Code_wght.ttf", 19)

    d.text((W // 2, 86), "与信限度額変更・特別決裁稟議書", font=f_title, fill=(18, 18, 22), anchor="mm")
    _draw_table(
        d, 90, 145, [190, 340, 190, 340], [56] * 4,
        ["稟議番号", "YS-2025-085", "起案日", "2025年08月18日"],
        [
            ["起案部署", "東京第一営業部 審査担当", "起案者", "山田 史真"],
            ["取引先名称", "霧島機械株式会社 (コード C-8092)", "現行限度額", "¥5,000,000"],
            ["申請限度額", "¥10,000,000 (+¥5,000,000増額)", "契約形態", "継続売買・検収翌月末"],
        ],
        f_hdr, f_body,
    )

    d.text((92, 405), "1. 申請理由・財務審査所見:", font=f_hdr, fill=(18, 18, 22))
    para = [
        "表記取引先について、新規大型プラント案件 (第2工場ライン増設工事・契約番号 K-2501)",
        "の受注に伴い、月間取引額が従来の ¥3,200,000 から最大 ¥8,900,000 へ増加する見込みです。",
        "直近3期の決算書および信用調査報告書 (評点 64点 / 前年比 +3pt) を精査した結果、",
        "自己資本比率 38.4%、営業キャッシュフロー 4.2億円と返済能力に重大な懸念は認められません。",
        "よって特別決裁により与信限度額を ¥10,000,000 へ臨時引き上げたく申請いたします。",
    ]
    for i, ln in enumerate(para):
        d.text((96, 444 + i * 36), ln, font=f_body, fill=(22, 22, 26))

    d.text((92, 650), "2. 付帯条件・担保保全確認表:", font=f_hdr, fill=(18, 18, 22))
    _draw_table(
        d, 90, 692, [190, 410, 220, 240], [44] + [68] * 4,
        ["条件項目", "合意内容・確認基準", "担当窓口", "履行期限"],
        [
            ["検収書類", "発注書および検収確認書の双方原本保管", "審査推進グループ", "毎回納品後 5日"],
            ["担保条件", "取引信用保険 付保枠 ¥7,500,000 適用", "財務審査課 (太田)", "2025/09/01 迄"],
            ["モニタリング", "売掛金残高週次アラート閾値 85% 設定", "情シス課 DB-001", "即時反映済"],
            ["再審査時期", "第2工場案件検収完了後 6ヶ月経過時点", "監査室・審査部", "2026/02/28"],
        ],
        f_hdr, f_body,
    )

    d.text((92, 1052), "3. 決裁承認欄 (重要証憑・原本保管):", font=f_hdr, fill=(18, 18, 22))
    _draw_table(d, 90, 1094, [240, 240, 280, 300], [40, 165], ["部長承認", "経理審査", "役員決裁", "法人角印・受付印"], [["", "", "", ""]], f_hdr, f_body)
    d.text((870, 1270), "霧島機械審査済 #0085", font=_load_font(fd, "BIZUDMincho-Regular.ttf", 14), fill=(35, 35, 42))

    arr = np.array(im, np.uint8)
    a1, c1 = _make_seal_rgba(fd, rng, "date", dept="審査", date_txt="25.8.18", sur="太田", angle=-7, size=108, color=INK_COLORS[0], fade_strength=0.25)
    a2, c2 = _make_seal_rgba(fd, rng, "date", dept="経理", date_txt="25.8.19", sur="中村", angle=5, size=106, color=INK_COLORS[1], fade_strength=0.28)
    a3, c3 = _make_seal_rgba(fd, rng, "square", text="特別決裁之印", angle=-3, size=116, color=INK_COLORS[2], fade_strength=0.25)
    _stamp(arr, a1, c1, 210, 1205)
    _stamp(arr, a2, c2, 450, 1205)
    _stamp(arr, a3, c3, 995, 1196)

    # しわ・コーヒーしみ・部分的な水ぬれ・とじ穴を視覚的にリアルに、押印や見出しが潰れすぎない強度で重ねる
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    sh = (NS.field(rng, h, w, 7, cv2.INTER_LINEAR) - 0.5) * 0.24 + (NS.field(rng, h, w, 13, cv2.INTER_LINEAR) - 0.5) * 0.12
    crease = np.zeros((h, w), np.float32)
    for _ in range(18):
        p0 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(crease, p0, p1, float(rng.uniform(-0.7, 0.4)), int(rng.integers(1, 3)), cv2.LINE_AA)
    crease = cv2.GaussianBlur(crease, (0, 0), 1.3) * 38.0
    mult = np.clip(1.0 + sh + crease / 255.0, 0.76, 1.05)
    out = np.clip(arr.astype(np.float32) * mult[:, :, None], 0, 255).astype(np.uint8)

    # コーヒー色の輪しみ (RGB で茶色寄りに落とす)
    for _ in range(2):
        f = NS.field(rng, h, w, 5)
        thr = rng.uniform(0.64, 0.76)
        edge = (np.abs(f - thr) < 0.022).astype(np.float32)
        inside = (f > thr).astype(np.float32)
        tint_drop = inside * 0.10 + edge * 0.22
        out_f = out.astype(np.float32)
        out_f[:, :, 0] *= (1.0 - tint_drop * 0.42)
        out_f[:, :, 1] *= (1.0 - tint_drop * 0.78)
        out_f[:, :, 2] *= (1.0 - tint_drop * 1.12)
        out = np.clip(out_f, 0, 255).astype(np.uint8)

    # 左上・中央帯に限定した軽い水ぬれにじみ（下部押印欄は鮮明さを保つ）
    wet_m = np.clip((NS.field(rng, h, w, 4) - 0.55) * 6.0, 0.0, 1.0)
    wet_m[1040:, :] *= 0.12
    blurred = cv2.GaussianBlur(cv2.erode(out, np.ones((2, 2), np.uint8)), (0, 0), 1.4).astype(np.float32)
    out = np.clip(out.astype(np.float32) * (1.0 - wet_m[:, :, None] * 0.65) + blurred * (wet_m[:, :, None] * 0.65), 0, 255).astype(np.uint8)
    out = _apply_gray_op(out, NS.punch, rng)
    return _skew_rgb(out, 1.1, bg=232)


def make_05_seals(fd, rng):
    W, H = 1240, 1754
    im = Image.new("RGB", (W, H), (253, 253, 253))
    d = ImageDraw.Draw(im)
    f_title = _load_font(fd, "BIZUDMincho-Bold.ttf", 44)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 19)
    f_body = _load_font(fd, "BIZUDGothic-Regular.ttf", 20)
    f_code = _load_font(fd, "MPLUS1Code_wght.ttf", 19)

    d.text((W // 2, 84), "業務委託検収確認書兼支払承認票", font=f_title, fill=(18, 18, 22), anchor="mm")
    d.text((92, 152), "発効会社: 霧島機械株式会社  代表取締役 霧島 龍一", font=f_hdr, fill=(18, 18, 22))
    d.text((92, 188), "所在地  : 東京都品川区東品川 2-4-11 機械ビル 8F", font=f_body, fill=(28, 30, 36))
    d.text((92, 222), "受託会社: 東和電子工業株式会社 (法人番号 T2010701044312)", font=f_body, fill=(28, 30, 36))
    d.text((92, 256), "案件番号: K-2501 / 検収基準日: 2026年08月19日", font=f_code, fill=(18, 18, 22))

    # 非印影ダミー1: 白抜き丸ロゴ (右下ではなく上段右に配置)
    d.ellipse([990, 148, 1070, 228], fill=(212, 42, 36))
    d.text((1030, 188), "KM", font=_load_font(fd, "Arimo_wght.ttf", 30), fill=(255, 255, 255), anchor="mm")
    # 非印影ダミー2: 枠なしの赤い警告文字
    d.text((730, 294), "至急・要確認 (原本保管)", font=_load_font(fd, "BIZUDGothic-Bold.ttf", 22), fill=(214, 38, 34))

    _draw_table(
        d, 88, 340, [185, 380, 140, 175, 180], [44] + [76] * 5,
        ["作業番号", "委託業務・納入成果物", "数量", "判定", "検収金額 (税込)"],
        [
            ["WK-O01", "搬送設備据付・試運転調整", "1 式", "合格 ①", "¥880,000"],
            ["WK-O02", "PLC制御ソフト改修 (v2.4)", "1 式", "合格 ②", "¥528,000"],
            ["WK-O03", "安全柵インターロック試験", "4 系統", "合格", "¥198,000"],
            ["WK-O04", "運用マニュアル・配線図一式", "3 部", "受領済", "¥66,000"],
            ["", "", "", "合計支払額", "¥1,672,000"],
        ],
        f_hdr, f_body, align_right_cols=(2, 4),
    )

    # 非印影ダミー3: 表内の赤丸手描き（〇印）
    d.ellipse([755, 404, 795, 444], outline=(215, 40, 36), width=3)

    d.text((92, 825), "部門検収印および支払決裁欄:", font=f_hdr, fill=(18, 18, 22))
    _draw_table(
        d, 88, 868, [265, 265, 265, 265], [44, 150],
        ["工事立会印", "品証検査印", "経理照合印", "検収スタンプ欄"],
        [["", "", "", ""]],
        f_hdr, f_body,
    )
    # 表下部にも重なり確認用の文章
    d.text((92, 1110), "特約: 上記全項目の完了検査に合格したため、契約第9条に基づき支払を承認する。支払先口座は届出済みの通り。", font=f_body, fill=(25, 28, 34))
    _draw_table(
        d, 88, 1180, [210, 420, 430], [44, 110, 110],
        ["確認部門", "担当者所見", "受領印・備考"],
        [
            ["製造技術部", "試運転波形正常・連続稼働 24h 問題なし。", "原本番号: ACC-2026-0819"],
            ["監査室", "契約書・注文書・作業日報との三点照合完了。", "電子保管フォルダ登録済"],
        ],
        f_hdr, f_body,
    )

    arr = np.array(im, np.uint8)
    # 本物印影 5 種類（文字重なり角印、線またぎ日付印、斜め近接認印2つ、青色四角スタンプ）
    a_sq, c_sq = _make_seal_rgba(fd, rng, "square", text="霧島機械之印", angle=2, size=142, color=INK_COLORS[0], fade_strength=0.35)
    a_dt, c_dt = _make_seal_rgba(fd, rng, "date", dept="経理課", date_txt="26.8.18", sur="高橋", angle=-11, size=116, color=INK_COLORS[1], fade_strength=0.58)
    a_r1, c_r1 = _make_seal_rgba(fd, rng, "round", text="渡辺", angle=14, size=88, color=INK_COLORS[2], fade_strength=0.38)
    a_r2, c_r2 = _make_seal_rgba(fd, rng, "round", text="佐藤", angle=-18, size=86, color=INK_COLORS[0], fade_strength=0.42)
    a_rc, c_rc = _make_seal_rgba(fd, rng, "rect", text="検収済", date_txt="2026.08.19", angle=-6, size=170, color=INK_COLORS[3], fade_strength=0.30)

    _stamp(arr, a_sq, c_sq, 560, 200)     # 黒文字の上に角印を重ねる
    _stamp(arr, a_r1, c_r1, 222, 985)     # 枠線近く
    _stamp(arr, a_r2, c_r2, 488, 992)     # 枠線またぎ
    _stamp(arr, a_dt, c_dt, 738, 972)     # かすれ日付印
    _stamp(arr, a_rc, c_rc, 1020, 995)    # 青色四角日付スタンプ
    arr = _skew_rgb(arr, 0.9, bg=252)
    return _apply_gray_op(arr, NS.grain, rng)


def make_06_upside_down(fd, rng):
    W, H = 1240, 1754
    im = Image.new("RGB", (W, H), (248, 248, 246))
    d = ImageDraw.Draw(im)
    f_title = _load_font(fd, "BIZUDGothic-Bold.ttf", 42)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 19)
    f_body = _load_font(fd, "BIZUDGothic-Regular.ttf", 20)
    f_code = _load_font(fd, "MPLUS1Code_wght.ttf", 19)

    d.text((W // 2, 86), "出荷指示書兼受領検収伝票", font=f_title, fill=(16, 16, 20), anchor="mm")
    d.text((90, 150), "出荷指示番号: SHP-2026-O409   配送便: チャーター便 2号車", font=f_code, fill=(18, 18, 22))
    d.text((90, 188), "出荷元: 桐生精密工業 関東物流センター → 納品先: 中部製缶(株) 静岡工場", font=f_body, fill=(24, 24, 30))

    headers = ["荷姿No.", "品番 (OEM / LOT)", "製品名称", "出荷数", "検査合否", "検収受領備考"]
    rows = [
        ["CTN-01", "P-8840-I0", "油圧バルブブロック A型", "12 個", "合格", "外観傷なし"],
        ["CTN-02", "P-8840-O0", "高圧ホース継手 NPT3/4", "48 本", "合格", "防錆キャップ付"],
        ["CTN-03", "S-1092-B2", "サーボドライバ SV-200", "6 台", "合格", "シリアル控別紙"],
        ["CTN-04", "G-440O-K1", "耐油パッキンセット 10K", "30 組", "合格", "有効期限 2028/08"],
        ["CTN-05", "C-0029-M9", "制御盤ハーネス 5m", "10 本", "合格", "導通試験済"],
        ["CTN-06", "D-7710-X0", "流量センサー FL-15S", "8 個", "合格", "校正証書同梱"],
        ["CTN-07", "DOC-PACK", "納品書・試験成績書一式", "1 式", "添付", "受領署名必須"],
    ]
    _draw_table(d, 86, 248, [120, 180, 315, 115, 120, 218], [46] + [100] * 7, headers, rows, f_hdr, f_body, align_right_cols=(3,))

    d.text((90, 1050), "受領証明欄 (納品先ご担当者様ご記名・ご押印):", font=f_hdr, fill=(18, 18, 22))
    _draw_table(d, 86, 1094, [240, 280, 260, 288], [44, 150], ["物流出庫印", "品質検査印", "配送ドライバー", "納品先受領印"], [["", "", "", ""]], f_hdr, f_body)
    d.text((90, 1324), "※本伝票は180度上下逆スキャン・粗画質コピー想定テストサンプルです。OCR/表/押印の自動向き補正を確認できます。", font=_load_font(fd, "BIZUDGothic-Regular.ttf", 17), fill=(42, 46, 54))

    arr = np.array(im, np.uint8)
    a1, c1 = _make_seal_rgba(fd, rng, "round", text="森本", angle=-10, size=88, color=INK_COLORS[0], fade_strength=0.35)
    a2, c2 = _make_seal_rgba(fd, rng, "date", dept="品証", date_txt="26.8.19", sur="清水", angle=7, size=106, color=INK_COLORS[1], fade_strength=0.45)
    a3, c3 = _make_seal_rgba(fd, rng, "rect", text="受領済", date_txt="2026.08.19", angle=-3, size=168, color=INK_COLORS[0], fade_strength=0.35)
    _stamp(arr, a1, c1, 206, 1210)
    _stamp(arr, a2, c2, 466, 1210)
    _stamp(arr, a3, c3, 995, 1210)

    arr = _skew_rgb(arr, 1.8, bg=244)
    # 軽めの複写劣化＋影＋低JPEG品質を適用してから 180 度回転
    arr = _apply_gray_op(arr, NS.shadow, rng)
    small = cv2.resize(arr, (int(W * 0.62), int(H * 0.62)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 28])
    if ok:
        small = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    arr = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    arr = cv2.rotate(arr, cv2.ROTATE_180)
    return arr


def make_07_dark_photo(fd, rng):
    W, H = 1240, 1754
    im = Image.new("RGB", (W, H), (244, 241, 234))
    d = ImageDraw.Draw(im)
    f_title = _load_font(fd, "BIZUDGothic-Bold.ttf", 40)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 19)
    f_body = _load_font(fd, "BIZUDGothic-Regular.ttf", 20)
    f_hand = _load_font(fd, "KleeOne-Regular.ttf", 24)

    d.text((W // 2, 88), "設備据付工事 出来高検収報告書", font=f_title, fill=(18, 20, 24), anchor="mm")
    d.text((92, 152), "工事件名: K-2501 第2工場搬送設備据付工事 (2期分)", font=f_hdr, fill=(18, 20, 24))
    d.text((92, 190), "施工業者: 橋沢建設工業株式会社  現場代理人: 木村 太誠", font=f_body, fill=(24, 26, 32))
    d.text((92, 226), "現場検査日: 2026年08月19日  天候: 曇 (屋内照明下撮影)", font=f_body, fill=(24, 26, 32))

    headers = ["工種項目", "設計仕様", "進捗出来高", "検査判定", "認定金額 (円)"]
    rows = [
        ["コンベヤ基礎アンカー", "M16 ケミカル 48本", "100%", "合格", "¥1,240,000"],
        ["メインフレーム架台組", "SS400 塗装品", "100%", "合格", "¥3,850,000"],
        ["制御盤・動力一次配線", "CV-T 38sq 敷設", "85%", "継続中", "¥1,615,000"],
        ["安全センサー・光電管", "PLd カテゴリ3対応", "100%", "合格", "¥790,000"],
        ["総合連動負荷試験", "定格 1.5t 連続2h", "完了", "合格確認", "¥620,000"],
    ]
    _draw_table(d, 86, 286, [255, 255, 165, 165, 228], [46] + [102] * 5, headers, rows, f_hdr, f_body, align_right_cols=(2, 4))

    d.rectangle([86, 892, W - 86, 1280], outline=(35, 38, 44), width=2)
    d.text((106, 910), "立会者所見・現場是正コメント (手書き):", font=f_hdr, fill=(18, 20, 24))
    _draw_jitter_text(d, 114, 968, "・動力一次配線の端末ラベル (No.P-0O8 / P-0O9) 8/21 迄に貼付完了予定。", f_hand, rng)
    _draw_jitter_text(d, 114, 1034, "・非常停止ボタン動作確認および防護カバー締結トルク基準値内を確認済。", f_hand, rng)
    _draw_jitter_text(d, 114, 1106, "・検収承認金額計: ¥8,115,000 (税抜) — 本紙控え現場事務所保管", f_hand, rng)

    _draw_table(d, 740, 1340, [165, 165], [40, 126], ["監督員印", "施工責任印"], [["", ""]], f_hdr, f_body)

    arr = np.array(im, np.uint8)
    a1, c1 = _make_seal_rgba(fd, rng, "date", dept="施設", date_txt="26.8.19", sur="清水", angle=-9, size=104, color=INK_COLORS[0], fade_strength=0.35)
    a2, c2 = _make_seal_rgba(fd, rng, "round", text="木村", angle=11, size=88, color=INK_COLORS[1], fade_strength=0.4)
    _stamp(arr, a1, c1, 822, 1445)
    _stamp(arr, a2, c2, 988, 1445)

    # 暗い机背景への斜めスマホ撮影（射影ゆがみ＋方向性の照明影＋暗所露出＋センサ粒ノイズ＋軽い手ぶれ）
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[68, 42], [W - 44, 88], [W - 82, H - 56], [36, H - 72]])
    M = cv2.getPerspectiveTransform(src, dst)
    desk = np.clip(62 + cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3.0) * 14, 24, 108)
    desk_rgb = np.stack([desk * 0.92, desk * 0.80, desk * 0.68], axis=2)
    mask = cv2.warpPerspective(np.ones((H, W), np.float32), M, (W, H))
    warped = cv2.warpPerspective(arr.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    comp = warped * mask[:, :, None] + desk_rgb * (1.0 - mask[:, :, None])

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # 右上から左下へ暗くなる照明むら＋周辺減光＋暗所露光
    grad = 0.86 - 0.34 * np.clip((xx / W * 0.55 + (1.0 - yy / H) * 0.45), 0, 1)
    vig = 1.0 - 0.24 * np.clip(np.hypot((xx - W / 2) / W, (yy - H / 2) / H) * 1.4, 0, 1)
    comp = comp * (grad * vig)[:, :, None] * 0.78
    # 軽い手ぶれ＋CMOS粒ノイズ
    K = np.zeros((5, 5), np.float32)
    K[2, 1:4] = 1.0 / 3.0
    comp = cv2.filter2D(comp, -1, K)
    comp += rng.normal(0, 6.5, comp.shape).astype(np.float32)
    return np.clip(comp, 0, 255).astype(np.uint8)


def make_08_sideways_log(fd, rng):
    # 横長 A4 (1754 x 1240) で作成してから反時計回りに90度回転 -> 縦長(横倒し)ページ 1240 x 1754
    W, H = 1754, 1240
    im = Image.new("RGB", (W, H), (252, 253, 254))
    d = ImageDraw.Draw(im)
    f_title = _load_font(fd, "BIZUDGothic-Bold.ttf", 34)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 17)
    f_log = _load_font(fd, "MPLUS1Code_wght.ttf", 15)
    f_body = _load_font(fd, "BIZUDGothic-Regular.ttf", 17)

    d.text((84, 52), "日次バックアップ実行ログおよびシステム照合確認表 (2025年12月度 監査証拠)", font=f_title, fill=(18, 22, 30))
    d.text((84, 100), "対象ノード: DB01 / SV-O02 / ARC-809   生成元: audit-backup-daemon v3.12   分類: 統制証跡 #ITGC-04", font=f_log, fill=(40, 48, 60))

    # 上段: 高密度な極小等幅システムログ (16行)
    d.rectangle([82, 134, W - 82, 572], outline=(70, 80, 96), width=2)
    log_lines = [
        "2025-12-01T02:00:04Z [INFO] job=BK-20251201-O0 host=DB01    status=OK bytes=48,912,004,120 sha256=8f0O9c1e...3a7b elapsed=412.4s",
        "2025-12-02T02:00:05Z [INFO] job=BK-20251202-O0 host=DB01    status=OK bytes=49,005,112,880 sha256=4a19d0O2...91f0 elapsed=418.1s",
        "2025-12-03T02:00:04Z [WARN] job=BK-20251203-0I host=SV-O02  retry=1  bytes=12,440,980,200 sha256=7e2100Oc...44a1 elapsed=195.0s",
        "2025-12-04T02:00:06Z [INFO] job=BK-20251204-O0 host=DB01    status=OK bytes=49,330,774,016 sha256=9c0018ef...1b29 elapsed=420.6s",
        "2025-12-05T02:00:04Z [INFO] job=BK-20251205-O0 host=SV-O02  status=OK bytes=12,510,009,600 sha256=2f88O1c4...70d3 elapsed=148.2s",
        "2025-12-08T02:00:05Z [INFO] job=BK-20251208-O0 host=DB01    status=OK bytes=50,118,402,944 sha256=0O47a91b...c8e2 elapsed=429.7s",
        "2025-12-09T02:00:04Z [ERR ] job=BK-20251209-I0 host=ARC-809 code=E-4082 timeout on volume /vol0O -> fallback mirror OK",
        "2025-12-10T02:00:05Z [INFO] job=BK-20251210-O0 host=DB01    status=OK bytes=50,490,221,312 sha256=6d12e80O...5a04 elapsed=431.2s",
        "2025-12-11T02:00:04Z [INFO] job=BK-20251211-O0 host=SV-O02  status=OK bytes=12,688,104,448 sha256=1a90f33c...88b1 elapsed=151.8s",
        "2025-12-12T02:00:05Z [INFO] job=BK-20251212-O0 host=DB01    status=OK bytes=50,802,990,080 sha256=5c770O19...2d6f elapsed=435.4s",
        "2025-12-15T02:00:04Z [WARN] job=BK-20251215-0O host=DB01    patch=CVE-2025-440O reboot verified; snapshot snap-0098O1 OK",
        "2025-12-16T02:00:05Z [INFO] job=BK-20251216-O0 host=SV-O02  status=OK bytes=12,904,552,704 sha256=3e14b70O...9e20 elapsed=154.1s",
        "2025-12-17T02:00:04Z [INFO] job=BK-20251217-O0 host=ARC-809 status=OK bytes=98,220,104,512 sha256=7a09c21d...4f12 elapsed=802.3s",
        "2025-12-18T02:00:05Z [INFO] job=BK-20251218-O0 host=DB01    status=OK bytes=51,204,881,920 sha256=c40O18fa...6b07 elapsed=440.9s",
        "2025-12-19T02:00:04Z [INFO] job=BK-20251219-O0 host=DB01    status=OK bytes=51,440,002,560 sha256=e901a44c...0O3d elapsed=443.2s",
    ]
    for i, ln in enumerate(log_lines):
        d.text((98, 148 + i * 27), ln, font=f_log, fill=(18, 22, 28))

    # 下段: 日次照合確認表 + 確認印欄
    d.text((84, 594), "月次統制照合チェック表 (IT全般統制運用テスト用):", font=f_hdr, fill=(18, 22, 30))
    headers = ["照合ID", "対象システム・ボリューム", "異常・警告件数", "是正措置番号", "判定 / 確認欄"]
    rows = [
        ["ITGC-01", "DB01 (基幹会計データベース)", "0 件", "該当なし", "適正 (自動検証一致)"],
        ["ITGC-02", "SV-O02 (電子証憑ストレージ)", "警告 1 件 (再試行済)", "INC-2025-1203", "適正 (12/03 正常終了)"],
        ["ITGC-03", "ARC-809 (長期コールド書庫)", "エラー 1 件 (切替済)", "CHG-2025-1209", "適正 (代替系完全性OK)"],
        ["ITGC-04", "DB01 パッチ適用後スナップショット", "警告 1 件 (再起動)", "SEC-2025-440O", "適正 (脆弱性対策完了)"],
        ["ITGC-05", "暗号化鍵ローテーション検証", "0 件", "KEY-2025-0O8", "適正 (監査室立会済)"],
    ]
    _draw_table(d, 82, 628, [130, 390, 270, 225, 295], [40] + [68] * 5, headers, rows, f_hdr, f_body)

    _draw_table(d, 1418, 628, [126, 126], [40, 140], ["情報シス", "内部監査"], [["", ""]], f_hdr, f_body)
    d.text((1420, 838), "照合完了: 2026/01/05", font=f_body, fill=(30, 35, 44))
    d.text((84, 1086), "注記: 本ログ帳票は 90度横倒しスキャンおよび極小等幅文字列・0/O識別・general自動判定の動作確認用プリセットです。", font=f_body, fill=(40, 46, 56))

    arr = np.array(im, np.uint8)
    _highlighter(arr, 94, 308, 1620, 336, color=(255, 232, 165))
    a1, c1 = _make_seal_rgba(fd, rng, "date", dept="情シス", date_txt="26.1.5", sur="斉藤", angle=6, size=94, color=INK_COLORS[0], fade_strength=0.35)
    a2, c2 = _make_seal_rgba(fd, rng, "date", dept="監査室", date_txt="26.1.6", sur="渡辺", angle=-8, size=94, color=INK_COLORS[1], fade_strength=0.40)
    _stamp(arr, a1, c1, 1481, 738)
    _stamp(arr, a2, c2, 1607, 738)
    arr = _skew_rgb(arr, 0.8, bg=252)
    arr = _apply_gray_op(arr, NS.grain, rng)
    # 90度横倒しにする
    return cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _squash_v(rgb_u8, yscale):
    H, W = rgb_u8.shape[:2]
    nh = max(32, int(round(H * float(yscale))))
    return cv2.resize(rgb_u8, (W, nh), interpolation=cv2.INTER_AREA)


WIDE_TABLE_SPECS = {
    "09_wide_squashed_strip.jpg": {
        "headers": ["伝票番号", "計上日", "部門", "勘定科目", "補助科目", "取引先コード", "取引先名", "摘要・品目", "税率", "税抜金額", "消費税", "税込金額"],
        "rows": [
            ["JNL-261101", "2026/11/02", "営業1", "外注加工費", "システム改修", "V-1042", "東日本システム株式会社", "基幹会計インターフェース改修費", "10%", "420,000", "42,000", "462,000"],
            ["JNL-261102", "2026/11/05", "物流2", "荷造運賃", "定期便運賃", "V-2088", "北海トランスポート株式会社", "札幌〜仙台 定期幹線輸送 (10月分)", "10%", "185,500", "18,550", "204,050"],
            ["JNL-261103", "2026/11/08", "総務", "消耗品費", "事務用品", "V-3310", "東京オフィスサプライ(株)", "監査証憑保管用バインダー 120冊", "10%", "64,800", "6,480", "71,280"],
            ["JNL-261104", "2026/11/12", "製造1", "仕入高", "精密部品", "V-4019", "信州精機工業株式会社", "ベアリング組立ユニット B-402", "10%", "930,000", "93,000", "1,023,000"],
            ["JNL-261105", "2026/11/15", "情報", "通信費", "クラウド", "V-5107", "クラウドネットサービス(株)", "バックアップストレージ利用料 11月", "10%", "128,000", "12,800", "140,800"],
            ["JNL-261106", "2026/11/19", "営業2", "会議費", "社外打合", "V-6004", "丸の内ビジネスラウンジ", "四半期販売代理店会議 会場使用料", "10%", "48,000", "4,800", "52,800"],
            ["JNL-261107", "2026/11/24", "品質", "修繕費", "校正点検", "V-7215", "京葉計測メンテナンス(株)", "恒温槽・トルク検査装置 年次校正", "10%", "215,000", "21,500", "236,500"],
            ["JNL-261108", "2026/11/28", "総務", "新聞図書費", "法令資料", "V-8091", "日本監査法規出版株式会社", "内部統制実務ガイド2026 追録版", "8%", "18,000", "1,440", "19,440"],
        ],
    },
    "10_wide_crushed_ledger.jpg": {
        "headers": ["No", "資産ID", "取得日", "拠点", "管理部門", "資産区分", "品名・型番", "数量", "単位", "取得価額", "期首帳簿価額", "当期償却額", "期末帳簿価額"],
        "rows": [
            ["1", "FA-1001", "2022/04/01", "東京", "情報シス", "工具器具", "ラックマウントサーバ SR-840", "2", "台", "2,400,000", "1,248,000", "480,000", "768,000"],
            ["2", "FA-1002", "2022/07/15", "東京", "総務部", "建物付属", "入退室認証セキュリティゲート", "1", "式", "1,800,000", "1,320,000", "180,000", "1,140,000"],
            ["3", "FA-1003", "2023/01/10", "横浜", "第1製造", "機械装置", "CNC精密フライス加工機 MX-50", "1", "台", "8,500,000", "6,800,000", "850,000", "5,950,000"],
            ["4", "FA-1004", "2023/04/03", "大阪", "西日本営業", "車両運搬", "ハイブリッド営業車 PR-204", "3", "台", "6,300,000", "4,200,000", "1,050,000", "3,150,000"],
            ["5", "FA-1005", "2023/06/20", "名古屋", "物流センタ", "機械装置", "自動梱包結束ライン PK-910", "1", "式", "4,200,000", "3,150,000", "420,000", "2,730,000"],
            ["6", "FA-1006", "2023/09/01", "福岡", "品質保証", "工具器具", "高精度三次元測定器 QM-300", "1", "台", "3,600,000", "2,520,000", "720,000", "1,800,000"],
            ["7", "FA-1007", "2024/02/12", "東京", "経理財務", "ソフトウェア", "連結決算・証憑管理システム", "1", "式", "5,000,000", "4,000,000", "1,000,000", "3,000,000"],
            ["8", "FA-1008", "2024/05/08", "仙台", "東北支店", "工具器具", "高速両面ドキュメントスキャナ", "4", "台", "640,000", "512,000", "128,000", "384,000"],
            ["9", "FA-1009", "2024/08/19", "札幌", "北海道倉庫", "車両運搬", "電動フォークリフト FL-15E", "2", "台", "3,200,000", "2,666,667", "533,333", "2,133,334"],
            ["10", "FA-1010", "2024/11/01", "横浜", "第2製造", "機械装置", "外観検査カメラユニット VC-80", "2", "組", "1,900,000", "1,583,334", "316,667", "1,266,667"],
            ["11", "FA-1011", "2025/01/20", "大阪", "総務課", "工具器具", "防災無停電電源装置 UPS-6K", "2", "台", "920,000", "797,333", "184,000", "613,333"],
            ["12", "FA-1012", "2025/04/01", "東京", "開発部", "工具器具", "検証用GPUワークステーション", "3", "台", "2,100,000", "2,100,000", "420,000", "1,680,000"],
        ],
    },
    "11_wide_fax_squashed_slip.jpg": {
        "headers": ["伝票No", "納入日", "倉庫", "品目コード", "品名・仕様", "発注数", "検収数", "単位", "単価", "金額(税抜)"],
        "rows": [
            ["DLV-8801", "2026/11/10", "東雲A", "MAT-4012", "耐熱アルミフレーム 2000mm", "120", "120", "本", "1,450", "174,000"],
            ["DLV-8802", "2026/11/11", "東雲A", "MAT-4018", "防振ゴムマウント M8標準", "400", "400", "個", "280", "112,000"],
            ["DLV-8803", "2026/11/12", "大黒B", "ELC-1095", "シールド制御ケーブル 30m巻", "25", "25", "巻", "6,800", "170,000"],
            ["DLV-8804", "2026/11/14", "大黒B", "ELC-1102", "端子台ブロック 12極 DIN対応", "180", "180", "個", "520", "93,600"],
            ["DLV-8805", "2026/11/15", "堺C", "PKG-3004", "緩衝材入りダンボール 140サイズ", "600", "600", "枚", "195", "117,000"],
            ["DLV-8806", "2026/11/18", "堺C", "PKG-3099", "バーコード管理ラベル 強粘着", "50", "50", "巻", "1,240", "62,000"],
            ["DLV-8807", "2026/11/21", "小牧D", "SAF-7021", "静電気対策作業手袋 Lサイズ", "300", "300", "双", "340", "102,000"],
            ["DLV-8808", "2026/11/25", "小牧D", "MNT-9040", "産業用エアフィルタ 交換エレメント", "40", "40", "個", "4,100", "164,000"],
        ],
    },
}


def _paste_a4_top(fd, page_w, page_h, table_rgb, title, subtitle, y_tbl=120, paste_w=1530, squash_v=0.42, skew_deg=0.0):
    """A4 白紙ページの上部に横長・縦潰れ表を貼り付け、下部大半を余白にする。"""
    bg = np.full((page_h, page_w, 3), 252, np.uint8)
    pil_bg = Image.fromarray(bg)
    dp = ImageDraw.Draw(pil_bg)
    f_t = _load_font(fd, "BIZUDGothic-Bold.ttf", 24)
    f_s = _load_font(fd, "BIZUDGothic-Regular.ttf", 15)
    dp.text((62, 46), title, font=f_t, fill=(24, 26, 32))
    dp.text((62, 78), subtitle, font=f_s, fill=(70, 74, 82))
    bg = np.array(pil_bg, np.uint8)

    th, tw = table_rgb.shape[:2]
    nw = int(paste_w)
    nh = max(48, int(round(th * (nw / float(tw)) * squash_v)))
    squashed = cv2.resize(table_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (page_w - nw) // 2
    y1 = min(page_h - 40, y_tbl + nh)
    bg[y_tbl:y1, x0:x0 + nw] = squashed[:y1 - y_tbl, :]
    if abs(skew_deg) > 0.05:
        bg = _skew_rgb(bg, skew_deg, bg=252)
    return bg


def make_09_wide_squashed_strip(fd, rng):
    spec = WIDE_TABLE_SPECS["09_wide_squashed_strip.jpg"]
    W, H = 2360, 490
    im = Image.new("RGB", (W, H), (252, 252, 250))
    d = ImageDraw.Draw(im)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 21)
    f_cell = _load_font(fd, "BIZUDGothic-Regular.ttf", 21)
    f_code = _load_font(fd, "MPLUS1Code_wght.ttf", 21)

    col_w = [156, 138, 108, 170, 174, 150, 322, 420, 104, 160, 146, 170]  # sum=2218
    row_h = [54] + [48] * len(spec["rows"])  # sum=438
    cf = {}
    for r in range(len(spec["rows"])):
        for c in (0, 1, 5, 8, 9, 10, 11):
            cf[(r, c)] = f_code
    _draw_table(
        d, 70, 32, col_w, row_h,
        spec["headers"], spec["rows"], f_hdr, f_cell,
        cell_fonts=cf, align_right_cols=(8, 9, 10, 11),
    )
    a4 = _paste_a4_top(
        fd, 1654, 2339, np.array(im, np.uint8),
        "証憑添付資料: 会計仕訳明細データ抜粋 (12列横長)",
        "出力形式: 横ワイド表を A4 縦用紙へ縦圧縮貼付 (下部余白)",
        y_tbl=115, paste_w=1550, squash_v=0.78,
    )
    a4 = cv2.GaussianBlur(a4, (0, 0), 0.30)
    return _apply_gray_op(a4, NS.grain, rng)


def make_10_wide_crushed_ledger(fd, rng):
    spec = WIDE_TABLE_SPECS["10_wide_crushed_ledger.jpg"]
    W, H = 2380, 680
    im = Image.new("RGB", (W, H), (251, 251, 249))
    d = ImageDraw.Draw(im)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 20)
    f_cell = _load_font(fd, "BIZUDGothic-Regular.ttf", 20)
    f_code = _load_font(fd, "MPLUS1Code_wght.ttf", 20)

    col_w = [82, 126, 142, 102, 152, 162, 392, 78, 78, 190, 218, 206, 218]  # sum=2146
    row_h = [48] + [46] * len(spec["rows"])  # sum=600
    cf = {}
    for r in range(len(spec["rows"])):
        for c in (0, 1, 2, 7, 9, 10, 11, 12):
            cf[(r, c)] = f_code
    _draw_table(
        d, 116, 40, col_w, row_h,
        spec["headers"], spec["rows"], f_hdr, f_cell,
        cell_fonts=cf, align_right_cols=(0, 7, 9, 10, 11, 12),
    )
    a4 = _paste_a4_top(
        fd, 1654, 2339, np.array(im, np.uint8),
        "固定資産台帳・当期減価償却明細 (2026年度上期 監査提出資料)",
        "対象法人: 日本精密システム株式会社  |  単位: 円  |  横13列・縮小貼付ページ",
        y_tbl=115, paste_w=1554, squash_v=0.80, skew_deg=0.20,
    )
    a4 = cv2.GaussianBlur(a4, (0, 0), 0.25)
    return _apply_gray_op(a4, NS.grain, rng)


def make_11_wide_fax_squashed_slip(fd, rng):
    spec = WIDE_TABLE_SPECS["11_wide_fax_squashed_slip.jpg"]
    W, H = 2280, 560
    im = Image.new("RGB", (W, H), (250, 250, 248))
    d = ImageDraw.Draw(im)
    f_hdr = _load_font(fd, "BIZUDGothic-Bold.ttf", 20)
    f_cell = _load_font(fd, "BIZUDGothic-Regular.ttf", 20)
    f_code = _load_font(fd, "MPLUS1Code_wght.ttf", 20)

    col_w = [180, 174, 124, 194, 560, 128, 128, 96, 160, 256]  # sum=2000
    rows_plus = spec["rows"] + [["合計 (税抜)", "", "", "", "", "", "", "", "", "994,600"]]
    row_h = [50] + [48] * len(rows_plus)  # sum=530
    merged = {len(rows_plus): [(0, 9, "小計・検収金額合計 (税抜)"), (9, 1, "994,600")]}
    cf = {}
    for r in range(len(spec["rows"])):
        for c in (0, 1, 3, 5, 6, 8, 9):
            cf[(r, c)] = f_code
    _draw_table(
        d, 140, 18, col_w, row_h,
        spec["headers"], rows_plus, f_hdr, f_cell,
        merged_rows=merged, cell_fonts=cf, align_right_cols=(5, 6, 8, 9),
    )
    a4 = _paste_a4_top(
        fd, 2339, 1654, np.array(im, np.uint8),
        "納品検収集計表 (FAX縦縮み・A4横上段貼付控 / 2026年11月度)",
        "送信元: 東亜資材流通株式会社  第一物流センター  FAX: 03-4412-0891",
        y_tbl=115, paste_w=2200, squash_v=0.56,
    )
    g = cv2.cvtColor(a4, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    fld = NS.field(rng, h, w, 5)
    g = 255.0 - (255.0 - g) * (0.82 + 0.18 * fld)
    sm = rng.random((h, w)) < 0.004
    g[sm] = np.where(rng.random(sm.sum()) < 0.65, rng.uniform(60, 130), 246.0)
    g = cv2.GaussianBlur(g, (0, 0), 0.35)
    arr = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    return _apply_gray_op(arr, NS.grain, rng)


PRESETS = [
    ("01_print.jpg", make_01_print, 86),
    ("02_handwritten.jpg", make_02_handwritten, 84),
    ("03_fax.jpg", make_03_fax, 72),
    ("04_crumpled.jpg", make_04_crumpled, 80),
    ("05_seals.jpg", make_05_seals, 88),
    ("06_seals_upside_down.jpg", make_06_upside_down, 36),
    ("07_dark_skewed_photo.jpg", make_07_dark_photo, 78),
    ("08_sideways_log.jpg", make_08_sideways_log, 82),
    ("09_wide_squashed_strip.jpg", make_09_wide_squashed_strip, 78),
    ("10_wide_crushed_ledger.jpg", make_10_wide_crushed_ledger, 76),
    ("11_wide_fax_squashed_slip.jpg", make_11_wide_fax_squashed_slip, 68),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "demo_samples"))
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--only", default="", help="カンマ区切りまたは部分一致フィルタ")
    args = ap.parse_args()

    fd = _font_dir()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    pats = [p.strip() for p in args.only.split(",") if p.strip()] if args.only else []
    for fn, builder, qual in PRESETS:
        if pats and not any(p in fn for p in pats):
            continue
        rgb = builder(fd, rng)
        out_path = os.path.join(args.out, fn)
        _save_jpg(out_path, rgb, quality=qual)
        kb = os.path.getsize(out_path) / 1024.0
        print(f"wrote {fn:26s} {rgb.shape[1]}x{rgb.shape[0]} ({kb:6.1f} KB)")


if __name__ == "__main__":
    main()
