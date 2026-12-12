#!/usr/bin/env python3
"""実務4帳票パターン生成・OCR/押印/表構造/読み順/速度 スタンドアロン回帰検証スクリプト。

対象パターン:
  1. 縦長 A4 傾斜スキャン (2.1度) 稟議・支払決裁証憑 (角印1+丸印2・空承認印欄の無幻覚・6x5明細表)
  2. 縦長 A4 2段組 J-SOX (ITGC) 監査調書 (左段 -> 右段の読み順維持・5x5集計表)
  3. 90度横倒し ITGC アクセス監査ログ票 (自動90度正立・O/0およびI/1識別子・7x6表)
  4. 180度逆転・淡色グレー細罫線 請求書兼検収明細書 (自動180度正立・角印1・※注記・6x5表)

使い方 (Windows / Linux 共通):
  python ocr/bench_multi_pattern_forms.py
  python ocr/bench_multi_pattern_forms.py --out-dir ./tmp_bench --strict
"""
import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _resolve_repo_dirs(ocr_dir_arg=None):
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if ocr_dir_arg:
        candidates.append(os.path.abspath(ocr_dir_arg))
    candidates.extend([
        here,
        os.path.join(here, "ocr"),
        os.path.join(os.getcwd(), "ocr"),
        os.getcwd(),
    ])
    for c in candidates:
        if os.path.isfile(os.path.join(c, "demo_app.py")) and os.path.isfile(os.path.join(c, "ocr_pipe.py")):
            repo_root = os.path.dirname(c)
            rel_dir = os.path.join(repo_root, "rel")
            return repo_root, c, rel_dir
    raise FileNotFoundError("ocr/demo_app.py が見つかりません。--ocr-dir で ocr ディレクトリを指定してください。")


def _resolve_fonts(repo_root, font_dir_arg=None):
    search_dirs = []
    for d in [
        font_dir_arg,
        os.environ.get("FONT_DIR"),
        os.path.join(repo_root, "data", "fonts_free"),
        "/tmp/fonts_free",
    ]:
        if d and os.path.isdir(d):
            search_dirs.append(os.path.abspath(d))

    for d in search_dirs:
        noto_r = os.path.join(d, "NotoSansJP_wght.ttf")
        noto_m = os.path.join(d, "NotoSerifJP_wght.ttf")
        if os.path.isfile(noto_r):
            mincho_p = noto_m if os.path.isfile(noto_m) else os.path.join(d, "BIZUDMincho-Regular.ttf")
            return {
                "reg": noto_r,
                "bold": noto_r,
                "mincho": mincho_p if os.path.isfile(mincho_p) else noto_r,
                "source": f"open_fonts_noto ({d})",
            }
        reg = os.path.join(d, "BIZUDGothic-Regular.ttf")
        bld = os.path.join(d, "BIZUDGothic-Bold.ttf")
        mincho = os.path.join(d, "BIZUDMincho-Regular.ttf")
        if all(os.path.isfile(p) for p in (reg, bld, mincho)):
            return {"reg": reg, "bold": bld, "mincho": mincho, "source": f"open_fonts_bizud ({d})"}

    # Linux pre-installed SIL OFL Noto CJK fallback
    linux_candidates = [
        (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        ),
        (
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc",
        ),
    ]
    for reg, bld, mincho in linux_candidates:
        if os.path.isfile(reg):
            return {
                "reg": reg,
                "bold": bld if os.path.isfile(bld) else reg,
                "mincho": mincho if os.path.isfile(mincho) else reg,
                "source": "system_noto_cjk (SIL OFL)",
            }

    # Windows local verification fallback (when ../data/fonts_free has not been downloaded yet)
    win_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    win_sets = [
        ("BIZ-UDGothicR.ttc", "BIZ-UDGothicB.ttc", "BIZ-UDMinchoM.ttc"),
        ("YuGothR.ttc", "YuGothB.ttc", "yumindb.ttf"),
        ("meiryo.ttc", "meiryob.ttc", "msmincho.ttc"),
        ("msgothic.ttc", "msgothic.ttc", "msmincho.ttc"),
    ]
    for r_fn, b_fn, m_fn in win_sets:
        rp = os.path.join(win_dir, r_fn)
        if os.path.isfile(rp):
            bp = os.path.join(win_dir, b_fn)
            mp = os.path.join(win_dir, m_fn)
            return {
                "reg": rp,
                "bold": bp if os.path.isfile(bp) else rp,
                "mincho": mp if os.path.isfile(mp) else rp,
                "source": f"windows_system_fallback ({r_fn})",
            }

    raise FileNotFoundError(
        "日本語フォントが見つかりません。`python ocr/free_fonts.py get data/fonts_free` を実行するか --font-dir を指定してください。"
    )


def _resolve_rust_bin_and_ort(repo_root, rust_bin_arg=None):
    exe_name = "ocr-rs.exe" if platform.system() == "Windows" else "ocr-rs"
    bin_path = os.path.abspath(rust_bin_arg) if rust_bin_arg else os.path.join(repo_root, "rust", "target", "release", exe_name)
    if not os.path.isfile(bin_path):
        return None, None

    ort_dylib = os.environ.get("ORT_DYLIB_PATH")
    if ort_dylib and os.path.isfile(ort_dylib):
        return bin_path, ort_dylib

    try:
        import onnxruntime as ort
        capi_dir = os.path.join(os.path.dirname(ort.__file__), "capi")
        patterns = ["onnxruntime.dll"] if platform.system() == "Windows" else ["libonnxruntime.so*", "libonnxruntime*.dylib"]
        matches = []
        for pat in patterns:
            matches.extend(sorted(glob.glob(os.path.join(capi_dir, pat))))
        matches = [m for m in matches if os.path.isfile(m)]
        if matches:
            # Prefer versioned .so.1.x on Linux if present
            matches.sort(key=lambda p: (len(os.path.basename(p)), p), reverse=True)
            return bin_path, matches[0]
    except Exception:
        pass
    return bin_path, None


def _fnt_bold(path, sz):
    return _fnt(path, sz, bold=True)


def _fnt(path, sz, bold=False):
    fo = ImageFont.truetype(path, sz)
    if "wght" in os.path.basename(path).lower() and hasattr(fo, "get_variation_axes"):
        try:
            axes = fo.get_variation_axes()
            vals = [700 if (bold and ax.get("name", b"").lower() in (b"weight", "weight")) else int(max(ax.get("minimum", 400), min(400, ax.get("maximum", 400)))) for ax in axes]
            if bold:
                vals = [min(int(ax.get("maximum", 700)), 700) for ax in axes]
            fo.set_variation_by_axes(vals)
        except Exception:
            pass
    return fo


def _draw_round_seal(img_pil, fonts, cx, cy, r, top_txt, bot_txt, color=(208, 42, 34)):
    ov = Image.new("RGBA", img_pil.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*color, 215), width=max(2, r // 11))
    d.line([cx - r + 4, cy, cx + r - 4, cy], fill=(*color, 195), width=max(1, r // 16))
    fs = max(10, int(r * 0.56))
    fo = _fnt(fonts["mincho"], fs)
    d.text((cx - int(fo.getlength(top_txt) / 2), cy - fs - 2), top_txt, fill=(*color, 215), font=fo)
    d.text((cx - int(fo.getlength(bot_txt) / 2), cy + 2), bot_txt, fill=(*color, 215), font=fo)
    return Image.alpha_composite(img_pil.convert("RGBA"), ov).convert("RGB")


def _draw_square_seal(img_pil, fonts, x0, y0, side, cols_txt, color=(204, 38, 30)):
    ov = Image.new("RGBA", img_pil.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle([x0, y0, x0 + side, y0 + side], outline=(*color, 205), width=max(3, side // 18))
    d.rectangle([x0 + 4, y0 + 4, x0 + side - 4, y0 + side - 4], outline=(*color, 175), width=1)
    n_c = len(cols_txt)
    n_r = max(len(c) for c in cols_txt)
    fs = max(11, int((side - 16) / max(n_c, n_r) * 0.86))
    fo = _fnt(fonts["mincho"], fs)
    for ci, col in enumerate(cols_txt):
        cx = x0 + side - 10 - int((ci + 0.5) * (side - 20) / n_c)
        for ri, ch in enumerate(col):
            cy = y0 + 8 + int(ri * (side - 18) / n_r)
            d.text((cx - fs // 2, cy), ch, fill=(*color, 205), font=fo)
    return Image.alpha_composite(img_pil.convert("RGBA"), ov).convert("RGB")


def _draw_table(d, fonts, x0, y0, col_ws, row_h, rows, border_rgb=(60, 72, 88), hdr_fill=(226, 236, 248), zebra_fill=None, font_sz=16, border_w=2):
    x_edges = [x0]
    for w in col_ws:
        x_edges.append(x_edges[-1] + w)
    y_edges = [y0 + i * row_h for i in range(len(rows) + 1)]
    fo_h = _fnt_bold(fonts["bold"], font_sz)
    fo_b = _fnt(fonts["reg"], font_sz)

    for r_i, row in enumerate(rows):
        ry0, ry1 = y_edges[r_i], y_edges[r_i + 1]
        bg = hdr_fill if r_i == 0 else (zebra_fill if (zebra_fill and r_i % 2 == 1) else (255, 255, 255))
        d.rectangle([x_edges[0], ry0, x_edges[-1], ry1], fill=bg)
        for c_i, val in enumerate(row):
            cx0, cx1 = x_edges[c_i], x_edges[c_i + 1]
            fo = fo_h if r_i == 0 else fo_b
            ty = ry0 + max(3, (row_h - font_sz) // 2 - 1)
            if val and (val[0].isdigit() or val.startswith("¥")):
                tw = fo.getlength(val)
                tx = max(cx0 + 6, int(cx1 - tw - 10))
            else:
                tx = cx0 + 10
            d.text((tx, ty), val, fill=(22, 28, 36), font=fo)

    for ye in y_edges:
        d.line([x_edges[0], ye, x_edges[-1], ye], fill=border_rgb, width=border_w)
    for xe in x_edges:
        d.line([xe, y_edges[0], xe, y_edges[-1]], fill=border_rgb, width=border_w)
    return x_edges[-1], y_edges[-1]


def generate_4_practical_forms(out_dir, fonts, seed=20261211):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    specs = []

    # 1. Portrait A4 Tilted Scan (2.1 deg) + 3 Seals + 2x3 Stamp Box + 6x5 Detail Table
    w1, h1 = 1240, 1754
    im1 = Image.new("RGB", (w1, h1), (251, 250, 247))
    d1 = ImageDraw.Draw(im1)
    d1.text((84, 72), "稟議・支払決裁兼検収証憑（2026年度下期）", fill=(18, 24, 34), font=_fnt_bold(fonts["bold"], 30))
    d1.text((84, 124), "決裁番号: VCH-2026-O084   起案部門: 情報システム部   基準日: 2026-12-10", fill=(32, 38, 48), font=_fnt(fonts["reg"], 18))
    d1.text((84, 158), "取引先: 東都クラウド基盤株式会社（登録番号: T8010001098765）", fill=(32, 38, 48), font=_fnt(fonts["reg"], 18))
    d1.text((84, 192), "件名: 全社IT資産棚卸・外部IF連携および特権ID操作証跡アーカイブ改修", fill=(24, 30, 40), font=_fnt_bold(fonts["bold"], 19))

    ax0, ay0, cw_s, rh_s = 860, 66, 96, 34
    for ci, htxt in enumerate(["承認", "審査", "起案"]):
        cx = ax0 + ci * cw_s
        d1.rectangle([cx, ay0, cx + cw_s, ay0 + rh_s], fill=(235, 240, 246), outline=(70, 80, 92), width=2)
        d1.text((cx + 28, ay0 + 7), htxt, fill=(25, 30, 38), font=_fnt_bold(fonts["bold"], 17))
        d1.rectangle([cx, ay0 + rh_s, cx + cw_s, ay0 + rh_s + 86], fill=(252, 251, 248), outline=(70, 80, 92), width=2)

    rows1 = [
        ["項番", "分類カテゴリ", "施策・手配内容", "実績完了日", "金額(税抜)"],
        ["1", "基盤IT統制", "工場側IF仕様変更・部材手配", "2026-11-28", "¥4,850,000"],
        ["2", "証跡アーカイブ", "特権IDログ長期アーカイブ構築", "2026-12-04", "¥3,200,000"],
        ["3", "AI検索・審査", "社内規程AI検索・自動審査連携", "2026-12-09", "¥2,640,000"],
        ["4", "販売リベート", "代理店リベート計算・配賦検証", "2026-12-10", "¥1,910,000"],
        ["合計", "全4件検収済", "旧OS端末交換手配を含む総額", "2026-12-10", "¥12,600,000"],
    ]
    _draw_table(d1, fonts, 84, 268, [86, 196, 430, 176, 184], 54, rows1, font_sz=16, zebra_fill=(244, 247, 252))
    d1.text((84, 628), "※金額単位は円(税抜)です。検収完了日および証憑番号の照合を完了しています。", fill=(40, 46, 56), font=_fnt(fonts["reg"], 16))
    d1.text((84, 664), "※監査備考: 予算配賦基準に基づき財務経理部および内部監査室へ共有済。", fill=(40, 46, 56), font=_fnt(fonts["reg"], 16))

    im1 = _draw_square_seal(im1, fonts, 690, 134, 96, ["東都ク", "ラウド", "基盤印"])
    im1 = _draw_round_seal(im1, fonts, ax0 + 48, ay0 + rh_s + 43, 31, "佐藤", "承認")
    im1 = _draw_round_seal(im1, fonts, ax0 + cw_s + 48, ay0 + rh_s + 43, 31, "鈴木", "審査")

    arr1 = np.asarray(im1)[:, :, ::-1].copy()
    m_rot = cv2.getRotationMatrix2D((w1 / 2, h1 / 2), 2.1, 1.0)
    arr1 = cv2.warpAffine(arr1, m_rot, (w1, h1), flags=cv2.INTER_CUBIC, borderValue=(246, 245, 241))
    noise1 = rng.normal(0, 3.2, size=arr1.shape)
    arr1 = np.clip(arr1.astype(np.float32) + noise1, 0, 255).astype(np.uint8)
    p1 = os.path.join(out_dir, "pat01_portrait_skew_seals_voucher.jpg")
    cv2.imwrite(p1, arr1, [cv2.IMWRITE_JPEG_QUALITY, 90])
    specs.append({
        "id": "pat01_portrait_skew_voucher",
        "title": "①縦長傾斜スキャン決裁書(印影3+表)",
        "path": p1,
        "gt_tokens": [
            "稟議・支払決裁兼検収証憑", "VCH-2026-O084", "情報システム部", "2026-12-10",
            "T8010001098765", "全社IT資産棚卸", "外部IF連携", "特権ID操作証跡アーカイブ改修",
            "分類カテゴリ", "施策・手配内容", "実績完了日", "基盤IT統制", "工場側IF仕様変更・部材手配",
            "2026-11-28", "¥4,850,000", "証跡アーカイブ", "特権IDログ長期アーカイブ構築", "¥3,200,000",
            "AI検索・審査", "社内規程AI検索・自動審査連携", "¥2,640,000",
            "販売リベート", "代理店リベート計算・配賦検証", "¥1,910,000",
            "旧OS端末交換手配を含む総額", "¥12,600,000", "予算配賦基準", "内部監査室",
        ],
        "main_table": (6, 5),
        "want_seals": 3,
        "check_col_order": None,
    })

    # 2. Portrait A4 2-Column J-SOX / ITGC Working Paper + 5x5 Summary Table
    w2, h2 = 1240, 1754
    im2 = Image.new("RGB", (w2, h2), (255, 255, 255))
    d2 = ImageDraw.Draw(im2)
    d2.text((80, 68), "2026年度 J-SOX IT全般統制（ITGC）整備・運用評価調書", fill=(16, 22, 32), font=_fnt_bold(fonts["bold"], 27))
    d2.text((80, 114), "調書番号: AUD-2026-Q3-19   対象システム: SYS-PRD-01 / DB_PRD01   評価基準日: 2026-12-10", fill=(36, 42, 52), font=_fnt(fonts["reg"], 17))
    d2.line([80, 148, 1160, 148], fill=(120, 132, 148), width=2)

    left_lines = [
        "【第1節 アクセス管理統制 #ITGC-04】",
        "特権IDの付与および四半期棚卸手続について、",
        "情報システム部の承認記録と実機設定を照合した。",
        "退職者および異動者のアカウント停止手配は",
        "実績完了日ベースで全件営業日内に完了している。",
        "また外部ベンダ用VPN端末の証明書更新記録を",
        "アーカイブ台帳からサンプリング検証した結果、",
        "未承認アクセスや権限逸脱は検出されなかった。",
    ]
    right_lines = [
        "【第2節 変更管理・外部IF統制 #ITGC-09】",
        "本番環境へのリリース申請と工場側IF仕様変更の",
        "回帰テスト証跡を全25件ウォークスルーした。",
        "代理店リベート計算バッチおよびAI検索基盤の",
        "パラメータ変更は変更管理チケットPO2611-0092",
        "と1対1で整合しており本番障害はゼロであった。",
        "※母集団件数および抽出サンプル数は下表の通り。",
        "※検出事項なし（内部統制は有効と評価する）。",
    ]
    fo_ch = _fnt_bold(fonts["bold"], 18)
    fo_cb = _fnt(fonts["reg"], 17)
    for idx, ln in enumerate(left_lines):
        d2.text((80, 176 + idx * 42), ln, fill=(20, 26, 34), font=fo_ch if idx == 0 else fo_cb)
    for idx, ln in enumerate(right_lines):
        d2.text((646, 176 + idx * 42), ln, fill=(20, 26, 34), font=fo_ch if idx == 0 else fo_cb)

    rows2 = [
        ["統制コード", "分類カテゴリ", "母集団件数", "サンプル数", "評価結果"],
        ["#ITGC-04", "特権ID・アクセス管理", "148", "25", "有効(不備0)"],
        ["#ITGC-09", "変更管理・工場側IF", "92", "15", "有効(不備0)"],
        ["#ITGC-12", "ジョブ監視・アーカイブ", "365", "30", "有効(不備0)"],
        ["合計", "全3領域ITGC集計", "605", "70", "すべて有効"],
    ]
    _draw_table(d2, fonts, 80, 560, [160, 310, 180, 180, 250], 52, rows2, font_sz=17, zebra_fill=(246, 249, 253))
    p2 = os.path.join(out_dir, "pat02_two_column_jsox_report.png")
    im2.save(p2)
    specs.append({
        "id": "pat02_two_col_jsox",
        "title": "②縦長2段組J-SOX監査調書(段組+表)",
        "path": p2,
        "gt_tokens": [
            "IT全般統制", "AUD-2026-Q3-19", "SYS-PRD-01", "DB_PRD01", "#ITGC-04",
            "特権IDの付与および四半期棚卸手続について", "アカウント停止手配は", "実績完了日ベースで全件営業日内に完了している",
            "アーカイブ台帳からサンプリング検証した結果", "#ITGC-09", "工場側IF仕様変更の",
            "代理店リベート計算バッチおよびAI検索基盤の", "PO2611-0092", "分類カテゴリ",
            "特権ID・アクセス管理", "変更管理・工場側IF", "ジョブ監視・アーカイブ", "#ITGC-12", "605",
        ],
        "main_table": (5, 5),
        "want_seals": 0,
        "check_col_order": ("#ITGC-04", "#ITGC-09"),
    })

    # 3. 90-deg Rotated Sideways ITGC System Access Log (O/0 & I/1 codes + 7x6 Table)
    w3, h3 = 1640, 1160
    im3 = Image.new("RGB", (w3, h3), (255, 255, 255))
    d3 = ImageDraw.Draw(im3)
    d3.text((76, 58), "システム監査証跡ログ抽出一覧（特権ID・外部IFバッチ実行記録）", fill=(18, 24, 34), font=_fnt_bold(fonts["bold"], 26))
    d3.text((76, 104), "抽出ジョブ: LOG-2026-O019   対象ホスト: WEB01 / APP_01 / DB_PRD01   ※時刻はJST表記", fill=(36, 42, 52), font=_fnt(fonts["reg"], 17))
    rows3 = [
        ["イベントID", "実行時刻", "ホスト名", "分類カテゴリ", "操作・ジョブ内容", "判定"],
        ["EVT-10O8-A0", "01:19:06", "WEB01", "証明書更新", "全銀API証明書ローテーション", "正常完了"],
        ["EVT-10O8-B1", "02:05:44", "APP_01", "工場側IF連携", "生産実績IFファイル受信・検収", "正常完了"],
        ["EVT-10O8-C2", "02:54:38", "DB_PRD01", "証跡アーカイブ", "特権ID操作ログ暗号化アーカイブ", "正常完了"],
        ["EVT-10O8-D3", "03:12:15", "MON01", "AI異常検知", "夜間バッチAI検索インデックス更新", "正常完了"],
        ["EVT-10O8-E4", "04:00:02", "SV_002", "販売リベート", "代理店リベート月次配賦バッチ", "正常完了"],
        ["EVT-10O8-F5", "04:45:19", "IO04", "端末棚卸", "旧OS端末交換手配リスト出力", "要確認"],
    ]
    _draw_table(d3, fonts, 76, 156, [190, 150, 160, 210, 560, 180], 54, rows3, font_sz=17, zebra_fill=(243, 247, 252))
    p3 = os.path.join(out_dir, "pat03_rot90_itgc_access_log.jpg")
    im3.transpose(Image.Transpose.ROTATE_90).save(p3, quality=93)
    specs.append({
        "id": "pat03_rot90_itgc_log",
        "title": "③90度横倒しアクセス監査ログ(O/0+表)",
        "path": p3,
        "gt_tokens": [
            "システム監査証跡ログ抽出一覧", "LOG-2026-O019", "WEB01", "APP_01", "DB_PRD01",
            "分類カテゴリ", "EVT-10O8-A0", "01:19:06", "全銀API証明書ローテーション",
            "EVT-10O8-B1", "工場側IF連携", "EVT-10O8-C2", "証跡アーカイブ", "特権ID操作ログ暗号化アーカイブ",
            "EVT-10O8-D3", "MON01", "AI異常検知", "EVT-10O8-E4", "SV_002", "販売リベート", "代理店リベート月次配賦バッチ",
            "EVT-10O8-F5", "IO04", "旧OS端末交換手配リスト出力",
        ],
        "main_table": (7, 6),
        "want_seals": 0,
        "check_col_order": None,
    })

    # 4. 180-deg Upside-Down + Faint Light-Gray Gridlines Invoice (Square Seal + 6x5 Table)
    w4, h4 = 1240, 1650
    im4 = Image.new("RGB", (w4, h4), (255, 255, 255))
    d4 = ImageDraw.Draw(im4)
    d4.text((82, 74), "御請求書兼検収明細書", fill=(18, 24, 34), font=_fnt_bold(fonts["bold"], 30))
    d4.text((82, 128), "請求番号: INV-2026-0195   発注番号: PO2611-0048   発行日: 2026-12-10", fill=(32, 38, 48), font=_fnt(fonts["reg"], 18))
    d4.text((82, 164), "発行元: 株式会社あおば監査テック   担当: 高橋 亮介", fill=(32, 38, 48), font=_fnt(fonts["reg"], 18))
    rows4 = [
        ["No", "分類カテゴリ", "品目・サービス明細", "検収完了日", "請求金額"],
        ["1", "クラウド保守", "統合ログアーカイブ基盤保守(12月分)", "2026-12-10", "¥680,000"],
        ["2", "外部IF開発", "工場側IFデータ連携アダプタ改修", "2026-12-08", "¥1,250,000"],
        ["3", "AI検索オプション", "社内規程AI検索エンジン利用料", "2026-12-10", "¥420,000"],
        ["4", "端末キッティング", "貸与PCゼロトラスト端末交換手配", "2026-12-05", "¥550,000"],
        ["合計", "税抜請求合計", "消費税(10%): ¥290,000 / 税込 ¥3,190,000", "2026-12-10", "¥2,900,000"],
    ]
    _draw_table(
        d4, fonts, 82, 232, [74, 196, 456, 172, 178], 54, rows4,
        border_rgb=(182, 190, 202), hdr_fill=(234, 241, 250), zebra_fill=(248, 250, 253), font_sz=16, border_w=1,
    )
    d4.text((82, 586), "※軽減税率対象品目はありません。お振込期限: 2027-01-29", fill=(40, 46, 56), font=_fnt(fonts["reg"], 16))
    im4 = _draw_square_seal(im4, fonts, 720, 118, 92, ["あおば", "監査テ", "ック印"])
    p4 = os.path.join(out_dir, "pat04_rot180_faint_grid_invoice.jpg")
    im4.transpose(Image.Transpose.ROTATE_180).save(p4, quality=92)
    specs.append({
        "id": "pat04_rot180_faint_invoice",
        "title": "④180度逆転・淡色細罫線請求書(角印+表)",
        "path": p4,
        "gt_tokens": [
            "御請求書兼検収明細書", "INV-2026-0195", "PO2611-0048", "2026-12-10",
            "株式会社あおば監査テック", "分類カテゴリ", "検収完了日",
            "統合ログアーカイブ基盤保守", "工場側IFデータ連携アダプタ改修", "¥1,250,000",
            "AI検索オプション", "社内規程AI検索エンジン利用料", "¥420,000",
            "貸与PCゼロトラスト端末交換手配", "¥550,000", "¥3,190,000", "¥2,900,000",
            "軽減税率対象品目はありません", "2027-01-29",
        ],
        "main_table": (6, 5),
        "want_seals": 1,
        "check_col_order": None,
    })

    return specs


def _canon(s):
    s = unicodedata.normalize("NFKC", s)
    return s.replace("〜", "~").replace("～", "~").replace("−", "-").strip()


def evaluate_single(spec, res, wall_ms=None):
    lines = res.get("lines") or []
    full_txt = _canon("\n".join(o.get("text", "") for o in lines))
    full_nosp = full_txt.replace(" ", "")
    gts = [_canon(t) for t in spec["gt_tokens"]]
    hits = [t for t in gts if (t in full_txt or t.replace(" ", "") in full_nosp)]
    missed = [t for t in gts if t not in hits]

    tabs = res.get("tables") or []
    shapes = [(int(t["n_rows"]), int(t["n_cols"])) for t in tabs]
    main_table_ok = tuple(spec["main_table"]) in shapes

    stamp_cell_clean = True
    allowed_seal_chars = set("佐藤承認鈴木審査印 ")
    for t in tabs:
        if (int(t["n_rows"]), int(t["n_cols"])) == (2, 3) and len(t.get("grid", [])) == 2:
            # Column 2 ("起案") is completely blank (no seal, no text) and must remain empty;
            # stamped columns 0..1 must be empty or contain only actual seal characters (zero noise hallucination).
            row1 = [(cell or "").strip() for cell in t["grid"][1]]
            if len(row1) >= 3 and row1[2] != "":
                stamp_cell_clean = False
            if any(any(ch not in allowed_seal_chars for ch in c) for c in row1[:2]):
                stamp_cell_clean = False

    seals = res.get("seals") or []
    sure_seals = sum(1 for s in seals if s.get("sure", s.get("p_seal", 0.0) >= 0.8))
    seals_ok = sure_seals == int(spec["want_seals"])

    col_order_ok = True
    if spec.get("check_col_order"):
        left_tok, right_tok = spec["check_col_order"]
        ia = full_txt.find(left_tok)
        ib = full_txt.find(right_tok)
        col_order_ok = ia >= 0 and ib > ia

    ms_map = res.get("ms") or {}
    if wall_ms is None:
        wall_ms = float(
            (ms_map.get("OCR 合計") or 0)
            + (ms_map.get("印影の検出") or 0)
            + (ms_map.get("表の構造", ms_map.get("表の抽出")) or 0)
        )

    return {
        "id": spec["id"],
        "title": spec["title"],
        "hit": len(hits),
        "total": len(gts),
        "pct": round(100.0 * len(hits) / max(len(gts), 1), 1),
        "missed": missed,
        "tables": shapes,
        "main_table_ok": main_table_ok,
        "stamp_cell_clean": stamp_cell_clean,
        "sure_seals": sure_seals,
        "want_seals": spec["want_seals"],
        "seals_ok": seals_ok,
        "col_order_ok": col_order_ok,
        "wall_ms": round(float(wall_ms), 1),
    }


def main():
    ap = argparse.ArgumentParser(description="実務4帳票パターン生成・精度/速度スタンドアロン検証スクリプト")
    ap.add_argument("--ocr-dir", default=None, help="ocr ディレクトリのパス (省略時は自動検出)")
    ap.add_argument("--font-dir", default=None, help="オープンフォントディレクトリ (省略時は data/fonts_free 等を自動検出)")
    ap.add_argument("--out-dir", default=None, help="生成画像および結果JSONの保存先 (省略時は一時ディレクトリ)")
    ap.add_argument("--profile", default="commercial", help="評価プロファイル名 (既定: commercial)")
    ap.add_argument("--rust-bin", default=None, help="ocr-rs 実行バイナリのパス (省略時は rust/target/release/ocr-rs を自動検出)")
    ap.add_argument("--skip-rust", action="store_true", help="Rust (ocr-rs) での比較実行をスキップする")
    ap.add_argument("--min-pass-pct", type=float, default=70.0, help="--strict 時の各帳票最低フレーズ一致率 (%%)")
    ap.add_argument("--strict", action="store_true", help="構造・印影・読み順・ルールゼロ・最低一致率の違反時に終了コード1を返す")
    args = ap.parse_args()

    repo_root, ocr_dir, rel_dir = _resolve_repo_dirs(args.ocr_dir)
    for p in (rel_dir, ocr_dir):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    fonts = _resolve_fonts(repo_root, args.font_dir)
    keep_out = args.out_dir is not None
    out_dir = os.path.abspath(args.out_dir) if keep_out else tempfile.mkdtemp(prefix="audit_4patterns_")

    try:
        import domain
        os.environ["OCR_PROFILE"] = args.profile
        prof_cfg = domain.load(args.profile)

        _saved_argv = sys.argv[:]
        try:
            sys.argv = [sys.argv[0]]
            import demo_app as DA
        finally:
            sys.argv = _saved_argv

        # Ensure custom evaluation profiles (e.g. _qat_v2_eval) are actually bound in DA._PIPES
        if args.profile not in DA._PIPES:
            custom_pipe = DA._mk(prof_cfg)
            DA._PIPES[args.profile] = custom_pipe
            DA._PIPES[DA.PNAME] = custom_pipe
            DA.OCRP = custom_pipe
        fixes_cfg = prof_cfg.get("read", {}).get("fixes", [])
        rule_zero_ok = fixes_cfg == []

        specs = generate_4_practical_forms(out_dir, fonts)
        print(f"[Setup] repo={repo_root}")
        print(f"[Setup] fonts={fonts['source']} | profile={args.profile} | read.fixes={fixes_cfg} (rule_zero_ok={rule_zero_ok})")

        # Warmup Python pipeline
        _ = DA.run(open(specs[0]["path"], "rb").read(), do_seal=True, do_table=True)

        py_evals = []
        for sp in specs:
            raw = open(sp["path"], "rb").read()
            t0 = time.time()
            res = DA.run(raw, do_seal=True, do_table=True)
            dt_ms = (time.time() - t0) * 1000.0
            py_evals.append(evaluate_single(sp, res, wall_ms=dt_ms))

        rs_evals = None
        rs_hdr = None
        if not args.skip_rust:
            rbin, ort_lib = _resolve_rust_bin_and_ort(repo_root, args.rust_bin)
            if rbin:
                env = dict(os.environ)
                if ort_lib:
                    env.setdefault("ORT_DYLIB_PATH", ort_lib)
                rs_json = os.path.join(out_dir, "rust_results.json")
                cmd = [
                    rbin, "run",
                    "--ocr-dir", ocr_dir,
                    "--profile", args.profile,
                    "--seal", "--table",
                    "--workers", "1",
                    "--json", rs_json,
                    *[sp["path"] for sp in specs],
                ]
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if proc.returncode == 0 and os.path.isfile(rs_json):
                    rs_hdr = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
                    rs_raw = json.load(open(rs_json, encoding="utf-8"))
                    rs_evals = [evaluate_single(sp, r_obj) for sp, r_obj in zip(specs, rs_raw)]
                else:
                    print(f"[Warn] Rust CLI skipped/failed (code={proc.returncode}): {proc.stderr.strip()[:240]}")
            else:
                print("[Info] Rust binary not built yet (build with: cd rust && cargo build --release --features full)")

        print("\n=== 実務4帳票パターン 検証結果 ===")
        if rs_hdr:
            print(f"[Rust CLI] {rs_hdr}")
        all_ok = rule_zero_ok
        for i, pe in enumerate(py_evals):
            re_i = rs_evals[i] if rs_evals else None
            ok_py = (
                pe["pct"] >= args.min_pass_pct
                and pe["main_table_ok"]
                and pe["seals_ok"]
                and pe["stamp_cell_clean"]
                and pe["col_order_ok"]
            )
            all_ok &= ok_py
            rs_part = ""
            if re_i:
                ok_rs = (
                    re_i["pct"] >= args.min_pass_pct
                    and re_i["main_table_ok"]
                    and re_i["seals_ok"]
                    and re_i["stamp_cell_clean"]
                    and re_i["col_order_ok"]
                )
                all_ok &= ok_rs
                rs_part = (
                    f" || Rust: {re_i['hit']:2d}/{re_i['total']:2d} ({re_i['pct']:5.1f}%) "
                    f"tabs={re_i['tables']} seals={re_i['sure_seals']}/{re_i['want_seals']} ({re_i['wall_ms']:.0f}ms)"
                )
            status = "PASS" if ok_py and (re_i is None or ok_rs) else "FAIL"
            print(
                f"[{status}] {pe['title']}: "
                f"Python: {pe['hit']:2d}/{pe['total']:2d} ({pe['pct']:5.1f}%) "
                f"tabs={pe['tables']} seals={pe['sure_seals']}/{pe['want_seals']} "
                f"col_order={pe['col_order_ok']} stamp_clean={pe['stamp_cell_clean']} ({pe['wall_ms']:.0f}ms)"
                f"{rs_part}"
            )
            if pe["missed"]:
                print(f"       Py missed: {pe['missed']}")
            if re_i and re_i["missed"] and re_i["missed"] != pe["missed"]:
                print(f"       Rs missed: {re_i['missed']}")

        py_hit_sum = sum(x["hit"] for x in py_evals)
        py_tot_sum = sum(x["total"] for x in py_evals)
        py_avg_ms = sum(x["wall_ms"] for x in py_evals) / len(py_evals)
        print(
            f"\n[Summary] Python Total: {py_hit_sum}/{py_tot_sum} ({100.0*py_hit_sum/py_tot_sum:.1f}%), "
            f"Avg Latency: {py_avg_ms:.1f} ms/page, Rule-Zero: {rule_zero_ok}"
        )
        if rs_evals:
            rs_hit_sum = sum(x["hit"] for x in rs_evals)
            rs_tot_sum = sum(x["total"] for x in rs_evals)
            rs_avg_ms = sum(x["wall_ms"] for x in rs_evals) / len(rs_evals)
            print(
                f"[Summary] Rust   Total: {rs_hit_sum}/{rs_tot_sum} ({100.0*rs_hit_sum/rs_tot_sum:.1f}%), "
                f"Avg Latency: {rs_avg_ms:.1f} ms/page"
            )

        report_path = os.path.join(out_dir, "summary_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "profile": args.profile,
                    "fonts": fonts["source"],
                    "rule_zero_ok": rule_zero_ok,
                    "all_passed": all_ok,
                    "python": py_evals,
                    "rust": rs_evals,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        if keep_out:
            print(f"[Saved] {report_path}")

        if args.strict and not all_ok:
            sys.exit(1)
    finally:
        if not keep_out:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
