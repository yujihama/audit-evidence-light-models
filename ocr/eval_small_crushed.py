#!/usr/bin/env python3
"""極小文字(7〜12px)・つぶれ文字(インク太り/FAX二値化/ボケJPEG/薄字)・丸数字(①〜⑳)・混在A4ページ一括推論の定量評価ベンチマーク。

100% 商用クリーンなオープンフォント(FONT_DIR / --font-dir)とルールゼロ(read.fixes == [])で、以下の4軸を再現性100%で計測する:
  1. small_clean     : 7px / 8px / 9px / 10px / 12px の極小文字単体認識精度
  2. crushed_modes   : 11px・13px における ink_bleed / fax_bilevel / jpeg_defocus / faint_gray の潰れ耐性
  3. circled_audit   : 丸数字(①〜⑳)の外周枠保持率と高画数監査漢字(稟・憑・閾・償・齟・欄)の潰れ判読率
  4. mixed_page_e2e  : 通常本文＋欄外極小注記(7.0pt / 5.5pt / 4.5pt / 3.8pt)混在A4ページのOcrPlus一括認識率と両面裏写り抑制率

Usage:
  python eval_small_crushed.py --profile commercial --font-dir ../data/fonts_free --out-json /tmp/sc_comm.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import domain
from checks import CTCRescorer, OcrPlus
from ocr_pipe import LineReader, _finish, _polar, preprocess_page_gray


PREFERRED_OPEN_FONTS: Tuple[str, ...] = (
    "NotoSansJP_wght.ttf",
    "BIZUDGothic-Regular.ttf",
    "BIZUDGothic-Bold.ttf",
    "NotoSerifJP_wght.ttf",
    "BIZUDMincho-Regular.ttf",
    "MPLUS1Code_wght.ttf",
)

SMALL_CLEAN_LINES: Tuple[str, ...] = (
    "特別稟議と外部証憑の重要度閾値管理",
    "減価償却費および購買棚卸資産の監査証跡",
    "特権ID操作証跡アーカイブ改修と配賦検証",
    "瑕疵担保責任および齟齬解消の稟議決裁欄",
    "①承認番号:LOG-2026-O019②¥1,280,500",
    "③INV-2026-0089④B8-S5-1080⑤98.75%",
    "夜間バッチ監視とバックアップ処理ペース手順",
    "標準OSパッチ適用・キャッシュ領域チェック",
)

CRUSH_TEST_LINES: Tuple[str, ...] = (
    "特別稟議と外部証憑の重要度閾値管理",
    "減価償却費および購買棚卸資産の監査証跡",
    "瑕疵担保責任および齟齬解消の稟議決裁欄",
    "⑩外部証憑の受領印と⑫閾値台帳の突合",
    "①承認番号:LOG-2026-O019②¥1,280,500",
    "代理店リベート計算とオプション契約パック",
)

CIRCLED_AUDIT_LINES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("①特別稟議決裁と②外部証憑原本の突合確認", ("①", "②")),
    ("③減価償却費・④購買棚卸・⑤引当金閾値", ("③", "④", "⑤")),
    ("⑥特権ID棚卸と⑦夜間バッチ証跡⑧承認印", ("⑥", "⑦", "⑧")),
    ("⑨内部統制評価と⑩外部証憑受領印の照合", ("⑨", "⑩")),
    ("⑪重要度閾値台帳と⑫監査証憑保管期限", ("⑪", "⑫")),
    ("⑬委託先監査・⑭瑕疵担保・⑮齟齬解消記録", ("⑬", "⑭", "⑮")),
    ("⑯監査ログID抽出・⑰改竄検知・⑱証憑番号", ("⑯", "⑰", "⑱")),
    ("⑲期末棚卸立会と⑳特別稟議承認欄の確認", ("⑲", "⑳")),
)


def edit_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, cur, dp[j - 1])
            prev = cur
    return max(0.0, 1.0 - dp[-1] / max(len(a), len(b)))


def resolve_eval_fonts(font_dir: str) -> List[Tuple[str, str]]:
    cands: List[Tuple[str, str]] = []
    if font_dir and os.path.isdir(font_dir):
        for fn in PREFERRED_OPEN_FONTS:
            fp = os.path.join(font_dir, fn)
            if os.path.isfile(fp):
                cands.append((os.path.splitext(fn)[0], fp))
    if len(cands) < 2:
        for sys_nm, sys_fp in (
            ("NotoSansCJK-Regular", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            ("NotoSansCJK-Bold", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
            ("NotoSerifCJK-Regular", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"),
        ):
            if os.path.isfile(sys_fp):
                cands.append((sys_nm, sys_fp))

    verified: List[Tuple[str, str]] = []
    for nm, fp in cands:
        try:
            f = ImageFont.truetype(fp, 20)
            im = Image.new("L", (240, 32), 255)
            ImageDraw.Draw(im).text((4, 4), "特別稟議①⑩⑳ABC", font=f, fill=0)
            if int((np.asarray(im) < 200).sum()) >= 150:
                verified.append((nm, fp))
        except Exception:
            continue
    if not verified:
        raise RuntimeError(f"No valid Japanese open fonts found in {font_dir!r}")
    return verified[:5]


def render_raw_line(text: str, fs: int, font_path: str, ink: int = 20, bg: int = 248) -> np.ndarray:
    fnt = ImageFont.truetype(font_path, fs)
    pad_x = max(3, int(round(fs * 0.45)))
    pad_y = max(2, int(round(fs * 0.22)))
    dummy = Image.new("L", (16, 16), bg)
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=fnt)
    tw = max(8, bbox[2] - bbox[0])
    th = max(6, bbox[3] - bbox[1])
    im = Image.new("L", (tw + 2 * pad_x, th + 2 * pad_y), bg)
    ImageDraw.Draw(im).text((pad_x - bbox[0], pad_y - bbox[1]), text, font=fnt, fill=ink)
    return np.asarray(im, dtype=np.uint8)


def apply_crush(arr: np.ndarray, mode: str) -> np.ndarray:
    a = arr.astype(np.float32)
    if mode == "clean_aa":
        return arr
    if mode == "ink_bleed":
        blurred = cv2.GaussianBlur(a, (0, 0), 0.78)
        norm = np.clip(blurred / 250.0, 0.0, 1.0)
        return np.clip(np.power(norm, 1.92) * 246.0, 0, 255).astype(np.uint8)
    if mode == "fax_bilevel":
        blurred = cv2.GaussianBlur(a, (0, 0), 0.64)
        return np.where(blurred < 180.0, 16, 250).astype(np.uint8)
    if mode == "jpeg_defocus":
        blurred = np.clip(cv2.GaussianBlur(a, (0, 0), 0.90), 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, 23])
        return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE) if ok else blurred
    if mode == "faint_gray":
        return np.clip(146.0 + (a / 255.0) * (244.0 - 146.0), 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown crush mode: {mode}")


def load_profile_reader(profile_name: str, threads: int = 4) -> Tuple[LineReader, CTCRescorer | None, Dict[str, Any]]:
    prof = domain.load(profile_name)
    rm = (prof.get("read") or {}).get("models") or {}
    main_rel = rm.get("main") or "models/g4_clean_qat_int8/line_body.onnx"
    main_p = main_rel if os.path.isabs(main_rel) else os.path.join(HERE, main_rel)
    fixes = (prof.get("read") or {}).get("fixes") or []
    lr = LineReader(main_p, threads=threads, fix=fixes)

    resc_rel = rm.get("rescore")
    rescorer = None
    if resc_rel:
        resc_p = resc_rel if os.path.isabs(resc_rel) else os.path.join(HERE, resc_rel)
        if os.path.isfile(resc_p):
            rdir = os.path.dirname(resc_p)
            rescorer = CTCRescorer(
                resc_p,
                os.path.join(rdir, "chars.txt"),
                lr.chars,
                threads=max(1, min(threads, 2)),
                alpha=float(rm.get("rescore_alpha", 0.10)),
            )
    return lr, rescorer, prof


def infer_crops(lr: LineReader, rescorer: CTCRescorer | None, crops: List[np.ndarray]) -> List[str]:
    if rescorer is not None:
        txts, _, _, topks = lr.run(crops, return_topk=4)
        txts = rescorer.rescore_lines(txts, topks)
    else:
        txts, _, _ = lr.run(crops)
    return [t.replace(" ", "") for t in txts]


def eval_mixed_page_and_duplex(profile_name: str, prof: Dict[str, Any], fonts: List[Tuple[str, str]], threads: int = 4) -> Dict[str, Any]:
    fp_reg = fonts[0][1]
    fp_bold = next((fp for nm, fp in fonts if "Bold" in nm), fp_reg)

    dpi = 180
    W, H = int(round(8.27 * dpi)), int(round(11.69 * dpi))
    im = Image.new("RGB", (W, H), (252, 252, 250))
    d = ImageDraw.Draw(im)
    pt_to_px = lambda pt: max(5, int(round(pt * dpi / 72.0)))

    d.text((int(0.08 * W), int(0.05 * H)), "内部監査証憑照合・稟議決裁確認書 (2026年度 第3四半期)", font=ImageFont.truetype(fp_bold, pt_to_px(14)), fill=(20, 20, 20))
    y = int(0.11 * H)
    for nl in (
        "起案部署: 財務経理本部 監査統制室 / 決裁番号: RNG-2026-0418",
        "取引先名: 株式会社あおば監査テック / 請求金額: ¥1,280,500",
        "監査結論: 購買棚卸資産および特権IDログの突合手続は有効と認める。",
    ):
        d.text((int(0.08 * W), y), nl, font=ImageFont.truetype(fp_reg, pt_to_px(10.5)), fill=(25, 25, 25))
        y += int(0.035 * H)

    bands = [
        ("7.0pt", 7.0, ["※注1: ⑩外部証憑の受領印と特別稟議の重要度閾値管理を突合済", "※注2: 夜間バッチ監視とバックアップ処理ペース手順(LOG-2026-O019)"]),
        ("5.5pt", 5.5, ["※細則A: 減価償却費および購買棚卸資産の監査証跡アーカイブ保全", "※細則B: 標準OSパッチ適用・キャッシュ領域チェック(INV-2026-0089)"]),
        ("4.5pt", 4.5, ["※欄外1: 瑕疵担保責任および齟齬解消の稟議決裁欄(¥45,678,900)", "※欄外2: 代理店リベート計算とオプション契約パック(B8-S5-1080)"]),
        ("3.8pt", 3.8, ["※極小1: ⑯監査ログID:REQ-0108-I1l0 特権ID操作証跡アーカイブ改修", "※極小2: セキュリティポリシー準拠とパスワード棚卸確認スタンプ"]),
    ]
    y = int(0.55 * H)
    for _, pt, blines in bands:
        px = pt_to_px(pt)
        for bl in blines:
            d.text((int(0.08 * W), y), bl, font=ImageFont.truetype(fp_reg, px), fill=(35, 35, 35))
            y += max(px + 6, int(px * 1.65))
        y += int(0.015 * H)
    bgr = cv2.cvtColor(np.asarray(im, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    rm = (prof.get("read") or {}).get("models") or {}
    det_rel = (prof.get("detect") or {}).get("model") or "models/d4_clean/det.onnx"
    chk_rel = (prof.get("check") or {}).get("model") or "models/c2_clean/check.onnx"
    sec_rel = rm.get("second") if prof.get("name") in ("commercial", "_comm_crush_v3") else None
    op = OcrPlus(
        rm.get("main") or "models/g4_clean_qat_int8/line_body.onnx",
        det_rel,
        chk_rel,
        threads=threads,
        second=sec_rel,
        second_skip=0.72 if sec_rel else None,
        profile=profile_name,
    )
    out = op(bgr)
    txts = [o["text"].replace(" ", "") for o in out]

    per_band: Dict[str, Any] = {}
    all_sims: List[float] = []
    det_hit = 0
    det_tot = 0
    for lbl, pt, blines in bands:
        sims = [max((edit_sim(ot, g.replace(" ", "")) for ot in txts), default=0.0) for g in blines]
        bhit = sum(1 for s in sims if s >= 0.50)
        det_hit += bhit
        det_tot += len(blines)
        all_sims.extend(sims)
        per_band[lbl] = {
            "det_hit": bhit,
            "det_total": len(blines),
            "char_acc": round(100.0 * float(np.mean(sims)), 2),
        }

    # True bimodal duplex bleed-through non-regression check (diffuse back-side scatter od ~ 0.12..0.24)
    im_f = Image.new("L", (W, H), 250)
    df = ImageDraw.Draw(im_f)
    for i in range(8):
        df.text((120, 140 + i * 80), f"表面監査証憑明細 第{i + 1}号 承認金額 ¥1,280,000 特別稟議決裁", font=ImageFont.truetype(fp_bold, 32), fill=15)
    im_b = Image.new("L", (W, H), 250)
    db = ImageDraw.Draw(im_b)
    for i in range(8):
        db.text((140, 880 + i * 95), f"裏面透けゴースト文字列 裏写り確認テスト行 第{i + 1}項 監査調書記録", font=ImageFont.truetype(fp_bold, 34), fill=185)
    back_mirror = np.fliplr(cv2.GaussianBlur(np.asarray(im_b, dtype=np.float32), (0, 0), 2.5))
    duplex = np.clip(np.asarray(im_f, dtype=np.float32) - (250.0 - back_mirror), 0, 255).astype(np.uint8)
    duplex_pp = preprocess_page_gray(duplex)
    ghost_before = int((duplex[860:1700] < 222).sum())
    ghost_after = int((duplex_pp[860:1700] < 222).sum())
    supp_pct = round(100.0 * (1.0 - ghost_after / max(ghost_before, 1)), 2)

    return {
        "footnote_det_hit": det_hit,
        "footnote_det_total": det_tot,
        "footnote_char_acc": round(100.0 * float(np.mean(all_sims)), 2),
        "duplex_ghost_suppression_pct": supp_pct,
        "bands": per_band,
    }


def evaluate_profile(profile_name: str, font_dir: str, threads: int = 4) -> Dict[str, Any]:
    t0 = time.time()
    fonts = resolve_eval_fonts(font_dir)
    lr, rescorer, prof = load_profile_reader(profile_name, threads=threads)
    rule_zero_ok = len(lr.fixes) == 0

    # 1. Small clean curve (7, 8, 9, 10, 12 px)
    small_sizes = (7, 8, 9, 10, 12)
    small_by_size: Dict[str, Any] = {}
    small_all_sims: List[float] = []
    for fs in small_sizes:
        crops, gts = [], []
        for s in SMALL_CLEAN_LINES:
            for _, fp in fonts:
                raw = render_raw_line(s, fs, fp)
                crops.append(_finish(_polar(raw, "color")))
                gts.append(s.replace(" ", ""))
        preds = infer_crops(lr, rescorer, crops)
        sims = [edit_sim(p, g) for p, g in zip(preds, gts)]
        exacts = [float(p == g) for p, g in zip(preds, gts)]
        small_all_sims.extend(sims)
        small_by_size[f"{fs}px"] = {
            "char_acc": round(100.0 * float(np.mean(sims)), 2),
            "exact_acc": round(100.0 * float(np.mean(exacts)), 2),
        }

    # 2. Crushed modes (11px & 13px across 4 degradations)
    crush_modes = ("ink_bleed", "fax_bilevel", "jpeg_defocus", "faint_gray")
    crush_by_mode: Dict[str, Any] = {}
    hard_crush_sims: List[float] = []
    for mode in crush_modes:
        crops, gts = [], []
        for fs in (11, 13):
            for s in CRUSH_TEST_LINES:
                for _, fp in fonts:
                    raw = render_raw_line(s, fs, fp)
                    deg = apply_crush(raw, mode)
                    crops.append(_finish(_polar(deg, "color")))
                    gts.append(s.replace(" ", ""))
        preds = infer_crops(lr, rescorer, crops)
        sims = [edit_sim(p, g) for p, g in zip(preds, gts)]
        exacts = [float(p == g) for p, g in zip(preds, gts)]
        if mode in ("ink_bleed", "fax_bilevel", "jpeg_defocus"):
            hard_crush_sims.extend(sims)
        crush_by_mode[mode] = {
            "char_acc": round(100.0 * float(np.mean(sims)), 2),
            "exact_acc": round(100.0 * float(np.mean(exacts)), 2),
        }

    # 3. Circled numbers (①..⑳) & dense audit kanji under clean/bleed/fax at 12px & 18px
    circ_crops, circ_gts, circ_targets = [], [], []
    for fs in (12, 18):
        for mode in ("clean_aa", "ink_bleed", "fax_bilevel"):
            for s, c_tup in CIRCLED_AUDIT_LINES:
                for _, fp in fonts[:3]:
                    raw = render_raw_line(s, fs, fp)
                    deg = apply_crush(raw, mode)
                    circ_crops.append(_finish(_polar(deg, "color")))
                    circ_gts.append(s.replace(" ", ""))
                    circ_targets.append(c_tup)
    circ_preds = infer_crops(lr, rescorer, circ_crops)
    circ_sims = [edit_sim(p, g) for p, g in zip(circ_preds, circ_gts)]
    c_hit = 0
    c_tot = 0
    for pred, c_tup in zip(circ_preds, circ_targets):
        for ch in c_tup:
            c_tot += 1
            if ch in pred:
                c_hit += 1

    # 4. Mixed-scale A4 page E2E + duplex bleed-through regression check
    page_e2e = eval_mixed_page_and_duplex(profile_name, prof, fonts, threads=threads)

    composite = round(
        0.30 * (100.0 * float(np.mean(small_all_sims)))
        + 0.40 * (100.0 * float(np.mean(hard_crush_sims)))
        + 0.20 * (100.0 * c_hit / max(c_tot, 1))
        + 0.10 * page_e2e["footnote_char_acc"],
        2,
    )

    return {
        "profile": profile_name,
        "rule_zero_ok": rule_zero_ok,
        "vocab_size": len(lr.chars),
        "fonts_used": [nm for nm, _ in fonts],
        "elapsed_sec": round(time.time() - t0, 2),
        "small_clean_char_acc": round(100.0 * float(np.mean(small_all_sims)), 2),
        "small_by_size": small_by_size,
        "hard_crush_char_acc": round(100.0 * float(np.mean(hard_crush_sims)), 2),
        "crush_by_mode": crush_by_mode,
        "circled_line_char_acc": round(100.0 * float(np.mean(circ_sims)), 2),
        "circled_glyph_recall_pct": round(100.0 * c_hit / max(c_tot, 1), 2),
        "circled_glyph_hit": c_hit,
        "circled_glyph_total": c_tot,
        "mixed_page_e2e": page_e2e,
        "composite_score": composite,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate small (7-12px) & crushed character legibility.")
    ap.add_argument("--profile", default="commercial", help="OCR profile name or JSON path")
    ap.add_argument("--font-dir", default=os.environ.get("FONT_DIR", ""), help="Directory containing open fonts")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    res = evaluate_profile(args.profile, args.font_dir, threads=args.threads)
    print(
        f"[SmallCrush:{res['profile']}] Composite={res['composite_score']:.2f}% | "
        f"Small(7-12px)={res['small_clean_char_acc']:.2f}% | "
        f"HardCrush={res['hard_crush_char_acc']:.2f}% | "
        f"Circled(①-⑳)={res['circled_glyph_recall_pct']:.2f}% ({res['circled_glyph_hit']}/{res['circled_glyph_total']}) | "
        f"PageFootnote={res['mixed_page_e2e']['footnote_det_hit']}/{res['mixed_page_e2e']['footnote_det_total']} "
        f"({res['mixed_page_e2e']['footnote_char_acc']:.1f}%) | "
        f"DuplexSupp={res['mixed_page_e2e']['duplex_ghost_suppression_pct']:.1f}% | "
        f"RuleZero={res['rule_zero_ok']} ({res['elapsed_sec']:.1f}s)",
        flush=True,
    )
    for k, v in res["small_by_size"].items():
        print(f"  - small {k:4s}     : char={v['char_acc']:5.2f}%  exact={v['exact_acc']:5.2f}%", flush=True)
    for k, v in res["crush_by_mode"].items():
        print(f"  - crush {k:12s}: char={v['char_acc']:5.2f}%  exact={v['exact_acc']:5.2f}%", flush=True)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
