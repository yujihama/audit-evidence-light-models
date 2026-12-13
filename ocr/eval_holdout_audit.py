"""Independent Zero-Leakage Audit OCR Holdout Evaluation Suite (eval_holdout_audit.py).

Evaluates 6 targeted audit-evidence recognition capabilities on a fixed, independent seed
(seed=20261299) using phrasing and visual layouts strictly disjoint from both
`bench_multi_pattern_forms.py` and training templates:
  1. `audit_oov`      : Audit/J-SOX/forensic JIS-2 & circled numbers (稟, 憑, 齟齬, 毀損, 改竄, 瑕疵, 閾値, 乖離, ①..⑫)
  2. `radical_dense`  : Stroke-dense radical pairs under small-pt/JPEG (績/続/統, 額/類, 日/目, ロ/口)
  3. `labial_small`   : Small-point (11..15px) voiced vs semi-voiced kana (ベ/ペ, バ/パ, ビ/ピ, ブ/プ, ボ/ポ, へ/ヘ)
  4. `skew_seal_long` : Multi-clause lines with residual tilt shear (~2.0 deg) + red approval seal bleed
  5. `faint_cjk_ascii`: Low-contrast / 180-restored CJK-adjacent thin uppercase ASCII (程AI, 外部IF, 全社IT, 特権ID)
  6. `border_neg_no_i`: Table-cell left/right vertical border rules next to vertical-stroke kanji (旧, 日, 内, ()

Zero post-OCR string replacement rules (`read.fixes == []`) are enforced.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
REL_DIR = os.path.abspath(os.path.join(HERE, "..", "rel"))
if os.path.isdir(REL_DIR) and REL_DIR not in sys.path:
    sys.path.insert(0, REL_DIR)


HOLDOUT_CASES: Dict[str, List[str]] = {
    "audit_oov": [
        "①購買稟議および納品証憑の原本照合",
        "②緊急稟議における承認閾値の妥当性",
        "③在庫帳簿と実地数量の齟齬調査",
        "④保管媒体の毀損および契約瑕疵の確認",
        "⑤操作履歴の改竄防止と予実乖離の検証",
        "⑩外部証憑の受領印と特別稟議の突合",
        "⑫監査証憑台帳における重要度閾値管理",
        "規約に謳う証跡保全と数値捏造の牽制",
    ],
    "radical_dense": [
        "当期導入実績と保守継続手続の系統一覧",
        "年間契約総額および資産分類別の差額集計",
        "検収完了日と重点監査項目の照合結果",
        "重大欠陥ゼロと振込口座の窓口確認",
        "前四半期実績に基づく内部統制手続の継続",
        "見積金額・請求総額・関連書類の三点照合",
        "提出期日までに全管理項目の点検を完了",
        "エラー件数ゼロおよび専用ログ口座の閉鎖",
    ],
    "labial_small": [
        "月次基準ベースでのパラメータ変更検証",
        "処理ペースの監視とバックアップ運用手順",
        "外部ベンダ評価とペナルティ条項の確認",
        "本番環境への移行ですべて有効と判定",
        "販売リベート計算とリピート率の集計表",
        "証跡アーカイブ基盤とパイプライン監視",
        "管理ボードのボタン配置とポータル権限",
        "グローバル拠点のパスワードポリシー点検",
    ],
    "skew_seal_long": [
        "議題:基幹IT基盤更改・会計IF接続および特権ID監査ログ保全",
        "対象:社内AI審査連携・購買ID棚卸および拠点IF疎通テスト",
        "方針:共通IT資産台帳・外部API認証および監査証憑長期保管",
        "範囲:クラウドIF移行・全社ID統合および変更管理チケット照合",
        "結論:情報系IT統制・自動AI照合および夜間バッチ監視は有効",
        "摘要:取引先EDI連携・特権ID審査および原本稟議アーカイブ済",
    ],
    "faint_cjk_ascii": [
        "業務規程AIアシスタント月額保守料",
        "会計連携IFアダプタおよび全社IT統制",
        "特権ID棚卸ツールと社内AIナレッジ基盤",
        "製造ラインIF監視・標準OSパッチ適用",
        "グループ共通ID基盤および審査AIオプション",
        "物流拠点EDI接続・外部APIゲートウェイ利用",
    ],
    "border_neg_no_i": [
        "旧版マスタ設定の廃止および移行完了",
        "有効(不備なし)",
        "適合(指摘事項なし)",
        "日次バッチ処理の正常終了確認",
        "内部監査部門による独立評価済",
        "同日中に全件の承認手配を完了",
        "(全32列A~AF列)",
        "旧世代端末のリース返却および消去証明",
    ],
}


def _norm(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", s) if not c.isspace())


def _pick_supported_fonts(font_dir: str) -> List[str]:
    import free_fonts

    jp, _, _ = free_fonts.listing(font_dir)
    preferred = [
        p
        for p, _ in jp
        if any(
            k in os.path.basename(p)
            for k in ("NotoSansJP", "BIZUDGothic", "BIZUDPGothic", "NotoSerifJP", "BIZUDMincho", "IBMPlexSansJP", "MPLUS1p", "ZenKaku")
        )
    ]
    found = preferred or [p for p, _ in jp]
    if found:
        return found
    for d in [font_dir, "/usr/share/fonts/opentype/noto", "/usr/share/fonts/truetype/noto"]:
        if d and os.path.isdir(d):
            cands = sorted(
                os.path.join(d, f)
                for f in os.listdir(d)
                if f.lower().endswith((".ttf", ".otf", ".ttc")) and ("cjk" in f.lower() or "jp" in f.lower() or "noto" in f.lower())
            )
            if cands:
                return cands
    return []


def _font_has_all(ft: ImageFont.FreeTypeFont, text: str) -> bool:
    nd = bytes(ft.getmask("\ufffe"))
    for ch in text:
        if ch.isspace():
            continue
        m = ft.getmask(ch)
        if bytes(m) == nd or m.getbbox() is None:
            return False
    return True


def _render_holdout_crop(rng: np.random.Generator, cat: str, text: str, font_paths: List[str]) -> np.ndarray:
    if cat == "labial_small":
        fs = int(rng.integers(12, 16))
    elif cat == "faint_cjk_ascii":
        fs = int(rng.integers(13, 18))
    elif cat == "skew_seal_long":
        fs = int(rng.integers(15, 19))
    else:
        fs = int(rng.integers(14, 21))

    # Pick a font guaranteed to support every glyph in `text`
    order = rng.permutation(len(font_paths))
    fo = None
    for idx in order:
        cand = ImageFont.truetype(font_paths[int(idx)], fs)
        if _font_has_all(cand, text):
            fo = cand
            break
    if fo is None:
        fo = ImageFont.truetype(font_paths[0], fs)

    bg = int(rng.integers(242, 255))
    fg = int(rng.integers(75, 118)) if cat == "faint_cjk_ascii" else int(rng.integers(16, 56))
    pad_x = int(rng.integers(6, 12))
    pad_y = max(3, int(round(fs * 0.26)))
    w_est = max(96, int(fo.getlength(text)) + 2 * pad_x + 16)
    h_est = max(28, int(fs * 1.85) + 2 * pad_y)

    im_rgb = Image.new("RGB", (w_est, h_est), (bg, bg, bg))
    dr = ImageDraw.Draw(im_rgb)
    dr.text((pad_x, pad_y), text, fill=(fg, fg, fg), font=fo)

    if cat == "skew_seal_long":
        # Overlay realistic red approval stamp ring at right quarter + residual 1.8..2.3 deg tilt
        ov = Image.new("RGBA", im_rgb.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        r = max(14, int(h_est * 0.62))
        cx = w_est - pad_x - r - int(rng.integers(2, 14))
        cy = h_est // 2 + int(rng.integers(-3, 4))
        od.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(208, 40, 32, 195), width=2)
        od.line([cx - r + 3, cy, cx + r - 3, cy], fill=(208, 40, 32, 175), width=1)
        im_rgb = Image.alpha_composite(im_rgb.convert("RGBA"), ov).convert("RGB")
        angle = float(rng.choice([-2.1, -1.8, 1.8, 2.1]))
        im_rgb = im_rgb.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(bg, bg, bg))

    bgr = cv2.cvtColor(np.asarray(im_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    from ocr_pipe import ocr_to_gray

    gray = ocr_to_gray(bgr, "color")
    mask = gray < (bg - 8)
    if mask.any():
        ys, xs = np.where(mask)
        y0 = max(0, int(ys.min()) - 3)
        y1 = min(gray.shape[0], int(ys.max()) + 4)
        x0 = max(0, int(xs.min()) - 5)
        x1 = min(gray.shape[1], int(xs.max()) + 6)
        gray = gray[y0:y1, x0:x1]

    nw = max(24, min(640, int(round(gray.shape[1] * (32.0 / max(gray.shape[0], 1))))))
    crop32 = cv2.resize(gray, (nw, 32), interpolation=cv2.INTER_CUBIC)

    if cat == "border_neg_no_i":
        bw = int(rng.integers(1, 3))
        gv = int(rng.integers(115, 195))
        crop32[:, :bw] = np.minimum(crop32[:, :bw], gv)
        if rng.random() < 0.6:
            crop32[:, -bw:] = np.minimum(crop32[:, -bw:], gv)
    elif cat == "faint_cjk_ascii":
        # Faint horizontal grid lines + mild JPEG recompression
        crop32[0, :] = np.minimum(crop32[0, :], 212)
        crop32[-1, :] = np.minimum(crop32[-1, :], 212)

    if cat in ("radical_dense", "skew_seal_long", "faint_cjk_ascii"):
        ok_j, enc = cv2.imencode(".jpg", crop32, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok_j:
            crop32 = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    return crop32


def evaluate_holdout(
    profile: str = "commercial",
    font_dir: str | None = None,
    threads: int = 4,
    seed: int = 20261299,
) -> Dict[str, object]:
    import domain
    from checks import CTCRescorer
    from ocr_pipe import LineReader

    fdir = os.path.abspath(font_dir or os.environ.get("FONT_DIR") or os.path.join(HERE, "..", "data", "fonts_free"))
    font_paths = _pick_supported_fonts(fdir)

    prof = domain.load(profile)
    fixes = prof.get("read", {}).get("fixes", [])
    if fixes != []:
        raise RuntimeError(f"Rule-zero violation in profile {profile!r}: read.fixes={fixes!r}")

    rm = prof["read"]["models"]
    main_onnx = os.path.join(HERE, rm["main"]) if not os.path.isabs(rm["main"]) else rm["main"]
    reader = LineReader(main_onnx, threads=threads, fix=False)

    rescorer = None
    if rm.get("rescore"):
        r_onnx = os.path.join(HERE, rm["rescore"]) if not os.path.isabs(rm["rescore"]) else rm["rescore"]
        r_chars = os.path.join(os.path.dirname(r_onnx), "chars.txt")
        rescorer = CTCRescorer(
            r_onnx,
            r_chars,
            reader.chars,
            threads=max(1, min(threads, 4)),
            alpha=float(rm.get("rescore_alpha", 0.10)),
        )

    rng = np.random.default_rng(seed)
    all_items: List[Tuple[str, str, np.ndarray]] = []
    for cat, texts in HOLDOUT_CASES.items():
        for txt in texts:
            all_items.append((cat, txt, _render_holdout_crop(rng, cat, txt, font_paths)))

    crops = [it[2] for it in all_items]
    t0 = time.time()
    if rescorer is not None:
        preds, confs, _, topks = reader.run(crops, return_topk=4)
        preds = rescorer.rescore_lines(preds, topks)
    else:
        preds, confs, _ = reader.run(crops, return_topk=0)
    elapsed_ms = (time.time() - t0) * 1000.0

    cat_stats: Dict[str, Dict[str, object]] = {}
    total_hit = 0
    for (cat, gt, _), pred, cf in zip(all_items, preds, confs):
        st = cat_stats.setdefault(cat, {"hit": 0, "total": 0, "misses": []})
        st["total"] = int(st["total"]) + 1
        ok = _norm(pred) == _norm(gt)
        if cat == "border_neg_no_i":
            ok = ok and ("I" not in pred)
        if ok:
            st["hit"] = int(st["hit"]) + 1
            total_hit += 1
        else:
            misses = st["misses"]
            assert isinstance(misses, list)
            misses.append({"gt": gt, "pred": pred, "conf": round(float(cf), 3)})

    for st in cat_stats.values():
        st["acc"] = round(100.0 * int(st["hit"]) / max(int(st["total"]), 1), 2)

    total_n = len(all_items)
    return {
        "profile": profile,
        "vocab_size": len(reader.chars),
        "has_ringi_shohyo": ("稟" in reader.chars and "憑" in reader.chars),
        "rule_zero_ok": True,
        "total_hit": total_hit,
        "total_cases": total_n,
        "overall_acc": round(100.0 * total_hit / max(total_n, 1), 2),
        "elapsed_ms": round(elapsed_ms, 1),
        "ms_per_line": round(elapsed_ms / max(total_n, 1), 2),
        "categories": cat_stats,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run independent zero-leakage audit holdout OCR evaluation.")
    ap.add_argument("--profile", default="commercial")
    ap.add_argument("--font-dir", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    res = evaluate_holdout(profile=args.profile, font_dir=args.font_dir, threads=args.threads)
    print(
        f"[Holdout:{res['profile']}] Overall: {res['total_hit']}/{res['total_cases']} "
        f"({res['overall_acc']:.1f}%) | vocab={res['vocab_size']} | ringi/shohyo={res['has_ringi_shohyo']} "
        f"| {res['ms_per_line']:.2f} ms/line"
    )
    for cat, st in res["categories"].items():
        print(f"  - {cat:16s}: {st['hit']:2d}/{st['total']:2d} ({st['acc']:5.1f}%)")
        for m in st["misses"][:3]:
            print(f"      GT={m['gt']!r} -> PRED={m['pred']!r} (conf={m['conf']})")

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
