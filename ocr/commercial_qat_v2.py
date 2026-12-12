"""100% commercial-clean Joint QDQ QAT v2 + Audit Vocabulary Expansion (clean_v3) + Rescorer Sync.

Designed for Google Colab L4 / A100 GPU execution (with a <45s `--smoke` mode for CI verification):
  1. Vocabulary Expansion (`clean_v3`, 3,426 -> 3,459 chars):
     - Preserves existing character indices 1..3,425 and blank (0) bit-for-bit from `models/g4_clean`
       (folding `models/g4_clean_qat_int8/line_head_delta.json` at t=0 so PR #18 subspace gains carry over).
     - Inserts 33 open-font-verified audit/J-SOX/forensic JIS-2 & circled-number glyphs
       (憑, 稟, 閾, ①..⑳, 毀, 瑕, 疵, 竄, 齟, 齬, 忖, 謳, 捏, 乖) before `'□'` using visual prototype
       warm-start embeddings extracted from the FP32 teacher.
  2. End-to-End Selective QDQ QAT (`g4_clean_qat_int8`):
     - Freezes early spatial stem Conv layers & blank gate (`tau`), unfreezing late Conv + 7-layer dilated
       temporal `T1d` context blocks + `emb` + split `(W_old, W_new, W_other)` CTC head under exact
       ORT-aligned per-channel INT8 weight + per-tensor UINT8 activation FakeQuant.
     - Optimizes a hybrid objective:
         L = KL_teacher_old + 1.0 * MSE_feat + 0.15 * L_oov_quiet + 0.65 * CTC_hard_real_labels
       combining real detector crops (`ocr/demo_samples/*.jpg` + optional `prep_clean.pkl`) with
       6 glyph-verified synthetic hard regimes (`audit_oov`, `radical_dense`, `labial_small`,
       `skew_seal_long`, `faint_cjk_ascii`, `border_neg_no_i`).
  3. Vocabulary-Synced `CharContextTransformer` (`rescore_clean`) Warm-Start Fine-Tuning:
     - Dequantizes `models/rescore_clean/rescore.onnx`, expands `emb` & `head` to `clean_v3` while
       remapping `[MASK]` and `'□'` cleanly, fine-tunes on audit/radical/labial MLM corruption with
       Teacher KL anchoring, and exports dynamic-UINT8 `rescore.onnx` + `chars.txt`.

Zero post-OCR string replacement rules (`read.fixes == []`), zero `wordfreq`, 100% SIL OFL / Apache-2.0 fonts.
"""

from __future__ import annotations

import argparse
import base64
import copy
import glob
import json
import os
import shutil
import sys
import tempfile
import time
import unicodedata
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnx
from onnx import numpy_helper as nh
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
REL_DIR = os.path.abspath(os.path.join(HERE, "..", "rel"))
if os.path.isdir(REL_DIR) and REL_DIR not in sys.path:
    sys.path.insert(0, REL_DIR)

import commercial_line as CL
import commercial_qat as CQ
import commercial_rescore as CR
import commercial_synth as CS
import distill_net as D
import free_fonts
from ocr_pipe import LineDet, LineReader, crop as pipe_crop, ocr_to_gray, ort_opts

S = CS.S

QAT_V2_CONF_GROUPS = CR._CONF_GROUPS + [
    list("績続統締編線"),
    list("額類題頭頼"),
    list("日目白自百"),
    list("ロ口"),
    list("ビピヒ"),
    list("ブプフ"),
    list("ベペヘへべぺ"),
    list("ボポホ"),
    list("バパハばぱは"),
    list("カ力ヵ"),
    list("配記起"),
    list("末未本"),
    list("※*"),
    list("I1lT丁"),
    list("憑愚港透"),
    list("稟禀示"),
    list("閾関閉開"),
    list("齟岨組"),
    list("齬語吾"),
    list("毀段設"),
    list("竄算纂"),
]
QAT_V2_CONF_MAP: Dict[str, List[str]] = {}
for _g in QAT_V2_CONF_GROUPS:
    for _c in _g:
        bucket = QAT_V2_CONF_MAP.setdefault(_c, [])
        for _o in _g:
            if _o != _c and _o not in bucket:
                bucket.append(_o)

_PIL_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
_GLYPH_SUPPORT_CACHE: Dict[Tuple[str, str], bool] = {}


def _get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    fo = _PIL_FONT_CACHE.get(key)
    if fo is None:
        fo = ImageFont.truetype(path, size)
        _PIL_FONT_CACHE[key] = fo
    return fo


def _font_supports_char(path: str, ch: str) -> bool:
    if ch.isspace():
        return True
    key = (path, ch)
    cached = _GLYPH_SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached
    fo = _get_font(path, 20)
    nd = bytes(fo.getmask("\ufffe"))
    m = fo.getmask(ch)
    ok = bytes(m) != nd and m.getbbox() is not None
    _GLYPH_SUPPORT_CACHE[key] = ok
    return ok


def _font_supports_text(path: str, text: str) -> bool:
    return all(_font_supports_char(path, c) for c in text if not c.isspace())


def _load_teacher_head_with_delta(teacher_dir: str, delta_hint_dir: str = "models/g4_clean_qat_int8") -> Tuple[np.ndarray, np.ndarray, float]:
    h = np.load(os.path.join(teacher_dir, "line_head.npz"))
    W = h["W"].astype(np.float32, copy=True)
    b = h["b"].astype(np.float32, copy=True)
    tau = float(h["tau"])

    cand_deltas = [
        os.path.join(teacher_dir, "line_head_delta.json"),
        os.path.join(HERE, delta_hint_dir, "line_head_delta.json"),
    ]
    folded = False
    for dp in cand_deltas:
        if os.path.isfile(dp):
            d_obj = json.load(open(dp, encoding="utf-8"))
            rows_d = d_obj.get("rows") or []
            if rows_d and int(d_obj.get("dim", 0)) == W.shape[1]:
                sc_d = np.asarray(d_obj["scales"], dtype=np.float32)[:, None]
                q_d = np.frombuffer(base64.b64decode(d_obj["q_dW_b64"]), dtype=np.int8).reshape(len(rows_d), W.shape[1])
                W[rows_d] += q_d.astype(np.float32) * sc_d
                b[rows_d] += np.asarray(d_obj["db"], dtype=np.float32)
                print(f"[Init] Folded {len(rows_d)}-row subspace delta from {dp} into initial head.", flush=True)
                folded = True
            break
    if not folded:
        hint_npz = os.path.join(HERE, delta_hint_dir, "line_head.npz")
        if os.path.isfile(hint_npz):
            hh = np.load(hint_npz)
            Wh, bh = hh["W"].astype(np.float32), hh["b"].astype(np.float32)
            if Wh.shape[1] == W.shape[1] and Wh.shape[0] >= W.shape[0]:
                n_core = W.shape[0] - 1
                W[:n_core] = Wh[:n_core]
                b[:n_core] = bh[:n_core]
                W[-1] = Wh[-1]
                b[-1] = bh[-1]
                print(f"[Init] Loaded folded {n_core}-row teacher head from {hint_npz}.", flush=True)
    return W, b, tau


def _harvest_demo_detector_crops(det_onnx: str, max_crops: int = 420) -> List[Tuple[np.ndarray, str]]:
    """Extract authentic detector line crops from ocr/demo_samples/*.jpg (100% repo-local, zero external download)."""
    sample_paths = sorted(glob.glob(os.path.join(HERE, "demo_samples", "*.jpg")))
    if not sample_paths or not os.path.isfile(det_onnx):
        return []
    det = LineDet(det_onnx, threads=2)
    crops: List[Tuple[np.ndarray, str]] = []
    for sp in sample_paths:
        bgr = cv2.imread(sp, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        g = ocr_to_gray(bgr, "color")
        qs = det(g, up=1.0)
        for q in qs:
            c = pipe_crop(g, q, "color", True)
            if c is not None and c.shape[0] == 32 and 20 <= c.shape[1] <= 768:
                crops.append((c, ""))
                if len(crops) >= max_crops:
                    return crops
    return crops


def _render_regime_crop(
    rng: np.random.Generator,
    regime: str,
    c2i: Dict[str, int],
    jp_font_paths: List[str],
    gothic_paths: List[str],
) -> Tuple[np.ndarray, str, List[int]]:
    """Render a glyph-verified [32, W] line crop for one of the 6 target QAT v2 training regimes."""
    use_bold_stroke = False
    if regime == "audit_oov":
        txt = CS.audit_oov_vocab_clean(rng, max_chars=30)
        if rng.random() < 0.40:
            fs = int(rng.integers(22, 32))
            use_bold_stroke = True
        else:
            fs = int(rng.integers(13, 22))
        pool = gothic_paths if rng.random() < 0.72 else jp_font_paths
    elif regime == "radical_dense":
        txt = CS.radical_confusion_clean(rng, max_chars=32)
        fs = int(rng.integers(11, 21))
        use_bold_stroke = rng.random() < 0.25
        pool = gothic_paths if rng.random() < 0.72 else jp_font_paths
    elif regime == "labial_small":
        txt = CS.labial_contrast_clean(rng, max_chars=30)
        fs = int(rng.integers(11, 18))
        pool = gothic_paths if rng.random() < 0.80 else jp_font_paths
    elif regime == "skew_seal_long":
        p1 = CS.thin_i_compound_clean(rng, max_chars=18)
        p2 = CS.radical_confusion_clean(rng, max_chars=18)
        p3 = CS.labial_contrast_clean(rng, max_chars=14) if rng.random() < 0.5 else CS.audit_oov_vocab_clean(rng, max_chars=14)
        pre = str(rng.choice(["件名:", "項目:", "摘要:", "議題:", "対象:", "範囲:", "方針:"]))
        sep2 = str(rng.choice(["および", "・", "と"]))
        txt = f"{pre}{p1}・{p2}{sep2}{p3}"[:42]
        fs = int(rng.integers(15, 22))
        use_bold_stroke = rng.random() < 0.48
        pool = gothic_paths
    elif regime == "faint_cjk_ascii":
        txt = CS.thin_i_compound_clean(rng, max_chars=34)
        fs = int(rng.integers(13, 21))
        use_bold_stroke = rng.random() < 0.45
        pool = gothic_paths
    else:  # border_neg_no_i
        starters = [
            "旧OS環境の設定確認", "旧システム資産の移行", "日次ジョブ完了報告", "内部統制の有効性評価",
            "有効(不備なし)", "適合(検出なし)", "完了(差異ゼロ)", "承認(条件なし)",
            "(全16列A~P列)", "(全24列A~X列)", "(全36列A~AJ列)", "同日中の検収手配",
        ]
        txt = str(rng.choice(starters)).replace("I", "").replace("l", "")[:26]
        fs = int(rng.integers(12, 20))
        pool = gothic_paths if rng.random() < 0.75 else jp_font_paths

    s_norm = unicodedata.normalize("NFKC", txt).replace(" ", "")
    clean = "".join(c for c in s_norm if c in c2i)
    if len(clean) < 2:
        clean = "監査証憑"
    tids = [c2i[c] for c in clean]

    # Pick a font verified to contain every character in `clean` (zero .notdef tofu poisoning)
    chosen_path = None
    for idx in rng.permutation(len(pool)):
        cand_p = pool[int(idx)]
        if _font_supports_text(cand_p, clean):
            chosen_path = cand_p
            break
    if chosen_path is None:
        for cand_p in jp_font_paths:
            if _font_supports_text(cand_p, clean):
                chosen_path = cand_p
                break
    chosen_path = chosen_path or jp_font_paths[0]
    fo = _get_font(chosen_path, fs)

    bg = int(rng.integers(226, 246)) if (regime == "radical_dense" and rng.random() < 0.50) else int(rng.integers(238, 256))
    fg = int(rng.integers(72, 124)) if regime == "faint_cjk_ascii" else int(rng.integers(14, 62))
    pad_x = int(rng.integers(4, 11))
    pad_y = max(2, int(round(fs * rng.uniform(0.18, 0.34))))
    w_est = max(72, int(fo.getlength(clean)) + 2 * pad_x + 18)
    h_est = max(26, int(fs * 1.9) + 2 * pad_y)

    im_rgb = Image.new("RGB", (w_est, h_est), (bg, bg, bg))
    dr = ImageDraw.Draw(im_rgb)
    dr.text((pad_x, pad_y), clean, fill=(fg, fg, fg), font=fo, stroke_width=(1 if use_bold_stroke and fs >= 17 else 0), stroke_fill=(fg, fg, fg))

    if regime == "skew_seal_long" or (regime in ("audit_oov", "radical_dense", "faint_cjk_ascii") and rng.random() < 0.45):
        if rng.random() < (0.88 if regime == "skew_seal_long" else (0.20 if regime == "faint_cjk_ascii" else 0.32)):
            ov = Image.new("RGBA", im_rgb.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            r = max(12, int(h_est * rng.uniform(0.50, 0.78)))
            cx = int(rng.integers(max(r + 4, (w_est * 3) // 5), max(r + 5, w_est - 4)))
            cy = h_est // 2 + int(rng.integers(-5, 6))
            alpha = int(rng.integers(145, 220))
            od.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(210, 42, 34, alpha), width=max(2, r // 9))
            od.line([cx - r + 2, cy - r // 3, cx + r - 2, cy - r // 3], fill=(210, 42, 34, alpha - 15), width=1)
            od.line([cx - r + 2, cy + r // 3, cx + r - 2, cy + r // 3], fill=(210, 42, 34, alpha - 15), width=1)
            # Simulate red seal internal glyph strokes overlapping right-end characters (must be ignored by color->gray reader)
            s_fo = _get_font(chosen_path, max(10, int(r * 0.65)))
            od.text((cx - r // 2, cy - r // 2), str(rng.choice(["承認", "審査", "検収", "決裁"])), fill=(212, 44, 36, max(110, alpha - 30)), font=s_fo)
            im_rgb = Image.alpha_composite(im_rgb.convert("RGBA"), ov).convert("RGB")
        ang = float(rng.uniform(-2.4, 2.4))
        if abs(ang) < 0.9 and regime == "skew_seal_long":
            ang = 2.05 if ang >= 0 else -2.05
        im_rgb = im_rgb.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(bg, bg, bg))

    bgr = cv2.cvtColor(np.asarray(im_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    gray = ocr_to_gray(bgr, "color")
    mask = gray < (bg - 8)
    if mask.any():
        ys, xs = np.where(mask)
        y0 = max(0, int(ys.min()) - max(2, pad_y // 2))
        y1 = min(gray.shape[0], int(ys.max()) + max(3, pad_y // 2 + 1))
        x0 = max(0, int(xs.min()) - pad_x)
        x1 = min(gray.shape[1], int(xs.max()) + pad_x + 1)
        gray = gray[y0:y1, x0:x1]

    sx = float(rng.uniform(0.90, 1.06)) if rng.random() < 0.4 else 1.0
    max_w = 720 if regime == "skew_seal_long" else 512
    nw = max(24, min(max_w, int(round(gray.shape[1] * (32.0 / max(gray.shape[0], 1)) * sx))))
    interp = cv2.INTER_CUBIC if rng.random() < 0.78 else cv2.INTER_LINEAR
    crop32 = cv2.resize(gray, (nw, 32), interpolation=interp)

    if regime == "border_neg_no_i" or (regime != "skew_seal_long" and "I" not in clean and rng.random() < 0.18):
        bw = int(rng.integers(1, 4))
        gv = int(rng.integers(105, 215))
        if rng.random() < 0.8:
            crop32[:, :bw] = np.minimum(crop32[:, :bw], gv)
        if rng.random() < 0.65:
            crop32[:, -bw:] = np.minimum(crop32[:, -bw:], gv)

    if (regime == "faint_cjk_ascii" and rng.random() < 0.7) or (regime == "radical_dense" and rng.random() < 0.45):
        gv_h = int(rng.integers(196, 232))
        crop32[0, :] = np.minimum(crop32[0, :], gv_h)
        crop32[-1, :] = np.minimum(crop32[-1, :], gv_h)

    if rng.random() < 0.42:
        ok_j, enc = cv2.imencode(".jpg", crop32, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(72, 94))])
        if ok_j:
            crop32 = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    # Guarantee enough horizontal frames (stride=2) for CTC alignment
    min_w_ctc = max(24, 4 * len(tids) + 8)
    if crop32.shape[1] < min_w_ctc:
        crop32 = cv2.resize(crop32, (min_w_ctc, 32), interpolation=cv2.INTER_CUBIC)

    return crop32, clean, tids


@torch.no_grad()
def _prototype_init_new_classes(
    teacher_net: D.Teacher,
    qat_net: CQ.QATBodyNet,
    new_only_chars: str,
    W_t0: np.ndarray,
    b_t0: np.ndarray,
    bg_crops: List[Tuple[np.ndarray, str]],
    jp_font_paths: List[str],
    dev: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form weighted ridge discriminant initialization on non-negative ReLU embeddings."""
    K = len(new_only_chars)
    E = W_t0.shape[1]

    pos_feats_list: List[np.ndarray] = []
    pos_labels: List[int] = []

    for j, ch in enumerate(new_only_chars):
        supporting = [p for p in jp_font_paths if _font_supports_char(p, ch)] or jp_font_paths[:4]
        crops: List[np.ndarray] = []
        for fp in supporting[:12]:
            for fs in (14, 18, 22):
                fo = _get_font(fp, fs)
                w_c = max(28, int(fo.getlength(ch)) + 16)
                h_c = max(24, int(fs * 1.75) + 8)
                im = Image.new("L", (w_c, h_c), 252)
                ImageDraw.Draw(im).text((8, 4), ch, fill=24, font=fo)
                arr = np.asarray(im, dtype=np.uint8)
                nw = max(24, int(round(arr.shape[1] * (32.0 / arr.shape[0]))))
                crops.append(cv2.resize(arr, (nw, 32), interpolation=cv2.INTER_CUBIC))

        w_pad = max(32, ((max(c.shape[1] for c in crops) + 15) // 16) * 16)
        x = np.ones((len(crops), 1, 32, w_pad), dtype=np.float32)
        for bi, c in enumerate(crops):
            x[bi, 0, :, : c.shape[1]] = c.astype(np.float32) / 255.0

        xt_p = torch.from_numpy(x).to(dev)
        _, zb_b = teacher_net.body(xt_p)
        f_b = qat_net.feat(xt_p)
        for bi, c in enumerate(crops):
            n_t = max(2, min(zb_b.shape[1], (c.shape[1] * zb_b.shape[1] + w_pad - 1) // w_pad))
            peak_t = int(zb_b[bi, :n_t].argmax().item())
            pos_feats_list.append(f_b[bi, :, peak_t].float().cpu().numpy())
            pos_labels.append(j)

    F_pos = np.stack(pos_feats_list, axis=0).astype(np.float64)  # [N_pos, 224]
    pos_lab_arr = np.array(pos_labels, dtype=np.int32)

    # Extract background non-OOV ReLU embeddings from real + synthetic crops
    bg_feats_list: List[np.ndarray] = []
    for i in range(0, min(len(bg_crops), 96), 32):
        x_b, _, ws_b = CL.collate(bg_crops[i : i + 32])
        f_bg_t = qat_net.feat(x_b.to(dev))
        f_np = f_bg_t.float().cpu().numpy()  # [B, 224, T]
        T_len = f_np.shape[2]
        for bi, w_i in enumerate(ws_b.tolist()):
            n_t = min(T_len, (w_i * T_len + x_b.shape[3] - 1) // x_b.shape[3] + 1)
            bg_feats_list.append(f_np[bi, :, :n_t].T)
    F_bg = np.concatenate(bg_feats_list, axis=0).astype(np.float64)
    if F_bg.shape[0] > 3200:
        rng_sub = np.random.default_rng(123)
        F_bg = F_bg[rng_sub.choice(F_bg.shape[0], size=3200, replace=False)]

    F_all = np.concatenate([F_pos, F_bg], axis=0)  # [M, 224]
    z_old_max = (F_all @ W_t0.T.astype(np.float64) + b_t0.astype(np.float64)).max(axis=1)  # [M]

    M = F_all.shape[0]
    N_pos = F_pos.shape[0]
    X = np.concatenate([F_all, np.ones((M, 1), dtype=np.float64)], axis=1)  # [M, 225]
    reg = np.eye(E + 1, dtype=np.float64) * 35.0
    reg[E, E] = 1e-3  # unpenalized bias

    W_new = np.zeros((K, E), dtype=np.float32)
    b_new = np.zeros((K,), dtype=np.float32)

    med_old_norm = float(np.median(np.linalg.norm(W_t0[1:-1], axis=1)))
    z_bg_old_max = z_old_max[N_pos:]  # [N_bg]
    for j in range(K):
        is_pos = np.zeros(M, dtype=bool)
        is_pos[:N_pos] = pos_lab_arr == j
        weights = np.where(is_pos, 6.0, 1.0)
        targets = np.where(is_pos, z_old_max + 2.0, np.minimum(z_old_max - 6.0, -4.0))
        Xw = X * weights[:, None]
        lhs = Xw.T @ X + reg * 4.0
        rhs = Xw.T @ targets
        theta = np.linalg.solve(lhs, rhs)
        w_j = theta[:E]
        wn = float(np.linalg.norm(w_j))
        if wn > med_old_norm:
            w_j = w_j * (med_old_norm / (wn + 1e-8))
        # Calibrate bias so 100% of background frames stay at least 2.5 logits below winning old class
        bg_excess = (F_bg @ w_j) - z_bg_old_max
        b_cal = -float(np.max(bg_excess)) - 2.5
        W_new[j] = w_j.astype(np.float32)
        b_new[j] = np.float32(b_cal)

    return W_new, b_new


def _collate_hard(batch: List[Tuple[np.ndarray, str, List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ws = [it[0].shape[1] for it in batch]
    w_pad = max(32, ((max(ws) + 8 + 15) // 16) * 16)
    x = np.ones((len(batch), 1, 32, w_pad), dtype=np.float32)
    flat_targets: List[int] = []
    t_lens: List[int] = []
    for bi, (im, _, tids) in enumerate(batch):
        x[bi, 0, :, : im.shape[1]] = im.astype(np.float32) / 255.0
        flat_targets.extend(tids)
        t_lens.append(len(tids))
    return (
        torch.from_numpy(x),
        torch.tensor(ws, dtype=torch.long),
        torch.tensor(flat_targets, dtype=torch.long),
        torch.tensor(t_lens, dtype=torch.long),
    )


def train_qat_v2(
    out_int8_dir: str,
    teacher_dir: str = "models/g4_clean",
    det_onnx: str = "models/d4_clean/det.onnx",
    data_root: str = "",
    prep_pkl: str = "",
    steps: int = 6000,
    bs_distill: int = 32,
    bs_hard: int = 32,
    lr_body: float = 3.0e-5,
    lr_head_old: float = 1.2e-4,
    lr_head_new: float = 8.0e-4,
    freeze_body_frac: float = 0.50,
    freeze_obs_frac: float = 0.35,
    seed: int = 20261212,
) -> Dict[str, object]:
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.calibrate import TensorData, TensorsData
    from onnxruntime.quantization.qdq_quantizer import QDQQuantizer

    CS.verify_clean_lineage()
    os.makedirs(out_int8_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    font_dir = os.path.abspath(os.environ["FONT_DIR"])
    jp_fonts_raw, _, _ = free_fonts.listing(font_dir)
    jp_font_paths = [p for p, _ in jp_fonts_raw]
    gothic_paths = [p for p in jp_font_paths if any(g in os.path.basename(p) for g in CS._GOTHIC_FONT_SUBSTRS)] or jp_font_paths

    teacher_body = os.path.join(teacher_dir, "line_body.onnx")
    W_t0, b_t0, tau = _load_teacher_head_with_delta(teacher_dir)
    old_chars = open(os.path.join(teacher_dir, "chars.txt"), encoding="utf-8").read().rstrip("\n")
    assert old_chars.endswith(S.OTHER), "Expected teacher chars.txt to end with S.OTHER ('□')"

    new_chars = CS.build_clean_v3_chars(old_chars)
    CS.set_clean_charset("clean_v3")
    S.CHARS = new_chars
    S.C2I = {c: i + 1 for i, c in enumerate(new_chars)}
    S.KEEPSET = set(new_chars) - {S.OTHER}
    c2i_new = S.C2I

    n_old_core = len(old_chars) - 1  # 3,425
    new_only_chars = new_chars[n_old_core:-1]  # 33 new audit/JIS-2 chars
    k_new = len(new_only_chars)
    print(
        f"[QAT-v2] Device={dev} | Vocab: {len(old_chars)} -> {len(new_chars)} (+{k_new} audit chars: {new_only_chars})",
        flush=True,
    )

    pre_onnx = os.path.join(out_int8_dir, "_pre_v2.onnx")
    nodes_to_exclude, q_act_tensors, q_weight_tensors = CQ.discover_qdq_targets(teacher_body, pre_onnx)

    T = D.Teacher(teacher_body).to(dev).eval()
    with torch.no_grad():
        T.W.copy_(torch.from_numpy(W_t0).to(dev))
        T.b.copy_(torch.from_numpy(b_t0).to(dev))
    for p in T.parameters():
        p.requires_grad_(False)

    # Deferred ridge init until real_crops + val_syn are ready

    net = CQ.QATBodyNet(pre_onnx, q_act_tensors, q_weight_tensors).to(dev)
    # Freeze gate (preserves sparse head_frac speed) and early spatial stem Conv blocks
    for p in net.gate.parameters():
        p.requires_grad_(False)
    body_param_keys = list(net.P.keys())
    n_freeze_body = int(round(len(body_param_keys) * freeze_body_frac))
    for pk in body_param_keys[:n_freeze_body]:
        net.P[pk].requires_grad_(False)
    n_trainable_body = sum(p.numel() for p in net.P.values() if p.requires_grad)
    print(
        f"[QAT-v2] Body params trainable: {n_trainable_body/1e6:.2f}M "
        f"(froze {n_freeze_body}/{len(body_param_keys)} early tensors + blank gate)",
        flush=True,
    )



    # Build real + synthetic distillation & validation pools
    rng = np.random.default_rng(seed)
    real_crops = _harvest_demo_detector_crops(os.path.join(HERE, det_onnx) if not os.path.isabs(det_onnx) else det_onnx)
    if prep_pkl and os.path.isfile(prep_pkl) and data_root and os.path.isdir(data_root):
        teach, keys = CL.load_teach_clean(prep_pkl)
        if keys:
            extra_real = [
                x
                for k in keys[:: max(1, len(keys) // 60)]
                for x in CL.real_lines_clean(rng, teach, k, data_root, stride=2, n=10, aug=False, max_w=768)
            ][:400]
            real_crops.extend(extra_real)

    CS.set_clean_charset("clean")
    val_syn = sorted([CS.line_sample_clean(rng, p_code=0.45) for _ in range(120)], key=lambda x: x[0].shape[1])
    val_o0 = sorted(
        [CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.25, p_o0_font=0.8) for _ in range(80)],
        key=lambda x: x[0].shape[1],
    )
    CS.set_clean_charset("clean_v3")
    S.CHARS = new_chars
    S.C2I = c2i_new
    S.KEEPSET = set(new_chars) - {S.OTHER}

    val_real = sorted(real_crops[:200], key=lambda x: x[0].shape[1]) if real_crops else val_syn[:100]


    regimes = ("audit_oov", "radical_dense", "labial_small", "skew_seal_long", "faint_cjk_ascii", "border_neg_no_i")
    rng_vh = np.random.default_rng(seed + 333)
    val_hard = [_render_regime_crop(rng_vh, regimes[i % len(regimes)], c2i_new, jp_font_paths, gothic_paths) for i in range(96)]

    # Calibration strips (32 batches x 16 strips x 512 width)
    cal_pool = [a for a, _ in val_real] + [a for a, _ in val_syn] + [a for a, _, _ in val_hard[:48]]
    cal_strips = []
    rng_cal = np.random.default_rng(7)
    for _ in range(32):
        batch = np.ones((16, 1, 32, 512), dtype=np.float32)
        for bi in range(16):
            pos = 0
            while pos < 496:
                c = cal_pool[int(rng_cal.integers(len(cal_pool)))]
                w = min(c.shape[1], 512 - pos)
                batch[bi, 0, :, pos : pos + w] = c[:, :w].astype(np.float32) / 255.0
                pos += w + 8
        cal_strips.append({"image": batch})

    @torch.no_grad()
    def teacher_decode_pool(pool_items):
        preds = []
        for i in range(0, len(pool_items), 32):
            x, _, ws = CL.collate(pool_items[i : i + 32])
            _, lg = T(x.to(dev))
            preds.extend(CL.decode(lg.transpose(1, 2), ws, old_chars, stride=2))
        return preds

    ref_real = teacher_decode_pool(val_real)
    ref_syn = teacher_decode_pool(val_syn)

    net.eval()
    net.start_calib()
    with torch.no_grad():
        for st in cal_strips:
            net.feat(torch.from_numpy(st["image"]).to(dev))
    net.end_calib()
    net.freeze_observers()

    W_new0, b_new0 = _prototype_init_new_classes(
        T, net, new_only_chars, W_t0, b_t0, (val_real[:96] + val_syn[:96]), jp_font_paths, dev
    )
    existing_int8_npz = os.path.join(HERE, "models/g4_clean_qat_int8/line_head.npz")
    existing_int8_chars = os.path.join(HERE, "models/g4_clean_qat_int8/chars.txt")
    if os.path.isfile(existing_int8_npz) and os.path.isfile(existing_int8_chars):
        ex_c = open(existing_int8_chars, encoding="utf-8").read().rstrip("\n")
        if ex_c == new_chars:
            ex_h = np.load(existing_int8_npz)
            if ex_h["W"].shape == (len(new_chars) + 1, W_t0.shape[1]):
                W_new0 = (0.75 * ex_h["W"][n_old_core + 1 : -1].astype(np.float32) + 0.25 * W_new0).astype(np.float32)
                b_new0 = (0.75 * ex_h["b"][n_old_core + 1 : -1].astype(np.float32) + 0.25 * b_new0).astype(np.float32)
                print(f"[Init] Warm-started {k_new} audit OOV rows from {existing_int8_npz}.", flush=True)

    # Split head into (W_old_core [0..3425], W_new [33], W_other ['□']) for differential learning rates
    W_old_p = nn.Parameter(torch.from_numpy(W_t0[: n_old_core + 1].copy()).to(dev), requires_grad=True)
    b_old_p = nn.Parameter(torch.from_numpy(b_t0[: n_old_core + 1].copy()).to(dev), requires_grad=True)
    W_new_p = nn.Parameter(torch.from_numpy(W_new0.copy()).to(dev), requires_grad=True)
    b_new_p = nn.Parameter(torch.from_numpy(b_new0.copy()).to(dev), requires_grad=True)
    W_oth_p = nn.Parameter(torch.from_numpy(W_t0[n_old_core + 1 :].copy()).to(dev), requires_grad=True)
    b_oth_p = nn.Parameter(torch.from_numpy(b_t0[n_old_core + 1 :].copy()).to(dev), requires_grad=True)

    W_old_anchor = W_old_p.detach().clone()
    b_old_anchor = b_old_p.detach().clone()

    def assemble_head(w_o=W_old_p, b_o=b_old_p, w_n=W_new_p, b_n=b_new_p, w_x=W_oth_p, b_x=b_oth_p):
        return torch.cat([w_o, w_n, w_x], dim=0), torch.cat([b_o, b_n, b_x], dim=0)

    @torch.no_grad()
    def eval_student(m_net, hW, hb):
        m_net.eval()
        pr_real, pr_syn, pr_hard = [], [], []
        for pool_items, out_list in ((val_real, pr_real), (val_syn, pr_syn)):
            for i in range(0, len(pool_items), 32):
                x, _, ws = CL.collate(pool_items[i : i + 32])
                f = m_net.feat(x.to(dev)).float()
                lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
                out_list.extend(CL.decode(lg, ws, new_chars, stride=2))
        for i in range(0, len(val_hard), 32):
            sub = val_hard[i : i + 32]
            x, ws, _, _ = _collate_hard(sub)
            f = m_net.feat(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            pr_hard.extend(CL.decode(lg, ws, new_chars, stride=2))
        m_net.train()
        ag_r = float(np.mean([p == r for p, r in zip(pr_real, ref_real)]))
        ag_s = float(np.mean([p == r for p, r in zip(pr_syn, ref_syn)]))
        hd_acc = float(np.mean([p == it[1] for p, it in zip(pr_hard, val_hard)]))
        oov_items = [(p, it[1]) for p, it in zip(pr_hard, val_hard) if any(c in new_only_chars for c in it[1])]
        oov_acc = float(np.mean([p == g for p, g in oov_items])) if oov_items else hd_acc
        return ag_r, ag_s, hd_acc, oov_acc

    hW0, hb0 = assemble_head()
    a0_r, a0_s, h0_acc, oov0_acc = eval_student(net, hW0, hb0)
    print(
        f"[QAT-v2 Step 0] teacher_agree_real={a0_r:.4f} syn={a0_s:.4f} | hard_val={h0_acc:.4f} oov_val={oov0_acc:.4f}",
        flush=True,
    )
    if a0_r < 0.850:
        raise RuntimeError(f"Step-0 QAT teacher agreement too low ({a0_r:.4f} < 0.850)")

    best_ckpt = {
        "net": copy.deepcopy(net.state_dict()),
        "W": hW0.detach().cpu(),
        "b": hb0.detach().cpu(),
    }
    best_score = a0_r + 0.45 * h0_acc + 0.25 * oov0_acc

    if steps > 0:
        # Unfreeze observers slightly during first freeze_obs_frac if steps >= 200 so ranges adapt smoothly
        if steps >= 200:
            for m_fq in net.act_fq.values():
                m_fq.frozen.fill_(0)

        body_dec = [p for p in net.P.values() if p.requires_grad and p.dim() > 1]
        body_nod = [p for p in net.P.values() if p.requires_grad and p.dim() <= 1]
        opt = torch.optim.AdamW(
            [
                {"params": body_dec, "lr": lr_body, "weight_decay": 1e-5},
                {"params": body_nod, "lr": lr_body, "weight_decay": 0.0},
                {"params": [W_old_p, b_old_p, W_oth_p, b_oth_p], "lr": lr_head_old, "weight_decay": 0.0},
                {"params": [W_new_p, b_new_p], "lr": lr_head_new, "weight_decay": 0.0},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=1e-6)
        ctc_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

        ema_net = copy.deepcopy(net).eval()
        ema_Wo = W_old_p.detach().clone()
        ema_bo = b_old_p.detach().clone()
        ema_Wn = W_new_p.detach().clone()
        ema_bn = b_new_p.detach().clone()
        ema_Wx = W_oth_p.detach().clone()
        ema_bx = b_oth_p.detach().clone()

        regime_probs = np.array([0.23, 0.20, 0.12, 0.20, 0.18, 0.07], dtype=np.float64)
        regime_probs /= regime_probs.sum()

        # Pre-seed replay buffers and refresh continuously for high GPU utilization on L4
        dist_buffer: List[Tuple[np.ndarray, str]] = list(real_crops) + list(val_syn) + list(val_o0)
        hard_buffer: List[Tuple[np.ndarray, str, List[int]]] = [
            _render_regime_crop(rng, str(rng.choice(regimes, p=regime_probs)), c2i_new, jp_font_paths, gothic_paths)
            for _ in range(min(384, max(64, bs_hard * 4)))
        ]

        freeze_at = max(1, int(steps * freeze_obs_frac))
        eval_every = max(1, min(400, max(8, steps // 5)))
        log_every = max(1, min(200, max(4, steps // 10)))
        t0 = time.time()
        net.train()

        for step in range(1, steps + 1):
            if step == freeze_at:
                net.freeze_observers()
                if steps >= 200:
                    # Reset best selection once activation ranges stabilize so exported ORT INT8 matches training ranges
                    best_score = -1.0

            # Refresh synthetic buffers incrementally so CPU rendering never bottlenecks L4 GPU
            n_refresh = 4 if steps >= 200 else 2
            for _ in range(n_refresh):
                reg_pick = str(rng.choice(regimes, p=regime_probs))
                hard_buffer[int(rng.integers(len(hard_buffer)))] = _render_regime_crop(
                    rng, reg_pick, c2i_new, jp_font_paths, gothic_paths
                )
            if step % 3 == 0:
                CS.set_clean_charset("clean")
                dist_Sample = (
                    CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.25, p_o0_font=0.75)
                    if rng.random() < 0.30
                    else CS.line_sample_clean(rng, p_code=0.42, p_lowres=0.22)
                )
                CS.set_clean_charset("clean_v3")
                S.CHARS = new_chars
                S.C2I = c2i_new
                S.KEEPSET = set(new_chars) - {S.OTHER}
                if len(dist_buffer) < 1200:
                    dist_buffer.append(dist_Sample)
                else:
                    # Keep real_crops untouched at start of dist_buffer
                    rep_idx = int(rng.integers(len(real_crops), len(dist_buffer)))
                    dist_buffer[rep_idx] = dist_Sample

            # 1. Teacher distillation forward
            d_batch = [dist_buffer[int(rng.integers(len(dist_buffer)))] for _ in range(bs_distill)]
            x_d, _, ws_d = CL.collate(d_batch)
            x_d = x_d.to(dev, non_blocking=True)
            ws_d = ws_d.to(dev)

            with torch.no_grad():
                fT, lgT = T(x_d)
                fT = fT.float()
                lgT = lgT.float()

            fS_d = net.feat(x_d).float()
            hW_cur, hb_cur = assemble_head()
            lgS_full_d = fS_d.transpose(1, 2) @ hW_cur.T + hb_cur  # [B, T, 3460]

            # Old classes slice [0..3425] + [3459 ('□')] matches Teacher's 3,427 logits 1-to-1
            lgS_old_d = torch.cat([lgS_full_d[:, :, : n_old_core + 1], lgS_full_d[:, :, -1:]], dim=-1)
            lgS_new_d = lgS_full_d[:, :, n_old_core + 1 : -1]

            Tn_d = fS_d.shape[2]
            nv_d = torch.clamp((ws_d * Tn_d + x_d.shape[3] - 1) // x_d.shape[3] + 1, max=Tn_d)
            m_d = torch.arange(Tn_d, device=dev)[None] < nv_d[:, None]

            other_idx_t = lgT.shape[-1] - 1
            t_top = lgT[m_d].argmax(-1)
            not_tofu = (t_top != other_idx_t).float()

            pT = F.softmax(lgT[m_d], dim=-1)
            lS_old = F.log_softmax(lgS_old_d[m_d], dim=-1)
            tok_kl = F.kl_div(lS_old, pT, reduction="none").sum(-1)
            w_tok = torch.where(t_top > 0, 2.0, 1.0) * not_tofu
            loss_kl = (tok_kl * w_tok).sum() / w_tok.sum().clamp(min=1.0)

            denom = (fT**2).mean(1)[m_d].mean().clamp(min=1e-6)
            loss_mse = ((fS_d - fT) ** 2).mean(1)[m_d].mean() / denom

            # Keep new OOV logits safely below winning old logit ONLY on verified non-tofu frames
            max_old_d = lgS_old_d[m_d][:, :-1].detach().amax(dim=-1)
            max_new_d = lgS_new_d[m_d].amax(dim=-1)
            loss_oov_quiet = ((F.relu(max_new_d - (max_old_d - 2.6)) ** 2) * not_tofu).sum() / not_tofu.sum().clamp(min=1.0)

            # 2. Hard-confusion & Audit-OOV Real-Label CTC forward
            h_batch = [hard_buffer[int(rng.integers(len(hard_buffer)))] for _ in range(bs_hard)]
            x_h, ws_h, flat_t, t_lens = _collate_hard(h_batch)
            x_h = x_h.to(dev, non_blocking=True)
            ws_h = ws_h.to(dev)
            flat_t = flat_t.to(dev)
            t_lens = t_lens.to(dev)

            fS_h = net.feat(x_h).float()
            lgS_h = fS_h.transpose(1, 2) @ hW_cur.T + hb_cur  # [B, T_h, 3460]
            Tn_h = fS_h.shape[2]
            in_lens = torch.clamp((ws_h * Tn_h + x_h.shape[3] - 1) // x_h.shape[3] + 1, max=Tn_h)
            logp_ctc = F.log_softmax(lgS_h, dim=-1).transpose(0, 1)  # [T_h, B, V]
            loss_ctc = ctc_fn(logp_ctc, flat_t, in_lens, t_lens)
            # Prevent '□' (S.OTHER, index -1) from outranking valid vocabulary characters (such as bold line-initial 稟)
            m_h = torch.arange(Tn_h, device=dev)[None] < in_lens[:, None]
            max_valid_h = lgS_h[m_h][:, :-1].detach().amax(dim=-1)
            tofu_h = lgS_h[m_h][:, -1]
            loss_no_tofu = (F.relu(tofu_h - (max_valid_h - 2.0)) ** 2).mean()

            loss_anchor = ((W_old_p - W_old_anchor) ** 2).mean() + 0.2 * ((b_old_p - b_old_anchor) ** 2).mean()
            loss = 2.3 * loss_kl + 1.8 * loss_mse + 0.45 * loss_oov_quiet + 0.55 * loss_ctc + 0.35 * loss_no_tofu + 2.5e-2 * loss_anchor

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in net.parameters() if p.requires_grad] + [W_old_p, b_old_p, W_new_p, b_new_p, W_oth_p, b_oth_p],
                2.0,
            )
            opt.step()
            sched.step()

            d_ema = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pa, pb in zip(ema_net.parameters(), net.parameters()):
                    if pa.is_floating_point():
                        pa.lerp_(pb, 1.0 - d_ema)
                for ba, bb in zip(ema_net.buffers(), net.buffers()):
                    ba.copy_(bb)
                ema_Wo.lerp_(W_old_p, 1.0 - d_ema)
                ema_bo.lerp_(b_old_p, 1.0 - d_ema)
                ema_Wn.lerp_(W_new_p, 1.0 - d_ema)
                ema_bn.lerp_(b_new_p, 1.0 - d_ema)
                ema_Wx.lerp_(W_oth_p, 1.0 - d_ema)
                ema_bx.lerp_(b_oth_p, 1.0 - d_ema)

            if step % log_every == 0 or step == steps:
                print(
                    f"[QAT-v2 step {step:4d}/{steps}] kl={loss_kl.item():.4f} mse={loss_mse.item():.4f} "
                    f"ctc={loss_ctc.item():.4f} quiet={loss_oov_quiet.item():.4f} ({step/max(time.time()-t0, 1e-6):.1f} it/s)",
                    flush=True,
                )

            if step % eval_every == 0 or step == steps:
                ema_W, ema_b = assemble_head(ema_Wo, ema_bo, ema_Wn, ema_bn, ema_Wx, ema_bx)
                er, es, eh, eo = eval_student(ema_net, ema_W, ema_b)
                cur_W, cur_b = assemble_head()
                rr, rs, rh, ro = eval_student(net, cur_W, cur_b)
                sc_e = er + 0.45 * eh + 0.25 * eo
                sc_r = rr + 0.45 * rh + 0.25 * ro
                print(
                    f"  val ema: agree_real={er:.4f} syn={es:.4f} hard={eh:.4f} oov={eo:.4f} | "
                    f"raw: agree_real={rr:.4f} hard={rh:.4f} oov={ro:.4f}",
                    flush=True,
                )
                agree_floor = max(0.945, min(0.950, a0_r - 0.025))
                if steps < 200 or step >= freeze_at:
                    for cand_sc, cand_r, cand_net, cand_W, cand_b, tag in (
                        (sc_e, er, ema_net, ema_W, ema_b, "ema"),
                        (sc_r, rr, net, cur_W, cur_b, "raw"),
                    ):
                        if cand_r >= agree_floor and cand_sc >= best_score:
                            best_score = cand_sc
                            best_ckpt = {
                                "net": copy.deepcopy(cand_net.state_dict()),
                                "W": cand_W.detach().cpu(),
                                "b": cand_b.detach().cpu(),
                            }
                            print(f"  -> new best ({tag}, score={best_score:.4f})", flush=True)

    net.load_state_dict(best_ckpt["net"])
    net.eval()
    final_W = best_ckpt["W"].numpy().astype(np.float32)
    final_b = best_ckpt["b"].numpy().astype(np.float32)

    # Save expanded head + chars and remove any stale line_head_delta.json in out_int8_dir
    stale_delta = os.path.join(out_int8_dir, "line_head_delta.json")
    if os.path.exists(stale_delta):
        os.remove(stale_delta)
    np.savez(os.path.join(out_int8_dir, "line_head.npz"), W=final_W, b=final_b, tau=np.float32(tau))
    open(os.path.join(out_int8_dir, "chars.txt"), "w", encoding="utf-8").write(new_chars)

    updated_pre = os.path.join(out_int8_dir, "_updated_pre_v2.onnx")
    CQ._write_updated_pre_onnx(pre_onnx, net, updated_pre)

    class _CalReader(CalibrationDataReader):
        def __init__(self, items):
            self.items = iter(items)

        def get_next(self):
            return next(self.items, None)

    cand_a = os.path.join(out_int8_dir, "_cand_a.onnx")
    cand_b = os.path.join(out_int8_dir, "_cand_b.onnx")
    out_onnx = os.path.join(out_int8_dir, "line_body.onnx")

    have_a = False
    try:
        mp_u = onnx.load(updated_pre)
        all_t = {mp_u.graph.input[0].name} | {o for n in mp_u.graph.node for o in n.output if o}
        range_map = {k: TensorData(lowest=np.float32(0.0), highest=np.float32(10.0)) for k in all_t}
        for k, (lo, hi) in net.get_act_ranges().items():
            range_map[k] = TensorData(lowest=np.float32(lo), highest=np.float32(hi))
        quantizer = QDQQuantizer(
            mp_u,
            per_channel=True,
            reduce_range=False,
            weight_qType=QuantType.QInt8,
            activation_qType=QuantType.QUInt8,
            tensors_range=TensorsData(CalibrationMethod.MinMax, range_map),
            nodes_to_quantize=[],
            nodes_to_exclude=nodes_to_exclude,
            op_types_to_quantize=["Conv", "Relu"],
            extra_options={},
        )
        quantizer.quantize_model()
        quantizer.model.save_model_to_file(cand_a)
        CQ._attach_meta(cand_a, tau)
        have_a = True
    except Exception as exc:
        print(f"[QAT-v2] Candidate A skipped: {exc}", flush=True)

    quantize_static(
        updated_pre,
        cand_b,
        _CalReader(cal_strips),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "Relu"],
        nodes_to_exclude=nodes_to_exclude,
        calibrate_method=CalibrationMethod.MinMax,
    )
    CQ._attach_meta(cand_b, tau)

    val_real_crops = [a for a, _ in val_real]
    val_hard_crops = [a for a, _, _ in val_hard]
    best_tag, best_ort_sc, best_ag, best_hd, best_bytes = "", -1.0, 0.0, 0.0, b""
    for tag, p_cand in ([("A_qat_exact", cand_a)] if have_a else []) + [("B_qat_minmax", cand_b)]:
        shutil.copy2(p_cand, out_onnx)
        rq = LineReader(out_onnx, threads=4)
        pq_r, _ = rq(val_real_crops)
        pq_h, _ = rq(val_hard_crops)
        ag_r = float(np.mean([a == b for a, b in zip(ref_real, pq_r)]))
        hd_a = float(np.mean([p == it[1] for p, it in zip(pq_h, val_hard)]))
        sc = (10.0 if ag_r >= 0.940 else 0.0) + ag_r + 0.45 * hd_a
        print(
            f"  [ORT Export {tag:14s}] real_agree={ag_r:.4f} hard_acc={hd_a:.4f} "
            f"head_frac={rq.frac:.3f} size={os.path.getsize(out_onnx)/1048576:.2f}MB",
            flush=True,
        )
        if sc > best_ort_sc:
            best_ort_sc, best_ag, best_hd, best_tag = sc, ag_r, hd_a, tag
            best_bytes = open(out_onnx, "rb").read()

    open(out_onnx, "wb").write(best_bytes)
    for tmp in (pre_onnx, updated_pre, cand_a, cand_b):
        if os.path.exists(tmp):
            os.remove(tmp)

    sz_mb = round(os.path.getsize(out_onnx) / (1024 * 1024), 3)
    print(
        f"[QAT-v2 DONE] winner={best_tag} size={sz_mb:.2f}MB real_agree={best_ag:.4f} hard_acc={best_hd:.4f}",
        flush=True,
    )
    return {
        "winner": best_tag,
        "line_body_mb": sz_mb,
        "teacher_real_agree": round(best_ag, 4),
        "hard_val_acc": round(best_hd, 4),
        "old_vocab_size": len(old_chars),
        "new_vocab_size": len(new_chars),
        "added_audit_chars": new_only_chars,
    }


def _dequantize_and_expand_rescorer(
    base_rescore_dir: str,
    new_chars: str,
) -> Tuple[CR.CharContextTransformer, CR.CharContextTransformer, int]:
    """Warm-start expanded CharContextTransformer from existing dynamic-UINT8 rescore.onnx."""
    from commercial_finetune_homoglyph import _load_pretrained_rescorer_from_int8_onnx

    old_chars = open(os.path.join(base_rescore_dir, "chars.txt"), encoding="utf-8").read().rstrip("\n")
    old_vocab = len(old_chars) + 2
    old_net = _load_pretrained_rescorer_from_int8_onnx(os.path.join(base_rescore_dir, "rescore.onnx"), old_vocab)

    new_vocab = len(new_chars) + 2
    if new_chars == old_chars:
        return copy.deepcopy(old_net), old_net.eval(), len(old_chars) - 1

    n_old_core = len(old_chars) - 1
    new_net = CR.CharContextTransformer(vocab_size=new_vocab, d_model=256, nhead=4, num_layers=4, dim_ff=768, max_len=128)
    old_sd = old_net.state_dict()
    new_sd = new_net.state_dict()

    for k, v in old_sd.items():
        if k not in ("emb.weight", "head.weight", "head.bias"):
            new_sd[k] = v.clone()

    # Preserve 0 (pad) and 1..n_old_core; initialize new rows from mean CJK tail embeddings; remap '□' & [MASK]
    kanji_tail_emb = old_sd["emb.weight"][max(1, n_old_core - 512) : n_old_core + 1].mean(dim=0, keepdim=True)
    kanji_tail_hw = old_sd["head.weight"][max(1, n_old_core - 512) : n_old_core + 1].mean(dim=0, keepdim=True)
    kanji_tail_hb = old_sd["head.bias"][max(1, n_old_core - 512) : n_old_core + 1].mean()

    new_sd["emb.weight"][: n_old_core + 1] = old_sd["emb.weight"][: n_old_core + 1]
    new_sd["emb.weight"][n_old_core + 1 : -2] = kanji_tail_emb.expand(new_vocab - old_vocab, -1).clone()
    new_sd["emb.weight"][-2] = old_sd["emb.weight"][-2]  # '□'
    new_sd["emb.weight"][-1] = old_sd["emb.weight"][-1]  # [MASK]

    new_sd["head.weight"][: n_old_core + 1] = old_sd["head.weight"][: n_old_core + 1]
    new_sd["head.weight"][n_old_core + 1 : -2] = kanji_tail_hw.expand(new_vocab - old_vocab, -1).clone()
    new_sd["head.weight"][-2] = old_sd["head.weight"][-2]
    new_sd["head.weight"][-1] = old_sd["head.weight"][-1]

    new_sd["head.bias"][: n_old_core + 1] = old_sd["head.bias"][: n_old_core + 1]
    new_sd["head.bias"][n_old_core + 1 : -2] = kanji_tail_hb
    new_sd["head.bias"][-2] = old_sd["head.bias"][-2]
    new_sd["head.bias"][-1] = old_sd["head.bias"][-1]

    new_net.load_state_dict(new_sd, strict=True)
    return new_net, old_net.eval(), n_old_core


def _make_qat_v2_mlm_batch(
    rng: np.random.Generator,
    bs: int,
    chars: str,
    c2i: Dict[str, int],
    mask_id: int,
    focus_set: set,
    max_len: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs: List[Tuple[str, List[int]]] = []
    n_c = len(chars)
    while len(seqs) < bs:
        r = rng.random()
        if r < 0.24:
            t = CS.audit_oov_vocab_clean(rng, max_chars=52)
        elif r < 0.46:
            t = CS.radical_confusion_clean(rng, max_chars=52)
        elif r < 0.64:
            t = CS.labial_contrast_clean(rng, max_chars=48)
        elif r < 0.78:
            t = CS.thin_i_compound_clean(rng, max_chars=48)
        elif r < 0.90:
            t = CS.homoglyph_contrast_clean(rng, max_chars=48)
        else:
            t = CS.sentence_clean(rng)[:56]
        t = unicodedata.normalize("NFKC", t).replace(" ", "")
        clean = "".join(c for c in t if c in c2i)[:max_len]
        ids = [c2i[c] for c in clean]
        if len(ids) >= 4:
            seqs.append((clean, ids))

    L = max(len(x[1]) for x in seqs)
    inp = np.zeros((bs, L), dtype=np.int64)
    tgt = np.full((bs, L), -100, dtype=np.int64)
    for bi, (txt, ids) in enumerate(seqs):
        n = len(ids)
        inp[bi, :n] = ids
        focus_pos = [i for i, ch in enumerate(txt) if ch in focus_set]
        k_corrupt = max(1, int(round(0.22 * n)))
        chosen = set()
        for fp in focus_pos:
            if len(chosen) < k_corrupt and rng.random() < 0.85:
                chosen.add(fp)
        while len(chosen) < min(n, k_corrupt):
            chosen.add(int(rng.integers(0, n)))
        for p in chosen:
            tgt[bi, p] = ids[p]
            rc = rng.random()
            if rc < 0.72:
                inp[bi, p] = mask_id
            elif rc < 0.94:
                nb = [c for c in QAT_V2_CONF_MAP.get(txt[p], []) if c in c2i]
                inp[bi, p] = c2i[str(rng.choice(nb))] if nb else mask_id
            else:
                inp[bi, p] = int(rng.integers(1, n_c + 1))
    return torch.from_numpy(inp), torch.from_numpy(tgt)


def train_rescorer_v2(
    out_rescore_dir: str,
    chars_path: str,
    base_rescore_dir: str = "models/rescore_clean",
    steps: int = 6000,
    bs: int = 128,
    lr: float = 3.0e-4,
    seed: int = 20261212,
) -> Dict[str, object]:
    CS.verify_clean_lineage()
    os.makedirs(out_rescore_dir, exist_ok=True)
    new_chars = open(chars_path, encoding="utf-8").read().rstrip("\n")
    CS.set_clean_charset("clean_v3")
    S.CHARS = new_chars
    S.C2I = {c: i + 1 for i, c in enumerate(new_chars)}
    S.KEEPSET = set(new_chars) - {S.OTHER}

    c2i = S.C2I
    mask_id = len(new_chars) + 1
    vocab_size = len(new_chars) + 2

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, old_teacher, n_old_core = _dequantize_and_expand_rescorer(base_rescore_dir, new_chars)
    net = net.to(dev)
    old_teacher = old_teacher.to(dev).eval()
    for p in old_teacher.parameters():
        p.requires_grad_(False)

    # Freeze lower 2 self-attention blocks so positional/grammatical foundations stay locked;
    # train emb (for new audit chars), blocks.2, blocks.3, ln_f, and head.
    for name, p in net.named_parameters():
        if name.startswith(("pos.", "blocks.0.", "blocks.1.")):
            p.requires_grad_(False)
    tr_params = [p for p in net.parameters() if p.requires_grad]

    focus_set = set(CS.CLEAN_V3_AUDIT_EXTRA + "績続統額類日目ロ口バビブベボパピプペポへヘべぺカ力配記末未AI")
    rng = np.random.default_rng(seed + 700)
    rng_v = np.random.default_rng(seed + 999)
    val_b = [_make_qat_v2_mlm_batch(rng_v, min(96, bs), new_chars, c2i, mask_id, focus_set) for _ in range(4)]

    @torch.no_grad()
    def eval_mlm() -> float:
        net.eval()
        hit = tot = 0
        for vx, vy in val_b:
            pr = net(vx.to(dev)).argmax(-1).cpu()
            m = vy != -100
            hit += int((pr[m] == vy[m]).sum())
            tot += int(m.sum())
        net.train()
        return hit / max(tot, 1)

    acc0 = eval_mlm()
    print(f"[Rescore-v2 Step 0] vocab={vocab_size} val_mlm_acc={acc0:.4f}", flush=True)

    if steps > 0:
        opt = torch.optim.AdamW(tr_params, lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=1e-5)
        old_mask_id = n_old_core + 2
        old_other_id = n_old_core + 1
        new_other_id = len(new_chars)
        log_every = max(1, min(500, max(4, steps // 6)))
        t0 = time.time()
        net.train()

        for step in range(1, steps + 1):
            inp, tgt = _make_qat_v2_mlm_batch(rng, bs, new_chars, c2i, mask_id, focus_set)
            inp_d, tgt_d = inp.to(dev), tgt.to(dev)
            lg = net(inp_d)
            ce = F.cross_entropy(lg.reshape(-1, vocab_size), tgt_d.reshape(-1), ignore_index=-100)

            # Map new token IDs onto old teacher token space where possible for KL anchoring
            inp_old = inp_d.clone()
            inp_old[inp_d == mask_id] = old_mask_id
            inp_old[inp_d == new_other_id] = old_other_id
            inp_old[(inp_d > n_old_core) & (inp_d < new_other_id)] = old_mask_id
            with torch.no_grad():
                p_t = F.softmax(old_teacher(inp_old)[:, :, : n_old_core + 1], dim=-1)
            l_s = F.log_softmax(lg[:, :, : n_old_core + 1], dim=-1)
            kl = F.kl_div(l_s, p_t, reduction="batchmean")

            loss = ce + 0.25 * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(tr_params, 1.5)
            opt.step()
            sched.step()

            if step % log_every == 0 or step == steps:
                print(
                    f"[Rescore-v2 step {step:4d}/{steps}] ({time.time()-t0:.1f}s) "
                    f"ce={ce.item():.4f} kl={kl.item():.4f} val_mlm_acc={eval_mlm():.4f}",
                    flush=True,
                )

    acc_end = eval_mlm()
    net.cpu().eval()
    work_tmp = tempfile.mkdtemp(prefix="rescore_v2_")
    try:
        fp32_p = os.path.join(work_tmp, "rescore_fp32.onnx")
        int8_tmp = os.path.join(work_tmp, "rescore_int8.onnx")
        dummy = torch.randint(1, vocab_size, (2, 24), dtype=torch.long)
        torch.onnx.export(
            net,
            (dummy,),
            fp32_p,
            input_names=["ids"],
            output_names=["logits"],
            dynamic_axes={"ids": {0: "b", 1: "l"}, "logits": {0: "b", 1: "l"}},
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(fp32_p, int8_tmp, weight_type=QuantType.QUInt8)
        sess_chk = ort.InferenceSession(int8_tmp, providers=["CPUExecutionProvider"])
        out_chk = sess_chk.run(None, {"ids": np.full((1, 8), mask_id, dtype=np.int64)})[0]
        assert out_chk.shape == (1, 8, vocab_size)
        out_onnx = os.path.join(out_rescore_dir, "rescore.onnx")
        shutil.copy2(int8_tmp, out_onnx)
        open(os.path.join(out_rescore_dir, "chars.txt"), "w", encoding="utf-8").write(new_chars)
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)

    sz_mb = round(os.path.getsize(os.path.join(out_rescore_dir, "rescore.onnx")) / (1024 * 1024), 3)
    print(f"[Rescore-v2 DONE] {out_rescore_dir} size={sz_mb:.2f}MB mlm_acc={acc0:.4f}->{acc_end:.4f}", flush=True)
    return {
        "rescore_mb": sz_mb,
        "mlm_acc_before": round(acc0, 4),
        "mlm_acc_after": round(acc_end, 4),
        "vocab_size": len(new_chars),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train commercial-clean Joint QDQ QAT v2 + Audit Vocab + Rescorer.")
    ap.add_argument("out_root", help="Output directory to write g4_clean_qat_int8/ and rescore_clean/")
    ap.add_argument("--teacher", default="models/g4_clean")
    ap.add_argument("--base-rescore", default="models/rescore_clean")
    ap.add_argument("--det-onnx", default="models/d4_clean/det.onnx")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--prep-pkl", default="")
    ap.add_argument("--qat-steps", type=int, default=6000)
    ap.add_argument("--rescore-steps", type=int, default=6000)
    ap.add_argument("--bs-distill", type=int, default=32)
    ap.add_argument("--bs-hard", type=int, default=32)
    ap.add_argument("--bs-rescore", type=int, default=128)
    ap.add_argument("--smoke", action="store_true", help="Fast <45s CI verification mode")
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    qat_steps = 12 if args.smoke else args.qat_steps
    res_steps = 20 if args.smoke else args.rescore_steps
    bs_d = 12 if args.smoke else args.bs_distill
    bs_h = 12 if args.smoke else args.bs_hard
    bs_r = 32 if args.smoke else args.bs_rescore

    out_int8 = os.path.join(os.path.abspath(args.out_root), "g4_clean_qat_int8")
    out_resc = os.path.join(os.path.abspath(args.out_root), "rescore_clean")

    qat_meta = train_qat_v2(
        out_int8_dir=out_int8,
        teacher_dir=args.teacher,
        det_onnx=args.det_onnx,
        data_root=args.data_root,
        prep_pkl=args.prep_pkl,
        steps=qat_steps,
        bs_distill=bs_d,
        bs_hard=bs_h,
        seed=args.seed,
    )
    res_meta = train_rescorer_v2(
        out_rescore_dir=out_resc,
        chars_path=os.path.join(out_int8, "chars.txt"),
        base_rescore_dir=args.base_rescore,
        steps=res_steps,
        bs=bs_r,
        seed=args.seed,
    )

    summary_p = os.path.join(os.path.abspath(args.out_root), "qat_v2_train_summary.json")
    with open(summary_p, "w", encoding="utf-8") as f:
        json.dump({"qat": qat_meta, "rescore": res_meta, "smoke": bool(args.smoke)}, f, ensure_ascii=False, indent=2)
    print(f"[Summary] Wrote {summary_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
