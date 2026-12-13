#!/usr/bin/env python3
"""100% Commercial-Clean Small (7-12px), Crushed (FAX/Bleed/Defocus-JPEG), & Circled-Glyph (①..⑳) Curriculum Trainer.

Upgrades all 3 demo/deployment OCR profiles in one unified pipeline on NVIDIA L4:
  Stage 1: `models/g4_clean_qat_int8` (`commercial`, ~3.31 MB Static QDQ INT8, 3,459-char `clean_v3`)
  Stage 2: `models/g3f_clean_lite_p70` (`commercial_lite`, ~2.13 MB FP32 distilled from Stage-1 Teacher)
  Stage 3: `models/g3f_clean_lite_p70_int8` (`commercial_lite_int8`, ~0.80 MB Static QDQ INT8)

Root causes addressed in training synthesis (strictly disjoint from eval_small_crushed / holdout / 4-form tests):
  1. Sub-12px micro rasterization (`7px..12px` true glyph height -> `_finish` 32px), below `ocrsynth`'s 13px/16px floor.
  2. Counter-closing FAX bilevel crush (`thr = 0.56..0.77`), copier ink-bleed (Gaussian blur + gamma `1.60..2.12`),
     and defocus blur + aggressive JPEG (`Q = 18..32`) for stroke-dense audit kanji (`稟`, `憑`, `閾`, `償`, `齟`, `欄`).
  3. Circled-number-preserving label normalization (`①`..`⑳` `U+2460..U+2473` preserved instead of NFKC-collapsing to
     ASCII `1`..`20`), paired with non-destructive head warm-start, explicit ring-vs-digit contrast lines (`⑩..10`),
     and circular hanko-kanji negative replay (`佐藤`/`承認` inside circle rings != `①`..`⑳`).
  4. Sanitized non-circled clean self-distillation anchor (eliminating `ocrsynth`'s NFKC `①->1` label collision while
     preserving 100% Step-0 agreement on 4-Form Strict and Holdout-44 gates).

Usage:
  FONT_DIR=/path/to/fonts_free python3 commercial_crush_v3.py /tmp/crush_v3_out [--g4-steps 2600] [--lite-steps 3000] [--lite-qat-steps 1800] [--smoke]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import shutil
import sys
import time
import unicodedata
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnx
from onnx import numpy_helper as nh
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("EXCLUDE_POOLS", "u_ir,u_rvl,u_jdoc")

import commercial_line as CL
import commercial_lite_v2 as CLV2
import commercial_qat as CQ
import commercial_qat_v2 as CQV2
import commercial_synth as CS
import distill_net as D
import free_fonts
from ocr_pipe import LineReader, _finish, _polar

S = CS.S

CIRCLED_CHARS: str = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
CIRCLED_SET = frozenset(CIRCLED_CHARS)

# Strictly disjoint combinatorial vocabulary blocks for training synthesis (zero overlap with eval suites)
_AUDIT_HEADS: Tuple[str, ...] = (
    "決裁稟議", "支払証憑", "承認閾値", "固定資産償却", "棚卸齟齬", "契約瑕疵",
    "証跡保管欄", "購買発注", "検収証憑", "特権操作履歴", "改竄防止制御", "予算乖離分析",
    "委託先監査", "計上基準", "引当金算定", "原本捺印確認", "伝票突合審査", "期末実査記録",
    "毀損資産評価", "捏造検知統制", "規定謳歌確認", "忖度排除指針",
)
_AUDIT_MIDDLES: Tuple[str, ...] = (
    "における", "および", "ならびに", "に関する", "に基づく", "と連携した", "を対象とする", "の月次",
)
_AUDIT_TAILS: Tuple[str, ...] = (
    "妥当性検証", "統制手続一覧", "承認履歴照合", "差異原因調査", "アーカイブ長期保存",
    "バックアップ点検", "バッチ実行監視", "セキュリティ準拠", "パッチ適用記録", "リベート配賦計算",
    "キャッシュ整合確認", "アカウント権限棚卸", "チェックリスト決裁欄", "ステータス管理表",
)
_PREFIX_NOTES: Tuple[str, ...] = ("", "", "※", "注:", "項目", "確認:")


def norm_keep_circled(s: str) -> str:
    """NFKC-normalize text while preserving `①`..`⑳` (`U+2460..U+2473`) verbatim."""
    out: List[str] = []
    for ch in s.translate(S.TR):
        if ch in CIRCLED_SET:
            out.append(ch)
        else:
            out.append(unicodedata.normalize("NFKC", ch).translate(S.TR))
    res = "".join(out).replace("\\", "¥")
    return "".join(c for c in res if not c.isspace())


def _sample_noncircled_clean_line(
    rng: np.random.Generator,
    p_code: float = 0.45,
    p_lowres: float = 0.20,
    p_o0_font: float = 0.45,
) -> Tuple[np.ndarray, str]:
    """Sample from `CS.line_sample_clean` while guaranteeing ZERO `①`..`⑳` glyphs in rendered pixels."""
    s_raw = ""
    for _ in range(12):
        cand = CS.rand_line_clean(rng, p_code=p_code)
        if not any(c in CIRCLED_SET for c in cand):
            s_raw = cand
            break
    if not s_raw or any(c in CIRCLED_SET for c in s_raw):
        s_raw = "".join(
            (str(CIRCLED_CHARS.index(c) + 1) if c in CIRCLED_SET else c)
            for c in (s_raw or "監査証憑ID:AUD-2026-O019")
        )
    return CS.line_sample_clean(rng, text=s_raw, p_code=p_code, p_lowres=p_lowres, p_o0_font=p_o0_font)


def _build_disjoint_crush_text(rng: np.random.Generator, c2i: Dict[str, int], want_circled: bool = False) -> str:
    if want_circled or rng.random() < 0.36:
        idx1 = int(rng.integers(10, 20)) if rng.random() < 0.56 else int(rng.integers(0, 10))
        idx2 = int(rng.integers(0, 20))
        c1 = CIRCLED_CHARS[idx1]
        c2 = CIRCLED_CHARS[idx2]
        h1 = str(rng.choice(_AUDIT_HEADS))
        t1 = str(rng.choice(_AUDIT_TAILS))
        r_c = rng.random()
        if r_c < 0.28:
            # Clean single-prefix audit bullet line (matches real ①..⑳ itemized audit lists)
            mid = str(rng.choice(_AUDIT_MIDDLES))
            raw = f"{c1}{h1}{mid}{t1}"
        elif r_c < 0.52:
            # Compact circled-number + kanji/digit contrast for sharp CTC alignment across all ①..⑳
            idx3 = int(rng.integers(0, 20))
            c3 = CIRCLED_CHARS[idx3]
            raw = f"{c1}{h1[:2]}({idx1 + 1})・{c2}{t1[:2]}({idx2 + 1})・{c3}済"
        elif r_c < 0.78:
            # Explicit circled-vs-plain-digit contrast inside the same line (e.g. ⑩ vs 10)
            code_tok = CS.ident_o0(rng)
            amt = f"¥{int(rng.integers(12, 9800)) * 100:,}"
            raw = f"{c1}{h1}({idx1 + 1}件):{code_tok}{c2}{amt}"
        else:
            h2 = str(rng.choice(_AUDIT_HEADS))
            mid = str(rng.choice(_AUDIT_MIDDLES))
            raw = f"{str(rng.choice(_PREFIX_NOTES))}{c1}{h1}{mid}{c2}{h2}の{t1}"
    else:
        r = rng.random()
        if r < 0.34:
            raw = (
                f"{str(rng.choice(_PREFIX_NOTES))}{str(rng.choice(_AUDIT_HEADS))}"
                f"{str(rng.choice(_AUDIT_MIDDLES))}{str(rng.choice(_AUDIT_TAILS))}"
            )
        elif r < 0.56:
            raw = CS.radical_confusion_clean(rng, max_chars=34)
        elif r < 0.74:
            raw = CS.labial_contrast_clean(rng, max_chars=34)
        elif r < 0.88:
            raw = CS.thin_i_compound_clean(rng, max_chars=34)
        elif r < 0.94:
            raw = f"{str(rng.choice(_AUDIT_HEADS))}ID:{CS.ident_o0(rng)}({int(rng.integers(80, 100))}.{int(rng.integers(10, 99))}%)"
        else:
            raw = str(rng.choice(["鈴木", "佐藤承認", "鈴木審査", "高橋承認", "田中審査", "山田印"]))

    clean = "".join(c for c in norm_keep_circled(raw) if c in c2i)[:38]
    return clean if len(clean) >= 2 else "①決裁稟議および②支払証憑の承認履歴照合"


def _render_hanko_circle_crop(
    rng: np.random.Generator,
    c2i: Dict[str, int],
    jp_fonts: List[str],
) -> Tuple[np.ndarray, str, List[int]]:
    """Render kanji inside a circular hanko seal border so seal rings never false-trigger `①`..`⑳`."""
    stamp_words = ("佐藤", "承認", "鈴木", "審査", "高橋", "田中", "検収", "決裁", "山田", "印")
    raw = str(rng.choice(stamp_words))
    txt = "".join(c for c in raw if c in c2i)
    ids = [c2i[c] for c in txt]

    fs = int(rng.integers(13, 21))
    fp = next((cand for cand in jp_fonts if CQV2._font_supports_text(cand, txt)), jp_fonts[0])
    fo = CQV2._get_font(fp, fs)

    bg = int(rng.integers(236, 255))
    ring_g = int(rng.integers(95, 175))
    fg = int(rng.integers(65, 145))
    dummy = Image.new("L", (16, 16), bg)
    bb = ImageDraw.Draw(dummy).textbbox((0, 0), txt, font=fo)
    tw = max(12, bb[2] - bb[0])
    th = max(10, bb[3] - bb[1])
    diam = max(tw, th) + int(rng.integers(12, 22))
    w_im = diam + int(rng.integers(10, 26))
    h_im = max(24, th + int(rng.integers(10, 18)))

    im = Image.new("L", (w_im, h_im), bg)
    tx = (w_im - tw) // 2 - bb[0]
    ty = (h_im - th) // 2 - bb[1]
    ImageDraw.Draw(im).text((tx, ty), txt, fill=fg, font=fo)
    arr = np.asarray(im, dtype=np.uint8).copy()
    cv2.circle(arr, (w_im // 2, h_im // 2), diam // 2, ring_g, int(rng.choice([1, 2])), lineType=cv2.LINE_AA)
    if rng.random() < 0.55:
        y_line = int(np.clip(ty + bb[1] - 2 if rng.random() < 0.5 else ty + bb[3] + 2, 1, h_im - 2))
        cv2.line(arr, (max(2, w_im // 2 - diam // 2 + 2), y_line), (min(w_im - 3, w_im // 2 + diam // 2 - 2), y_line), ring_g, 1)

    arr = np.clip(arr.astype(np.float32) + rng.normal(0.0, 2.2, size=arr.shape), 0, 255).astype(np.uint8)
    crop32 = _finish(_polar(arr, "color"))
    min_w_ctc = max(24, 4 * len(ids) + 10)
    if crop32.shape[1] < min_w_ctc:
        crop32 = cv2.resize(crop32, (min_w_ctc, 32), interpolation=cv2.INTER_CUBIC)
    return crop32, txt, ids


def _render_small_or_crushed_crop(
    rng: np.random.Generator,
    c2i: Dict[str, int],
    jp_fonts: List[str],
    gothic_fonts: List[str],
    force_mode: str = "",
) -> Tuple[np.ndarray, str, List[int]]:
    """Synthesize 7-12px micro text, FAX bilevel counter-crush, ink-bleed, defocus+JPEG, or circled-glyph lines."""
    modes = ("micro_aa", "fax_bilevel", "ink_bleed", "jpeg_defocus", "circled_mix")
    mode = force_mode if force_mode else str(rng.choice(modes, p=[0.25, 0.21, 0.19, 0.16, 0.19]))

    want_circ = mode == "circled_mix" or (rng.random() < 0.30)
    txt = _build_disjoint_crush_text(rng, c2i, want_circled=want_circ)
    ids = [c2i[c] for c in txt]

    if mode == "micro_aa":
        fs = int(rng.choice([7, 7, 8, 8, 9, 9, 10, 11, 12]))
    elif mode in ("fax_bilevel", "ink_bleed", "jpeg_defocus"):
        fs = int(rng.integers(10, 18))
    else:
        fs = int(rng.integers(10, 23))

    pool = jp_fonts if rng.random() < 0.65 else gothic_fonts
    fp = None
    for idx in rng.permutation(len(pool)):
        cand = pool[int(idx)]
        if CQV2._font_supports_text(cand, txt):
            fp = cand
            break
    if fp is None:
        fp = next((cand for cand in jp_fonts if CQV2._font_supports_text(cand, txt)), jp_fonts[0])
    fo = CQV2._get_font(fp, fs)

    bg = int(rng.integers(236, 254))
    ink = int(rng.integers(10, 48))
    sw = 1 if (mode in ("ink_bleed", "circled_mix") and fs >= 13 and rng.random() < 0.35) else 0
    pad_x = max(3, int(round(fs * rng.uniform(0.35, 0.60))))
    pad_y = max(2, int(round(fs * rng.uniform(0.16, 0.30))))

    dummy = Image.new("L", (16, 16), bg)
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), txt, font=fo, stroke_width=sw)
    tw = max(8, bbox[2] - bbox[0])
    th = max(6, bbox[3] - bbox[1])
    im = Image.new("L", (tw + 2 * pad_x, th + 2 * pad_y), bg)
    ImageDraw.Draw(im).text((pad_x - bbox[0], pad_y - bbox[1]), txt, fill=ink, font=fo, stroke_width=sw, stroke_fill=ink)
    arr = np.asarray(im, dtype=np.uint8)

    sub_mode = mode
    if mode == "circled_mix":
        sub_mode = str(rng.choice(["clean_aa", "micro_aa", "ink_bleed", "fax_bilevel", "jpeg_defocus"], p=[0.36, 0.18, 0.18, 0.16, 0.12]))

    af = arr.astype(np.float32)
    if sub_mode == "ink_bleed":
        sig = float(rng.uniform(0.60, 0.92))
        gam = float(rng.uniform(1.60, 2.12))
        bl = cv2.GaussianBlur(af, (0, 0), sig)
        arr = np.clip(np.power(np.clip(bl / max(float(bg), 200.0), 0.0, 1.0), gam) * float(bg), 0, 255).astype(np.uint8)
    elif sub_mode == "fax_bilevel":
        sig = float(rng.uniform(0.48, 0.78))
        bl = cv2.GaussianBlur(af, (0, 0), sig)
        thr = float(ink) + float(bg - ink) * float(rng.uniform(0.56, 0.77))
        b_u8 = np.where(bl < thr, float(rng.integers(10, 28)), float(bg)).astype(np.uint8)
        if rng.random() < 0.40:
            b_u8 = cv2.GaussianBlur(b_u8, (0, 0), float(rng.uniform(0.28, 0.52)))
        arr = b_u8
    elif sub_mode == "jpeg_defocus":
        sig = float(rng.uniform(0.68, 1.02))
        bl_u8 = np.clip(cv2.GaussianBlur(af, (0, 0), sig), 0, 255).astype(np.uint8)
        q_jpg = int(rng.integers(18, 33))
        ok, enc = cv2.imencode(".jpg", bl_u8, [cv2.IMWRITE_JPEG_QUALITY, q_jpg])
        arr = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE) if ok else bl_u8
    else:
        # clean_aa / micro_aa: optional mild contrast dilution or JPEG scan noise
        if rng.random() < 0.28:
            f_lo = float(rng.uniform(60.0, 145.0))
            arr = np.clip(f_lo + (af / 255.0) * (float(bg) - f_lo), 0, 255).astype(np.uint8)
        if rng.random() < 0.35:
            ok, enc = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(42, 85))])
            if ok:
                arr = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    if rng.random() < 0.35 and arr.shape[0] >= 10:
        ang = float(rng.uniform(-1.5, 1.5))
        h0, w0 = arr.shape
        M = cv2.getRotationMatrix2D((w0 * 0.5, h0 * 0.5), ang, 1.0)
        arr = cv2.warpAffine(arr, M, (w0, h0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

    crop32 = _finish(_polar(arr, "color"))
    min_w_ctc = max(24, 4 * len(ids) + 8)
    if crop32.shape[1] < min_w_ctc:
        crop32 = cv2.resize(crop32, (min_w_ctc, 32), interpolation=cv2.INTER_CUBIC)
    return crop32, txt, ids


def _warmstart_circled_head_rows(
    W_base: np.ndarray,
    b_base: np.ndarray,
    chars: str,
    bias_lift: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
    """Non-destructive warm-start for `①`..`⑳` head rows.

    Preserves the pretrained `W_base[circ_rows]` directions verbatim (avoiding ridge collisions on low-logit
    JIS-2 kanji such as `憑` and guaranteeing 100% Step-0 prediction identity on clean text) while applying a
    bounded `+10.0` bias lift (leaving `z_circ - z_noncirc <= -9.3` on digits/kanji/seals and `-5..-6` on `①..⑳`)
    so CTC gradients flow immediately from Step 1.
    """
    W_out = W_base.astype(np.float32, copy=True)
    b_out = b_base.astype(np.float32, copy=True)
    circ_rows: List[int] = []
    non_circ_rows: List[int] = [0]
    for i, ch in enumerate(chars):
        r_idx = i + 1
        if ch in CIRCLED_SET:
            circ_rows.append(r_idx)
        else:
            non_circ_rows.append(r_idx)
    if circ_rows and bias_lift != 0.0:
        b_out[circ_rows] = np.minimum(b_out[circ_rows] + np.float32(bias_lift), np.float32(-5.5))
    return W_out, b_out, sorted(non_circ_rows), sorted(circ_rows)


def _build_trainable_g4_qnet(qdq_dir: str, fp32_template_onnx: str, work_dir: str, dev: str):
    """Reconstruct `models/g4_clean_qat_int8` 1-to-1 into a trainable `CQ.QATBodyNet` + QDQ export metadata."""
    os.makedirs(work_dir, exist_ok=True)
    m_qdq = onnx.load(os.path.join(qdq_dir, "line_body.onnx"))
    m_fp32 = onnx.load(fp32_template_onnx)
    md = {p.key: p.value for p in m_qdq.metadata_props}
    h_npz = np.load(os.path.join(qdq_dir, "line_head.npz"))
    tau_orig = float(md.get("tau", h_npz["tau"]))

    inits_q = {i.name: nh.to_array(i) for i in m_qdq.graph.initializer}
    dq_map: Dict[str, np.ndarray] = {}
    for n in m_qdq.graph.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in inits_q:
            x = inits_q[n.input[0]].astype(np.float32)
            sc = inits_q[n.input[1]].astype(np.float32)
            zp = (
                inits_q[n.input[2]].astype(np.float32)
                if len(n.input) > 2 and n.input[2] in inits_q
                else np.zeros_like(sc)
            )
            axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
            if sc.ndim == 1 and x.ndim > 1:
                shape = [1] * x.ndim
                shape[axis] = -1
                sc = sc.reshape(shape)
                zp = zp.reshape(shape)
            dq_map[n.output[0]] = (x - zp) * sc

    convs_q = [n for n in m_qdq.graph.node if n.op_type == "Conv"]
    convs_f = [n for n in m_fp32.graph.node if n.op_type == "Conv"]
    assert len(convs_q) == len(convs_f)
    for cq, cf in zip(convs_q, convs_f):
        wq = dq_map[cq.input[1]] if cq.input[1] in dq_map else inits_q[cq.input[1]].astype(np.float32)
        bq = (
            dq_map[cq.input[2]]
            if (len(cq.input) > 2 and cq.input[2] in dq_map)
            else (inits_q[cq.input[2]].astype(np.float32) if len(cq.input) > 2 else None)
        )
        for init in m_fp32.graph.initializer:
            if init.name == cf.input[1]:
                init.CopyFrom(nh.from_array(wq.astype(np.float32), name=init.name))
            elif bq is not None and len(cf.input) > 2 and init.name == cf.input[2]:
                init.CopyFrom(nh.from_array(bq.astype(np.float32), name=init.name))

    deq_p = os.path.join(work_dir, "_g4_deq.onnx")
    pre_p = os.path.join(work_dir, "_g4_pre.onnx")
    onnx.save(m_fp32, deq_p)
    nodes_to_exclude, q_act, q_wt = CQ.discover_qdq_targets(deq_p, pre_p)
    qnet = CQ.QATBodyNet(pre_p, q_act, q_wt).to(dev)
    for n in m_qdq.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] in qnet.q_act_map:
            sk = qnet.q_act_map[n.input[0]]
            sc = float(inits_q[n.input[1]].reshape(-1)[0])
            zp = float(inits_q[n.input[2]].reshape(-1)[0])
            fq = qnet.act_fq[sk]
            fq.min_val.fill_(-zp * sc)
            fq.max_val.fill_((255.0 - zp) * sc)
            fq.inited.fill_(1)
            fq.frozen.fill_(1)
    for p in qnet.gate.parameters():
        p.requires_grad_(False)
    return qnet, pre_p, deq_p, nodes_to_exclude, h_npz["W"].astype(np.float32), h_npz["b"].astype(np.float32), tau_orig


def _edit_sim_fast(a: str, b: str) -> float:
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


def train_crush_v3(
    out_root: str,
    base_g4_dir: str = "models/g4_clean_qat_int8",
    g4_fp32_template: str = "models/g4_clean/line_body.onnx",
    base_lite_dir: str = "models/g3f_clean_lite_p70",
    det_onnx: str = "models/d4_clean/det.onnx",
    g4_steps: int = 2600,
    lite_steps: int = 3000,
    lite_qat_steps: int = 1800,
    bs_clean: int = 24,
    bs_crush: int = 24,
    bs_replay: int = 24,
    bs_blank: int = 8,
    seed: int = 20261214,
) -> Dict[str, object]:
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.calibrate import TensorData, TensorsData
    from onnxruntime.quantization.qdq_quantizer import QDQQuantizer

    CS.verify_clean_lineage()
    os.makedirs(out_root, exist_ok=True)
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
    if not jp_font_paths:
        jp_font_paths = sorted(
            str(p) for p in pathlib.Path(font_dir).iterdir() if p.suffix.lower() in (".ttf", ".otf")
        )
    gothic_paths = [p for p in jp_font_paths if any(g in os.path.basename(p) for g in CS._GOTHIC_FONT_SUBSTRS)] or jp_font_paths

    b_g4 = os.path.join(HERE, base_g4_dir) if not os.path.isabs(base_g4_dir) else base_g4_dir
    t_tmpl = os.path.join(HERE, g4_fp32_template) if not os.path.isabs(g4_fp32_template) else g4_fp32_template
    b_lite = os.path.join(HERE, base_lite_dir) if not os.path.isabs(base_lite_dir) else base_lite_dir
    d_path = os.path.join(HERE, det_onnx) if not os.path.isabs(det_onnx) else det_onnx

    anchor_teacher = CLV2.ExactQDQTeacher(b_g4, t_tmpl, dev)
    chars = anchor_teacher.chars
    CS.set_clean_charset("clean_v3")
    S.CHARS = chars
    S.C2I = {c: i + 1 for i, c in enumerate(chars)}
    S.KEEPSET = set(chars) - {S.OTHER}
    c2i = S.C2I

    print(
        f"[Crush-v3] Device={dev} | Vocab={len(chars)} | Fonts={len(jp_font_paths)} | "
        f"Steps: g4={g4_steps}, lite_fp32={lite_steps}, lite_qat={lite_qat_steps}",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    real_crops = list(CQV2._harvest_demo_detector_crops(d_path))
    val_syn = sorted(
        [_sample_noncircled_clean_line(rng, p_code=0.45) for _ in range(120)],
        key=lambda x: x[0].shape[1],
    )
    val_o0 = sorted(
        [CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.25, p_o0_font=0.8) for _ in range(64)],
        key=lambda x: x[0].shape[1],
    )
    val_real = sorted(real_crops[:200], key=lambda x: x[0].shape[1]) if real_crops else val_syn[:100]

    replay_regimes = (
        "audit_oov",
        "radical_dense",
        "labial_small",
        "faint_cjk_ascii",
        "border_neg_no_i",
        "skew_seal_long",
        "lite_table_homoglyph",
        "hanko_circle_kanji",
    )
    replay_probs = np.array([0.24, 0.16, 0.13, 0.14, 0.10, 0.08, 0.09, 0.06], dtype=np.float64)
    replay_probs /= replay_probs.sum()

    def sample_replay_regime(r_gen: np.random.Generator) -> str:
        return str(replay_regimes[int(r_gen.choice(len(replay_regimes), p=replay_probs))])

    def render_replay(r_gen: np.random.Generator, reg: str) -> Tuple[np.ndarray, str, List[int]]:
        if reg == "lite_table_homoglyph":
            return CLV2._render_lite_table_homoglyph_crop(r_gen, c2i, jp_font_paths, gothic_paths)
        if reg == "hanko_circle_kanji":
            return _render_hanko_circle_crop(r_gen, c2i, jp_font_paths)
        return CQV2._render_regime_crop(r_gen, reg, c2i, jp_font_paths, gothic_paths)

    rng_v = np.random.default_rng(seed + 555)
    val_replay = [render_replay(rng_v, sample_replay_regime(rng_v)) for _ in range(128)]
    crush_val_modes = ("micro_aa", "fax_bilevel", "ink_bleed", "jpeg_defocus", "circled_mix")
    val_crush = [_render_small_or_crushed_crop(rng_v, c2i, jp_font_paths, gothic_paths, force_mode=crush_val_modes[i % 5]) for i in range(120)]
    val_blank = [CLV2._render_blank_or_border_crop(rng_v) for _ in range(32)]

    @torch.no_grad()
    def anchor_decode(pool_items: List[Tuple[np.ndarray, str]]) -> List[str]:
        preds: List[str] = []
        for i in range(0, len(pool_items), 32):
            x, _, ws = CL.collate(pool_items[i : i + 32])
            _, lg = anchor_teacher(x.to(dev))
            preds.extend(CL.decode(lg.transpose(1, 2), ws, chars, stride=2))
        return preds

    ref_real = anchor_decode(val_real)

    # Shared buffers continually refreshed during training
    clean_buffer: List[Tuple[np.ndarray, str]] = (
        list(real_crops)
        + list(val_syn)
        + list(val_o0)
        + [(CLV2._render_blank_or_border_crop(rng), "") for _ in range(40)]
    )
    # Guaranteed non-circled synthetic buffer for `loss_circ_quiet` (never includes unlabeled demo crops)
    noncirc_quiet_buffer: List[Tuple[np.ndarray, str]] = (
        list(val_syn)
        + list(val_o0)
        + [(a, t) for a, t, _ in val_replay]
        + [(CLV2._render_blank_or_border_crop(rng), "") for _ in range(32)]
    )
    crush_buffer: List[Tuple[np.ndarray, str, List[int]]] = [
        _render_small_or_crushed_crop(rng, c2i, jp_font_paths, gothic_paths)
        for _ in range(min(384, max(64, bs_crush * 5)))
    ]
    replay_buffer: List[Tuple[np.ndarray, str, List[int]]] = [
        render_replay(rng, sample_replay_regime(rng))
        for _ in range(min(384, max(64, bs_replay * 5)))
    ]
    blank_buffer: List[np.ndarray] = [CLV2._render_blank_or_border_crop(rng) for _ in range(96)]

    ctc_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    # =========================================================================
    # STAGE 1: QAT Curriculum Fine-Tune of `commercial` (`g4_clean_qat_int8`)
    # =========================================================================
    out_g4_dir = os.path.join(out_root, "g4_clean_qat_int8")
    os.makedirs(out_g4_dir, exist_ok=True)
    qnet_g4, pre_g4, deq_g4, excl_g4, W_g4_base, b_g4_base, tau_g4_orig = _build_trainable_g4_qnet(
        b_g4, t_tmpl, out_g4_dir, dev
    )

    W_g4_init, b_g4_init, nc_rows, circ_rows = _warmstart_circled_head_rows(
        W_g4_base, b_g4_base, chars, bias_lift=10.0
    )
    nc_idx_t = torch.tensor(nc_rows, dtype=torch.long, device=dev)
    circ_idx_t = torch.tensor(circ_rows, dtype=torch.long, device=dev)
    n_total_rows = len(chars) + 1
    g4_dim = W_g4_init.shape[1]

    W_g4_nc = nn.Parameter(torch.from_numpy(W_g4_init[nc_rows].copy()).to(dev), requires_grad=True)
    b_g4_nc = nn.Parameter(torch.from_numpy(b_g4_init[nc_rows].copy()).to(dev), requires_grad=True)
    W_g4_ci = nn.Parameter(torch.from_numpy(W_g4_init[circ_rows].copy()).to(dev), requires_grad=True)
    b_g4_ci = nn.Parameter(torch.from_numpy(b_g4_init[circ_rows].copy()).to(dev), requires_grad=True)
    W_g4_nc_anc = W_g4_nc.detach().clone()
    b_g4_nc_anc = b_g4_nc.detach().clone()
    _rare_jis2_chars = "憑稟閾毀瑕疵竄齟齬忖謳捏乖"
    _nc_row_to_pos = {r: idx for idx, r in enumerate(nc_rows)}
    rare_nc_pos_t = torch.tensor(
        [_nc_row_to_pos[c2i[c]] for c in _rare_jis2_chars if c in c2i and c2i[c] in _nc_row_to_pos],
        dtype=torch.long,
        device=dev,
    )
    rare_full_idx_t = torch.tensor(
        [c2i[c] for c in _rare_jis2_chars if c in c2i],
        dtype=torch.long,
        device=dev,
    )

    def assemble_g4_head(wnc=W_g4_nc, bnc=b_g4_nc, wci=W_g4_ci, bci=b_g4_ci) -> Tuple[torch.Tensor, torch.Tensor]:
        Wf = wnc.new_empty((n_total_rows, g4_dim))
        bf = bnc.new_empty((n_total_rows,))
        Wf.index_copy_(0, nc_idx_t, wnc)
        bf.index_copy_(0, nc_idx_t, bnc)
        if len(circ_rows) > 0:
            Wf.index_copy_(0, circ_idx_t, wci)
            bf.index_copy_(0, circ_idx_t, bci)
        return Wf, bf

    @torch.no_grad()
    def eval_feat_model(feat_fn, hW: torch.Tensor, hb: torch.Tensor, ref_r: List[str]) -> Tuple[float, float, float, float]:
        pr_r, pr_rep, pr_cr, pr_bk = [], [], [], []
        for i in range(0, len(val_real), 32):
            x, _, ws = CL.collate(val_real[i : i + 32])
            f = feat_fn(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            pr_r.extend(CL.decode(lg, ws, chars, stride=2))
        for i in range(0, len(val_replay), 32):
            sub = val_replay[i : i + 32]
            x, ws, _, _ = CQV2._collate_hard(sub)
            f = feat_fn(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            pr_rep.extend(CL.decode(lg, ws, chars, stride=2))
        for i in range(0, len(val_crush), 32):
            sub = val_crush[i : i + 32]
            x, ws, _, _ = CQV2._collate_hard(sub)
            f = feat_fn(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            pr_cr.extend(CL.decode(lg, ws, chars, stride=2))
        x_b, _, ws_b = CL.collate([(b, "") for b in val_blank])
        f_b = feat_fn(x_b.to(dev)).float()
        lg_b = (f_b.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
        pr_bk.extend(CL.decode(lg_b, ws_b, chars, stride=2))

        ag_r = float(np.mean([p == r for p, r in zip(pr_r, ref_r)]))
        rep_sim = float(np.mean([_edit_sim_fast(p, it[1]) for p, it in zip(pr_rep, val_replay)]))
        cr_sim = float(np.mean([_edit_sim_fast(p, it[1]) for p, it in zip(pr_cr, val_crush)]))
        bk_ok = float(np.mean([p == "" for p in pr_bk]))
        return ag_r, rep_sim, cr_sim, bk_ok

    qnet_g4.eval()
    g4_W0, g4_b0 = assemble_g4_head()
    g4_ag0, g4_rp0, g4_cr0, g4_bk0 = eval_feat_model(qnet_g4.feat, g4_W0, g4_b0, ref_real)
    print(
        f"[Crush-v3 G4 Step 0] agree_real={g4_ag0:.4f} replay_sim={g4_rp0:.4f} crush_sim={g4_cr0:.4f} blank={g4_bk0:.3f}",
        flush=True,
    )

    best_g4 = {
        "net": copy.deepcopy(qnet_g4.state_dict()),
        "W": g4_W0.detach().cpu(),
        "b": g4_b0.detach().cpu(),
    }
    best_g4_sc = g4_ag0 + 0.65 * g4_rp0 + 0.55 * g4_cr0 + 0.15 * g4_bk0

    if g4_steps > 0:
        # Freeze early 50% spatial conv blocks (matching commercial_qat_v2) so clean INT8 quantization buckets stay rock-steady
        g4_keys = [k for k, p in qnet_g4.P.items() if p.requires_grad]
        for k in g4_keys[: int(round(len(g4_keys) * 0.50))]:
            qnet_g4.P[k].requires_grad_(False)
        if g4_steps >= 200:
            for m_fq in qnet_g4.act_fq.values():
                m_fq.frozen.fill_(0)

        g4_dec = [p for p in qnet_g4.P.values() if p.requires_grad and p.dim() > 1]
        g4_nod = [p for p in qnet_g4.P.values() if p.requires_grad and p.dim() <= 1]
        opt_g4 = torch.optim.AdamW(
            [
                {"params": g4_dec, "lr": 2.4e-5, "weight_decay": 1e-5},
                {"params": g4_nod, "lr": 2.4e-5, "weight_decay": 0.0},
                {"params": [W_g4_nc, b_g4_nc], "lr": 5.5e-5, "weight_decay": 0.0},
                {"params": [W_g4_ci, b_g4_ci], "lr": 1.4e-3, "weight_decay": 0.0},
            ]
        )
        sch_g4 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g4, T_max=max(g4_steps, 1), eta_min=1e-6)

        ema_g4 = copy.deepcopy(qnet_g4).eval()
        ema_Wnc = W_g4_nc.detach().clone()
        ema_bnc = b_g4_nc.detach().clone()
        ema_Wci = W_g4_ci.detach().clone()
        ema_bci = b_g4_ci.detach().clone()

        freeze_at = max(1, int(g4_steps * 0.30))
        eval_ev = max(1, min(300, max(6, g4_steps // 5)))
        log_ev = max(1, min(200, max(4, g4_steps // 10)))
        t0 = time.time()
        qnet_g4.train()

        for step in range(1, g4_steps + 1):
            if step == freeze_at:
                qnet_g4.freeze_observers()
                if g4_steps >= 200:
                    best_g4_sc = -1.0

            for _ in range(3 if g4_steps >= 200 else 1):
                crush_buffer[int(rng.integers(len(crush_buffer)))] = _render_small_or_crushed_crop(
                    rng, c2i, jp_font_paths, gothic_paths
                )
            for _ in range(2 if g4_steps >= 200 else 1):
                new_rp = render_replay(rng, sample_replay_regime(rng))
                replay_buffer[int(rng.integers(len(replay_buffer)))] = new_rp
                noncirc_quiet_buffer[int(rng.integers(len(noncirc_quiet_buffer)))] = (new_rp[0], new_rp[1])
            if step % 2 == 0:
                blank_buffer[int(rng.integers(len(blank_buffer)))] = CLV2._render_blank_or_border_crop(rng)
            if step % 5 == 0:
                nc_line = _sample_noncircled_clean_line(rng, p_code=0.45)
                noncirc_quiet_buffer[int(rng.integers(len(noncirc_quiet_buffer)))] = nc_line

            # 1. Clean Anchor Distillation (masking out 20 circled classes so old 1..20 bias does not suppress ①..⑳)
            c_batch = [clean_buffer[int(rng.integers(len(clean_buffer)))] for _ in range(bs_clean)]
            x_c, _, ws_c = CL.collate(c_batch)
            x_c = x_c.to(dev, non_blocking=True)
            ws_c = ws_c.to(dev)
            with torch.no_grad():
                fT_c, lgT_c = anchor_teacher(x_c)
            fS_c = qnet_g4.feat(x_c).float()
            hW_cur, hb_cur = assemble_g4_head()
            lgS_c = fS_c.transpose(1, 2) @ hW_cur.T + hb_cur

            Tn_c = fS_c.shape[2]
            nv_c = torch.clamp((ws_c * Tn_c + x_c.shape[3] - 1) // x_c.shape[3] + 1, max=Tn_c)
            m_c = torch.arange(Tn_c, device=dev)[None] < nv_c[:, None]

            lgT_nc = lgT_c[m_c][:, nc_idx_t]
            lgS_nc = lgS_c[m_c][:, nc_idx_t]
            t_top = lgT_nc.argmax(-1)
            w_tok = torch.where(t_top > 0, 2.2, 1.0)
            loss_kl = (F.kl_div(F.log_softmax(lgS_nc, dim=-1), F.softmax(lgT_nc, dim=-1), reduction="none").sum(-1) * w_tok).sum() / w_tok.sum().clamp(min=1.0)

            denom_c = (fT_c**2).mean(1)[m_c].mean().clamp(min=1e-6)
            loss_mse = ((fS_c - fT_c) ** 2).mean(1)[m_c].mean() / denom_c

            # 2. Small (7-12px) + Crushed + Circled Ground-Truth CTC
            cr_batch = [crush_buffer[int(rng.integers(len(crush_buffer)))] for _ in range(bs_crush)]
            x_cr, ws_cr, ft_cr, tl_cr = CQV2._collate_hard(cr_batch)
            x_cr, ws_cr = x_cr.to(dev, non_blocking=True), ws_cr.to(dev)
            fS_cr = qnet_g4.feat(x_cr).float()
            lgS_cr = fS_cr.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_cr = fS_cr.shape[2]
            il_cr = torch.clamp((ws_cr * Tn_cr + x_cr.shape[3] - 1) // x_cr.shape[3] + 1, max=Tn_cr)
            loss_ctc_crush = ctc_fn(F.log_softmax(lgS_cr, dim=-1).transpose(0, 1), ft_cr.to(dev), il_cr, tl_cr.to(dev))

            m_cr = torch.arange(Tn_cr, device=dev)[None] < il_cr[:, None]
            loss_no_tofu = (F.relu(lgS_cr[m_cr][:, -1] - (lgS_cr[m_cr][:, :-1].detach().amax(dim=-1) - 2.0)) ** 2).mean()

            # 3. Clean Hard Replay CTC (guaranteed non-circled -> also enforces `loss_circ_quiet`) + gentle Blank Anchor
            rp_batch = [replay_buffer[int(rng.integers(len(replay_buffer)))] for _ in range(bs_replay)]
            x_rp, ws_rp, ft_rp, tl_rp = CQV2._collate_hard(rp_batch)
            x_rp, ws_rp = x_rp.to(dev, non_blocking=True), ws_rp.to(dev)
            fS_rp = qnet_g4.feat(x_rp).float()
            lgS_rp = fS_rp.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_rp = fS_rp.shape[2]
            il_rp = torch.clamp((ws_rp * Tn_rp + x_rp.shape[3] - 1) // x_rp.shape[3] + 1, max=Tn_rp)
            loss_ctc_rep = ctc_fn(F.log_softmax(lgS_rp, dim=-1).transpose(0, 1), ft_rp.to(dev), il_rp, tl_rp.to(dev))

            # Keep circled rows strictly quiet on guaranteed non-circled synthetic frames (digits, kanji, hanko circles)
            q_batch = [noncirc_quiet_buffer[int(rng.integers(len(noncirc_quiet_buffer)))] for _ in range(max(8, bs_clean // 2))]
            x_q, _, ws_q = CL.collate(q_batch)
            x_q = x_q.to(dev, non_blocking=True)
            fS_q = qnet_g4.feat(x_q).float()
            lgS_q = fS_q.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_q = fS_q.shape[2]
            nv_q = torch.clamp((ws_q.to(dev) * Tn_q + x_q.shape[3] - 1) // x_q.shape[3] + 1, max=Tn_q)
            m_q = torch.arange(Tn_q, device=dev)[None] < nv_q[:, None]
            lg_qv = torch.cat([lgS_q[m_q], lgS_rp[torch.arange(Tn_rp, device=dev)[None] < il_rp[:, None]]], dim=0)
            max_nc_v = lg_qv[:, nc_idx_t[:-1]].detach().amax(dim=-1)
            max_ci_v = lg_qv[:, circ_idx_t].amax(dim=-1)
            loss_circ_quiet = (F.relu(max_ci_v - (max_nc_v - 3.8)) ** 2).mean()

            bk_batch = [(blank_buffer[int(rng.integers(len(blank_buffer)))], "") for _ in range(bs_blank)]
            x_b, _, ws_b = CL.collate(bk_batch)
            x_b = x_b.to(dev, non_blocking=True)
            fS_b = qnet_g4.feat(x_b).float()
            lgS_b = fS_b.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_b = fS_b.shape[2]
            nv_b = torch.clamp((ws_b.to(dev) * Tn_b + x_b.shape[3] - 1) // x_b.shape[3] + 1, max=Tn_b)
            m_b = torch.arange(Tn_b, device=dev)[None] < nv_b[:, None]
            lg_bv = lgS_b[m_b]
            loss_blank = F.cross_entropy(lg_bv, torch.zeros(lg_bv.shape[0], dtype=torch.long, device=dev))

            loss_anc = ((W_g4_nc - W_g4_nc_anc) ** 2).mean() + 0.2 * ((b_g4_nc - b_g4_nc_anc) ** 2).mean()
            loss_anc_rare = (
                ((W_g4_nc[rare_nc_pos_t] - W_g4_nc_anc[rare_nc_pos_t]) ** 2).mean()
                + 0.2 * ((b_g4_nc[rare_nc_pos_t] - b_g4_nc_anc[rare_nc_pos_t]) ** 2).mean()
                if len(rare_nc_pos_t) > 0
                else loss_anc.new_zeros(())
            )
            loss = (
                3.0 * loss_kl
                + 1.8 * loss_mse
                + 0.65 * loss_circ_quiet
                + 0.72 * loss_ctc_crush
                + 0.65 * loss_ctc_rep
                + 0.22 * loss_no_tofu
                + 0.06 * loss_blank
                + 2.5e-2 * loss_anc
                + 2.5e-1 * loss_anc_rare
            )

            opt_g4.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in qnet_g4.parameters() if p.requires_grad] + [W_g4_nc, b_g4_nc, W_g4_ci, b_g4_ci],
                2.0,
            )
            opt_g4.step()
            sch_g4.step()

            d_ema = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pa, pb in zip(ema_g4.parameters(), qnet_g4.parameters()):
                    if pa.is_floating_point():
                        pa.lerp_(pb, 1.0 - d_ema)
                for ba, bb in zip(ema_g4.buffers(), qnet_g4.buffers()):
                    ba.copy_(bb)
                ema_Wnc.lerp_(W_g4_nc, 1.0 - d_ema)
                ema_bnc.lerp_(b_g4_nc, 1.0 - d_ema)
                ema_Wci.lerp_(W_g4_ci, 1.0 - d_ema)
                ema_bci.lerp_(b_g4_ci, 1.0 - d_ema)

            if step % log_ev == 0 or step == g4_steps:
                print(
                    f"[Crush-v3 G4 step {step:4d}/{g4_steps}] kl={loss_kl.item():.4f} ctc_crush={loss_ctc_crush.item():.4f} "
                    f"ctc_rep={loss_ctc_rep.item():.4f} blank={loss_blank.item():.4f} ({step/max(time.time()-t0, 1e-6):.1f} it/s)",
                    flush=True,
                )

            if step % eval_ev == 0 or step == g4_steps:
                qnet_g4.eval()
                eW, eb = assemble_g4_head(ema_Wnc, ema_bnc, ema_Wci, ema_bci)
                er, erp, ecr, ebk = eval_feat_model(ema_g4.feat, eW, eb, ref_real)
                cW, cb = assemble_g4_head()
                rr, rrp, rcr, rbk = eval_feat_model(qnet_g4.feat, cW, cb, ref_real)
                qnet_g4.train()
                sc_e = er + 0.65 * erp + 0.55 * ecr + 0.15 * ebk
                sc_r = rr + 0.65 * rrp + 0.55 * rcr + 0.15 * rbk
                print(
                    f"  g4 val ema: agree={er:.4f} rep={erp:.4f} crush={ecr:.4f} blank={ebk:.3f} | "
                    f"raw: agree={rr:.4f} rep={rrp:.4f} crush={rcr:.4f} blank={rbk:.3f}",
                    flush=True,
                )
                if g4_steps < 200 or step >= freeze_at:
                    for c_sc, c_ag, c_net, c_W, c_b, tag in (
                        (sc_e, er, ema_g4, eW, eb, "ema"),
                        (sc_r, rr, qnet_g4, cW, cb, "raw"),
                    ):
                        if (g4_steps < 200 or c_ag >= 0.910) and c_sc >= best_g4_sc:
                            best_g4_sc = c_sc
                            best_g4 = {
                                "net": copy.deepcopy(c_net.state_dict()),
                                "W": c_W.detach().cpu(),
                                "b": c_b.detach().cpu(),
                            }
                            print(f"  -> new best G4 ({tag}, score={best_g4_sc:.4f})", flush=True)

    qnet_g4.load_state_dict(best_g4["net"])
    qnet_g4.eval()
    W_g4_np = best_g4["W"].numpy().astype(np.float32)
    b_g4_np = best_g4["b"].numpy().astype(np.float32)

    # Verify/adjust tau_g4 so small/crushed non-blank frames never get clipped by gate
    with torch.no_grad():
        g4_W_t = torch.from_numpy(W_g4_np).to(dev)
        g4_b_t = torch.from_numpy(b_g4_np).to(dev)
        zb_act_vals: List[np.ndarray] = []
        for pool_c in ([a for a, _ in val_real[:80]], [a for a, _, _ in val_crush[:80]]):
            for i in range(0, len(pool_c), 32):
                x, _, ws = CL.collate([(a, "") for a in pool_c[i : i + 32]])
                xd = x.to(dev)
                f = qnet_g4.feat(xd).float()
                zb = qnet_g4.gate(f)[:, 0].float()
                Tn = f.shape[2]
                nv = torch.clamp((ws.to(dev) * Tn + xd.shape[3] - 1) // xd.shape[3] + 1, max=Tn)
                m = torch.arange(Tn, device=dev)[None] < nv[:, None]
                nb = (f.transpose(1, 2) @ g4_W_t.T + g4_b_t).argmax(-1) > 0
                sel = m & nb
                if sel.any():
                    zb_act_vals.append(zb[sel].cpu().numpy())
        tau_g4 = tau_g4_orig
        if zb_act_vals:
            z_all = np.concatenate(zb_act_vals)
            q_lo = float(np.quantile(z_all, 0.0005)) - 0.35
            tau_g4 = float(np.clip(min(tau_g4_orig, q_lo), tau_g4_orig - 1.2, tau_g4_orig))

    np.savez(os.path.join(out_g4_dir, "line_head.npz"), W=W_g4_np, b=b_g4_np, tau=np.float32(tau_g4))
    open(os.path.join(out_g4_dir, "chars.txt"), "w", encoding="utf-8").write(chars)

    upd_g4 = os.path.join(out_g4_dir, "_g4_upd.onnx")
    CQ._write_updated_pre_onnx(pre_g4, qnet_g4, upd_g4)

    cal_pool_all = [a for a, _ in val_real] + [a for a, _, _ in val_crush[:64]] + [a for a, _, _ in val_replay[:48]] + blank_buffer[:16]
    cal_strips = []
    rng_cal = np.random.default_rng(19)
    for _ in range(32):
        batch = np.ones((16, 1, 32, 512), dtype=np.float32)
        for bi in range(16):
            pos = 0
            while pos < 496:
                c = cal_pool_all[int(rng_cal.integers(len(cal_pool_all)))]
                w = min(c.shape[1], 512 - pos)
                batch[bi, 0, :, pos : pos + w] = c[:, :w].astype(np.float32) / 255.0
                pos += w + 8
        cal_strips.append({"image": batch})

    class _CalReader(CalibrationDataReader):
        def __init__(self, items):
            self.items = iter(items)

        def get_next(self):
            return next(self.items, None)

    g4_cand_a = os.path.join(out_g4_dir, "_cand_a.onnx")
    g4_cand_b = os.path.join(out_g4_dir, "_cand_b.onnx")
    g4_onnx_p = os.path.join(out_g4_dir, "line_body.onnx")

    have_g4_a = False
    try:
        mp_u = onnx.load(upd_g4)
        all_t = {mp_u.graph.input[0].name} | {o for n in mp_u.graph.node for o in n.output if o}
        rmap = {k: TensorData(lowest=np.float32(0.0), highest=np.float32(10.0)) for k in all_t}
        for k, (lo, hi) in qnet_g4.get_act_ranges().items():
            rmap[k] = TensorData(lowest=np.float32(lo), highest=np.float32(hi))
        qzr = QDQQuantizer(
            mp_u,
            per_channel=True,
            reduce_range=False,
            weight_qType=QuantType.QInt8,
            activation_qType=QuantType.QUInt8,
            tensors_range=TensorsData(CalibrationMethod.MinMax, rmap),
            nodes_to_quantize=[],
            nodes_to_exclude=excl_g4,
            op_types_to_quantize=["Conv", "Relu"],
            extra_options={},
        )
        qzr.quantize_model()
        qzr.model.save_model_to_file(g4_cand_a)
        CQ._attach_meta(g4_cand_a, tau_g4)
        have_g4_a = True
    except Exception as exc:
        print(f"[Crush-v3 G4] Candidate A skipped: {exc}", flush=True)

    quantize_static(
        upd_g4,
        g4_cand_b,
        _CalReader(cal_strips),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "Relu"],
        nodes_to_exclude=excl_g4,
        calibrate_method=CalibrationMethod.MinMax,
    )
    CQ._attach_meta(g4_cand_b, tau_g4)

    val_real_crops = [a for a, _ in val_real]
    val_replay_crops = [a for a, _, _ in val_replay]
    val_crush_crops = [a for a, _, _ in val_crush]
    g4_best_tag, g4_best_sc, g4_best_ag, g4_best_cr, g4_best_bytes = "", -1.0, 0.0, 0.0, b""
    for tag, pc in ([("A_qat_exact", g4_cand_a)] if have_g4_a else []) + [("B_qat_minmax", g4_cand_b)]:
        shutil.copy2(pc, g4_onnx_p)
        rq = LineReader(g4_onnx_p, threads=4)
        pq_r, _ = rq(val_real_crops)
        pq_rp, _ = rq(val_replay_crops)
        pq_c, _ = rq(val_crush_crops)
        pq_b, _ = rq(val_blank)
        ag_r = float(np.mean([a == b for a, b in zip(ref_real, pq_r)]))
        rp_s = float(np.mean([_edit_sim_fast(p, it[1]) for p, it in zip(pq_rp, val_replay)]))
        cr_s = float(np.mean([_edit_sim_fast(p, it[1]) for p, it in zip(pq_c, val_crush)]))
        bk_s = float(np.mean([p == "" for p in pq_b]))
        sc = (10.0 if ag_r >= 0.915 else 0.0) + ag_r + 0.65 * rp_s + 0.55 * cr_s + 0.15 * bk_s
        print(
            f"  [G4 ORT Export {tag:14s}] agree_real={ag_r:.4f} rep_sim={rp_s:.4f} crush_sim={cr_s:.4f} blank={bk_s:.3f} "
            f"head_frac={rq.frac:.3f} size={os.path.getsize(g4_onnx_p)/1048576:.3f}MB",
            flush=True,
        )
        if sc > g4_best_sc:
            g4_best_sc, g4_best_ag, g4_best_cr, g4_best_tag = sc, ag_r, cr_s, tag
            g4_best_bytes = open(g4_onnx_p, "rb").read()

    open(g4_onnx_p, "wb").write(g4_best_bytes)
    for tmp in (deq_g4, pre_g4, upd_g4, g4_cand_a, g4_cand_b):
        if os.path.exists(tmp):
            os.remove(tmp)
    g4_mb = round(os.path.getsize(g4_onnx_p) / (1024 * 1024), 3)
    print(f"[Crush-v3 G4 DONE] winner={g4_best_tag} size={g4_mb:.3f}MB agree={g4_best_ag:.4f} crush_sim={g4_best_cr:.4f}", flush=True)

    # Free Stage-1 training graph & promote upgraded G4 to Teacher for Stage 2 & Stage 3!
    del qnet_g4
    if dev == "cuda":
        torch.cuda.empty_cache()

    upgraded_teacher = CLV2.ExactQDQTeacher(out_g4_dir, t_tmpl, dev)

    @torch.no_grad()
    def upg_decode(pool_items: List[Tuple[np.ndarray, str]]) -> List[str]:
        preds: List[str] = []
        for i in range(0, len(pool_items), 32):
            x, _, ws = CL.collate(pool_items[i : i + 32])
            _, lg = upgraded_teacher(x.to(dev))
            preds.extend(CL.decode(lg.transpose(1, 2), ws, chars, stride=2))
        return preds

    ref_upg_real = upg_decode(val_real)

    # =========================================================================
    # STAGE 2: Distill + Small/Crush Fine-Tune `commercial_lite` (`g3f_clean_lite_p70`)
    # =========================================================================
    stu_lite = CLV2._load_trainable_lite_student(os.path.join(b_lite, "line_body.onnx"), dev)
    h_lite_old = np.load(os.path.join(b_lite, "line_head.npz"))
    lite_chars_old = open(os.path.join(b_lite, "chars.txt"), encoding="utf-8").read().rstrip("\n")
    assert lite_chars_old == chars, f"Expected clean_v3 3459 chars in {b_lite}, got {len(lite_chars_old)}"

    W_l_init, b_l_init, l_nc_rows, l_ci_rows = _warmstart_circled_head_rows(
        h_lite_old["W"].astype(np.float32),
        h_lite_old["b"].astype(np.float32),
        chars,
        bias_lift=10.0,
    )
    lite_dim = W_l_init.shape[1]

    # Fit closed-form 192 -> 224 Ridge feature projection to upgraded_teacher
    with torch.no_grad():
        stu_lite.eval()
        xs_l, yt_l = [], []
        cal_proj = val_real[:96] + val_syn[:64] + [(a, t) for a, t, _ in val_crush[:64]]
        for i in range(0, len(cal_proj), 32):
            x, _, ws = CL.collate(cal_proj[i : i + 32])
            xd = x.to(dev)
            fS = stu_lite.feat(xd).float()
            fT, _ = upgraded_teacher(xd)
            Tn = fS.shape[2]
            nv = torch.clamp((ws.to(dev) * Tn + xd.shape[3] - 1) // xd.shape[3] + 1, max=Tn)
            m = torch.arange(Tn, device=dev)[None] < nv[:, None]
            xs_l.append(fS.transpose(1, 2)[m].cpu().numpy())
            yt_l.append(fT.transpose(1, 2)[m].cpu().numpy())
        XS = np.concatenate(xs_l, axis=0)
        YT = np.concatenate(yt_l, axis=0)
        XS_aug = np.concatenate([XS, np.ones((XS.shape[0], 1), np.float32)], axis=1)
        M_pr = np.linalg.solve(XS_aug.T @ XS_aug + 12.0 * np.eye(lite_dim + 1, dtype=np.float32), XS_aug.T @ YT)
        proj = nn.Linear(lite_dim, g4_dim, bias=True).to(dev)
        proj.weight.copy_(torch.from_numpy(M_pr[:-1].T.astype(np.float32)))
        proj.bias.copy_(torch.from_numpy(M_pr[-1].astype(np.float32)))

    W_l_nc = nn.Parameter(torch.from_numpy(W_l_init[l_nc_rows].copy()).to(dev), requires_grad=True)
    b_l_nc = nn.Parameter(torch.from_numpy(b_l_init[l_nc_rows].copy()).to(dev), requires_grad=True)
    W_l_ci = nn.Parameter(torch.from_numpy(W_l_init[l_ci_rows].copy()).to(dev), requires_grad=True)
    b_l_ci = nn.Parameter(torch.from_numpy(b_l_init[l_ci_rows].copy()).to(dev), requires_grad=True)
    W_l_nc_anc = W_l_nc.detach().clone()
    b_l_nc_anc = b_l_nc.detach().clone()

    def assemble_lite_head(wnc=W_l_nc, bnc=b_l_nc, wci=W_l_ci, bci=b_l_ci) -> Tuple[torch.Tensor, torch.Tensor]:
        Wf = wnc.new_empty((n_total_rows, lite_dim))
        bf = bnc.new_empty((n_total_rows,))
        Wf.index_copy_(0, nc_idx_t, wnc)
        bf.index_copy_(0, nc_idx_t, bnc)
        if len(l_ci_rows) > 0:
            Wf.index_copy_(0, circ_idx_t, wci)
            bf.index_copy_(0, circ_idx_t, bci)
        return Wf, bf

    l_W0, l_b0 = assemble_lite_head()
    l_ag0, l_rp0, l_cr0, l_bk0 = eval_feat_model(stu_lite.feat, l_W0, l_b0, ref_upg_real)
    print(
        f"[Crush-v3 Lite-FP32 Step 0] agree_teacher={l_ag0:.4f} replay_sim={l_rp0:.4f} crush_sim={l_cr0:.4f} blank={l_bk0:.3f}",
        flush=True,
    )
    best_lite = {
        "net": copy.deepcopy(stu_lite.state_dict()),
        "W": l_W0.detach().cpu(),
        "b": l_b0.detach().cpu(),
    }
    best_lite_sc = l_ag0 + 0.85 * l_rp0 + 0.50 * l_cr0 + 0.15 * l_bk0

    if lite_steps > 0:
        b_keys = list(stu_lite.body.P.keys())
        for pk in b_keys[: int(round(len(b_keys) * 0.45))]:
            stu_lite.body.P[pk].requires_grad_(False)
        l_dec = [p for p in stu_lite.body.P.values() if p.requires_grad and p.dim() > 1]
        l_nod = [p for p in stu_lite.body.P.values() if p.requires_grad and p.dim() <= 1]
        opt_l = torch.optim.AdamW(
            [
                {"params": l_dec, "lr": 5.0e-5, "weight_decay": 1e-5},
                {"params": l_nod, "lr": 5.0e-5, "weight_decay": 0.0},
                {"params": list(proj.parameters()), "lr": 2.5e-4, "weight_decay": 1e-5},
                {"params": [W_l_nc, b_l_nc], "lr": 8.0e-5, "weight_decay": 0.0},
                {"params": [W_l_ci, b_l_ci], "lr": 1.4e-3, "weight_decay": 0.0},
            ]
        )
        sch_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=max(lite_steps, 1), eta_min=8e-6)

        ema_l = copy.deepcopy(stu_lite).eval()
        ema_lWnc = W_l_nc.detach().clone()
        ema_lbnc = b_l_nc.detach().clone()
        ema_lWci = W_l_ci.detach().clone()
        ema_lbci = b_l_ci.detach().clone()

        eval_ev = max(1, min(350, max(6, lite_steps // 5)))
        log_ev = max(1, min(200, max(4, lite_steps // 10)))
        t0 = time.time()
        stu_lite.train()
        T_temp = 1.5

        for step in range(1, lite_steps + 1):
            for _ in range(3 if lite_steps >= 200 else 1):
                crush_buffer[int(rng.integers(len(crush_buffer)))] = _render_small_or_crushed_crop(
                    rng, c2i, jp_font_paths, gothic_paths
                )
            for _ in range(2 if lite_steps >= 200 else 1):
                new_rp = render_replay(rng, sample_replay_regime(rng))
                replay_buffer[int(rng.integers(len(replay_buffer)))] = new_rp
                noncirc_quiet_buffer[int(rng.integers(len(noncirc_quiet_buffer)))] = (new_rp[0], new_rp[1])
            if step % 2 == 0:
                blank_buffer[int(rng.integers(len(blank_buffer)))] = CLV2._render_blank_or_border_crop(rng)

            # 1. Full 3,460-class distillation from upgraded G4 Teacher on Clean Anchor Batch
            c_batch = [clean_buffer[int(rng.integers(len(clean_buffer)))] for _ in range(bs_clean)]
            x_c, _, ws_c = CL.collate(c_batch)
            x_c, ws_c = x_c.to(dev, non_blocking=True), ws_c.to(dev)
            with torch.no_grad():
                fT_c, lgT_c = upgraded_teacher(x_c)
            fS_c = stu_lite.feat(x_c).float()
            hW_cur, hb_cur = assemble_lite_head()
            lgS_c = fS_c.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_c = fS_c.shape[2]
            nv_c = torch.clamp((ws_c * Tn_c + x_c.shape[3] - 1) // x_c.shape[3] + 1, max=Tn_c)
            m_c = torch.arange(Tn_c, device=dev)[None] < nv_c[:, None]

            t_top = lgT_c[m_c].argmax(-1)
            not_tofu = (t_top != (n_total_rows - 1)).float()
            w_tok = torch.where(t_top > 0, 2.2, 1.0) * not_tofu
            tok_kl = F.kl_div(
                F.log_softmax(lgS_c[m_c] / T_temp, dim=-1),
                F.softmax(lgT_c[m_c] / T_temp, dim=-1),
                reduction="none",
            ).sum(-1) * (T_temp * T_temp)
            loss_kl = (tok_kl * w_tok).sum() / w_tok.sum().clamp(min=1.0)

            fS_p = proj(fS_c.transpose(1, 2)[m_c])
            fT_m = fT_c.transpose(1, 2)[m_c]
            loss_mse = ((fS_p - fT_m) ** 2).mean() / (fT_m**2).mean().clamp(min=1e-6)

            # 2. Small & Crushed Batch: Teacher KL + Ground-Truth CTC
            cr_batch = [crush_buffer[int(rng.integers(len(crush_buffer)))] for _ in range(bs_crush)]
            x_cr, ws_cr, ft_cr, tl_cr = CQV2._collate_hard(cr_batch)
            x_cr, ws_cr = x_cr.to(dev, non_blocking=True), ws_cr.to(dev)
            with torch.no_grad():
                _, lgT_cr = upgraded_teacher(x_cr)
            fS_cr = stu_lite.feat(x_cr).float()
            lgS_cr = fS_cr.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_cr = fS_cr.shape[2]
            il_cr = torch.clamp((ws_cr * Tn_cr + x_cr.shape[3] - 1) // x_cr.shape[3] + 1, max=Tn_cr)
            m_cr = torch.arange(Tn_cr, device=dev)[None] < il_cr[:, None]

            loss_kl_cr = F.kl_div(
                F.log_softmax(lgS_cr[m_cr] / T_temp, dim=-1),
                F.softmax(lgT_cr[m_cr] / T_temp, dim=-1),
                reduction="batchmean",
            ) * (T_temp * T_temp)
            loss_ctc_crush = ctc_fn(F.log_softmax(lgS_cr, dim=-1).transpose(0, 1), ft_cr.to(dev), il_cr, tl_cr.to(dev))
            loss_no_tofu = (F.relu(lgS_cr[m_cr][:, -1] - (lgS_cr[m_cr][:, :-1].detach().amax(dim=-1) - 2.0)) ** 2).mean()

            # 3. Clean Replay Hard Batch + Circled Quiet Margin + Blank/Border Negative
            rp_batch = [replay_buffer[int(rng.integers(len(replay_buffer)))] for _ in range(bs_replay)]
            x_rp, ws_rp, ft_rp, tl_rp = CQV2._collate_hard(rp_batch)
            x_rp, ws_rp = x_rp.to(dev, non_blocking=True), ws_rp.to(dev)
            with torch.no_grad():
                _, lgT_rp = upgraded_teacher(x_rp)
            fS_rp = stu_lite.feat(x_rp).float()
            lgS_rp = fS_rp.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_rp = fS_rp.shape[2]
            il_rp = torch.clamp((ws_rp * Tn_rp + x_rp.shape[3] - 1) // x_rp.shape[3] + 1, max=Tn_rp)
            m_rp = torch.arange(Tn_rp, device=dev)[None] < il_rp[:, None]
            loss_kl_rep = F.kl_div(
                F.log_softmax(lgS_rp[m_rp] / T_temp, dim=-1),
                F.softmax(lgT_rp[m_rp] / T_temp, dim=-1),
                reduction="batchmean",
            ) * (T_temp * T_temp)
            loss_ctc_rep = ctc_fn(F.log_softmax(lgS_rp, dim=-1).transpose(0, 1), ft_rp.to(dev), il_rp, tl_rp.to(dev))

            q_batch = [noncirc_quiet_buffer[int(rng.integers(len(noncirc_quiet_buffer)))] for _ in range(max(8, bs_clean // 2))]
            x_q, _, ws_q = CL.collate(q_batch)
            x_q = x_q.to(dev, non_blocking=True)
            fS_q = stu_lite.feat(x_q).float()
            lgS_q = fS_q.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_q = fS_q.shape[2]
            nv_q = torch.clamp((ws_q.to(dev) * Tn_q + x_q.shape[3] - 1) // x_q.shape[3] + 1, max=Tn_q)
            m_q = torch.arange(Tn_q, device=dev)[None] < nv_q[:, None]
            lg_qv = torch.cat([lgS_q[m_q], lgS_rp[torch.arange(Tn_rp, device=dev)[None] < il_rp[:, None]]], dim=0)
            max_nc_l = lg_qv[:, nc_idx_t[:-1]].detach().amax(dim=-1)
            max_ci_l = lg_qv[:, circ_idx_t].amax(dim=-1)
            loss_circ_quiet = (F.relu(max_ci_l - (max_nc_l - 3.8)) ** 2).mean()

            bk_batch = [(blank_buffer[int(rng.integers(len(blank_buffer)))], "") for _ in range(bs_blank)]
            x_b, _, ws_b = CL.collate(bk_batch)
            x_b = x_b.to(dev, non_blocking=True)
            fS_b = stu_lite.feat(x_b).float()
            lgS_b = fS_b.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_b = fS_b.shape[2]
            nv_b = torch.clamp((ws_b.to(dev) * Tn_b + x_b.shape[3] - 1) // x_b.shape[3] + 1, max=Tn_b)
            m_b = torch.arange(Tn_b, device=dev)[None] < nv_b[:, None]
            lg_bv = lgS_b[m_b]
            loss_blank = F.cross_entropy(lg_bv, torch.zeros(lg_bv.shape[0], dtype=torch.long, device=dev))

            loss_anc = ((W_l_nc - W_l_nc_anc) ** 2).mean() + 0.2 * ((b_l_nc - b_l_nc_anc) ** 2).mean()
            loss_anc_rare = (
                ((W_l_nc[rare_nc_pos_t] - W_l_nc_anc[rare_nc_pos_t]) ** 2).mean()
                + 0.2 * ((b_l_nc[rare_nc_pos_t] - b_l_nc_anc[rare_nc_pos_t]) ** 2).mean()
                if len(rare_nc_pos_t) > 0
                else loss_anc.new_zeros(())
            )
            loss = (
                3.0 * loss_kl
                + 1.6 * loss_mse
                + 0.65 * loss_circ_quiet
                + 0.65 * loss_kl_cr
                + 0.85 * loss_kl_rep
                + 0.72 * loss_ctc_crush
                + 0.80 * loss_ctc_rep
                + 0.22 * loss_no_tofu
                + 0.25 * loss_blank
                + 4.0e-2 * loss_anc
                + 3.5e-1 * loss_anc_rare
            )

            opt_l.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in stu_lite.parameters() if p.requires_grad] + list(proj.parameters()) + [W_l_nc, b_l_nc, W_l_ci, b_l_ci],
                2.0,
            )
            opt_l.step()
            sch_l.step()

            d_ema = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pa, pb in zip(ema_l.parameters(), stu_lite.parameters()):
                    if pa.is_floating_point():
                        pa.lerp_(pb, 1.0 - d_ema)
                for ba, bb in zip(ema_l.buffers(), stu_lite.buffers()):
                    ba.copy_(bb)
                ema_lWnc.lerp_(W_l_nc, 1.0 - d_ema)
                ema_lbnc.lerp_(b_l_nc, 1.0 - d_ema)
                ema_lWci.lerp_(W_l_ci, 1.0 - d_ema)
                ema_lbci.lerp_(b_l_ci, 1.0 - d_ema)

            if step % log_ev == 0 or step == lite_steps:
                print(
                    f"[Crush-v3 Lite-FP32 step {step:4d}/{lite_steps}] kl={loss_kl.item():.4f} ctc_crush={loss_ctc_crush.item():.4f} "
                    f"ctc_rep={loss_ctc_rep.item():.4f} blank={loss_blank.item():.4f} ({step/max(time.time()-t0, 1e-6):.1f} it/s)",
                    flush=True,
                )

            if step % eval_ev == 0 or step == lite_steps:
                stu_lite.eval()
                eW, eb = assemble_lite_head(ema_lWnc, ema_lbnc, ema_lWci, ema_lbci)
                er, erp, ecr, ebk = eval_feat_model(ema_l.feat, eW, eb, ref_upg_real)
                cW, cb = assemble_lite_head()
                rr, rrp, rcr, rbk = eval_feat_model(stu_lite.feat, cW, cb, ref_upg_real)
                stu_lite.train()
                sc_e = er + 0.85 * erp + 0.50 * ecr + 0.15 * ebk
                sc_r = rr + 0.85 * rrp + 0.50 * rcr + 0.15 * rbk
                print(
                    f"  lite val ema: agree={er:.4f} rep={erp:.4f} crush={ecr:.4f} blank={ebk:.3f} | "
                    f"raw: agree={rr:.4f} rep={rrp:.4f} crush={rcr:.4f} blank={rbk:.3f}",
                    flush=True,
                )
                for c_sc, c_ag, c_bk, c_net, c_W, c_b, tag in (
                    (sc_e, er, ebk, ema_l, eW, eb, "ema"),
                    (sc_r, rr, rbk, stu_lite, cW, cb, "raw"),
                ):
                    if (lite_steps < 200 or (c_bk >= 0.90 and c_ag >= 0.945)) and c_sc >= best_lite_sc:
                        best_lite_sc = c_sc
                        best_lite = {
                            "net": copy.deepcopy(c_net.state_dict()),
                            "W": c_W.detach().cpu(),
                            "b": c_b.detach().cpu(),
                        }
                        print(f"  -> new best Lite-FP32 ({tag}, score={best_lite_sc:.4f})", flush=True)

    stu_lite.load_state_dict(best_lite["net"])
    stu_lite.eval()
    W_fp32_t = best_lite["W"].to(dev)
    b_fp32_t = best_lite["b"].to(dev)
    fp32_ag, fp32_rp, fp32_cr, fp32_bk = eval_feat_model(stu_lite.feat, W_fp32_t, b_fp32_t, ref_upg_real)

    gate_pool_lite = (
        [a for a, _ in val_real[:100]]
        + [a for a, _ in val_syn[:80]]
        + [a for a, _, _ in val_crush[:96]]
        + [a for a, _, _ in val_replay[:48]]
    )
    tau_lite = CLV2._recalibrate_student_gate(
        stu_lite,
        W_fp32_t,
        b_fp32_t,
        gate_pool_lite,
        blank_buffer[:48],
        dev,
        gate_steps=1200 if lite_steps >= 200 else 120,
    )

    out_fp32_dir = os.path.join(out_root, "g3f_clean_lite_p70")
    os.makedirs(out_fp32_dir, exist_ok=True)
    fp32_onnx_p = os.path.join(out_fp32_dir, "line_body.onnx")
    D.export_body(
        copy.deepcopy(stu_lite).cpu().float(),
        fp32_onnx_p,
        {
            "tau": f"{tau_lite:.6f}",
            "head": "line_head.npz",
            "teacher": "g4_clean_qat_int8",
            "shape": "p70",
            "lineage": "commercial_clean",
        },
    )
    W_fp32_np = best_lite["W"].numpy().astype(np.float32)
    b_fp32_np = best_lite["b"].numpy().astype(np.float32)
    np.savez(os.path.join(out_fp32_dir, "line_head.npz"), W=W_fp32_np, b=b_fp32_np, tau=np.float32(tau_lite))
    open(os.path.join(out_fp32_dir, "chars.txt"), "w", encoding="utf-8").write(chars)
    fp32_mb = round(os.path.getsize(fp32_onnx_p) / (1024 * 1024), 3)
    rd_fp32 = LineReader(fp32_onnx_p, threads=4)
    ref_fp32_real, _ = rd_fp32(val_real_crops)
    print(
        f"[Crush-v3 Lite-FP32 DONE] size={fp32_mb:.3f}MB agree={fp32_ag:.4f} crush_sim={fp32_cr:.4f} head_frac={rd_fp32.frac:.3f}",
        flush=True,
    )

    # =========================================================================
    # STAGE 3: QAT-INT8 for `commercial_lite_int8` (`g3f_clean_lite_p70_int8`)
    # =========================================================================
    out_int8_dir = os.path.join(out_root, "g3f_clean_lite_p70_int8")
    os.makedirs(out_int8_dir, exist_ok=True)
    pre_lite = os.path.join(out_int8_dir, "_pre_lite.onnx")
    excl_lite, q_act_l, q_wt_l = CQ.discover_qdq_targets(fp32_onnx_p, pre_lite)
    qnet_l = CQ.QATBodyNet(pre_lite, q_act_l, q_wt_l).to(dev)
    for p in qnet_l.gate.parameters():
        p.requires_grad_(False)
    for p in stu_lite.parameters():
        p.requires_grad_(False)
    stu_lite.eval()

    qnet_l.eval()
    qnet_l.start_calib()
    with torch.no_grad():
        for st in cal_strips:
            qnet_l.feat(torch.from_numpy(st["image"]).to(dev))
    qnet_l.end_calib()
    qnet_l.freeze_observers()

    W_q = nn.Parameter(torch.from_numpy(W_fp32_np.copy()).to(dev), requires_grad=True)
    b_q = nn.Parameter(torch.from_numpy(b_fp32_np.copy()).to(dev), requires_grad=True)
    W_q_anc = W_q.detach().clone()
    b_q_anc = b_q.detach().clone()

    qa0, qrp0, qcr0, qbk0 = eval_feat_model(qnet_l.feat, W_q, b_q, ref_fp32_real)
    print(f"[Crush-v3 Lite-INT8 Step 0] agree_fp32={qa0:.4f} rep={qrp0:.4f} crush={qcr0:.4f} blank={qbk0:.3f}", flush=True)
    best_lqat = {
        "net": copy.deepcopy(qnet_l.state_dict()),
        "W": W_q.detach().cpu(),
        "b": b_q.detach().cpu(),
    }
    best_lqat_sc = qa0 + 0.65 * qrp0 + 0.50 * qcr0 + 0.15 * qbk0

    if lite_qat_steps > 0:
        if lite_qat_steps >= 200:
            for m_fq in qnet_l.act_fq.values():
                m_fq.frozen.fill_(0)
        q_keys = [k for k, p in qnet_l.P.items() if p.requires_grad]
        for k in q_keys[: int(round(len(q_keys) * 0.35))]:
            qnet_l.P[k].requires_grad_(False)
        qd_p = [p for p in qnet_l.P.values() if p.requires_grad and p.dim() > 1]
        qn_p = [p for p in qnet_l.P.values() if p.requires_grad and p.dim() <= 1]
        qopt = torch.optim.AdamW(
            [
                {"params": qd_p, "lr": 2.8e-5, "weight_decay": 1e-5},
                {"params": qn_p, "lr": 2.8e-5, "weight_decay": 0.0},
                {"params": [W_q, b_q], "lr": 6.5e-5, "weight_decay": 0.0},
            ]
        )
        qsch = torch.optim.lr_scheduler.CosineAnnealingLR(qopt, T_max=max(lite_qat_steps, 1), eta_min=1e-6)

        ema_ql = copy.deepcopy(qnet_l).eval()
        ema_Wq = W_q.detach().clone()
        ema_bq = b_q.detach().clone()

        freeze_at = max(1, int(lite_qat_steps * 0.35))
        q_eval_ev = max(1, min(250, max(6, lite_qat_steps // 5)))
        q_log_ev = max(1, min(200, max(4, lite_qat_steps // 10)))
        tq0 = time.time()
        qnet_l.train()

        for step in range(1, lite_qat_steps + 1):
            if step == freeze_at:
                qnet_l.freeze_observers()
                if lite_qat_steps >= 200:
                    best_lqat_sc = -1.0

            c_batch = [clean_buffer[int(rng.integers(len(clean_buffer)))] for _ in range(bs_clean)]
            x_c, _, ws_c = CL.collate(c_batch)
            x_c, ws_c = x_c.to(dev, non_blocking=True), ws_c.to(dev)
            with torch.no_grad():
                fF_c = stu_lite.feat(x_c).float()
                lgF_c = fF_c.transpose(1, 2) @ W_fp32_t.T + b_fp32_t
            fQ_c = qnet_l.feat(x_c).float()
            lgQ_c = fQ_c.transpose(1, 2) @ W_q.T + b_q
            Tn_c = fQ_c.shape[2]
            nv_c = torch.clamp((ws_c * Tn_c + x_c.shape[3] - 1) // x_c.shape[3] + 1, max=Tn_c)
            m_c = torch.arange(Tn_c, device=dev)[None] < nv_c[:, None]
            w_tok = torch.where(lgF_c[m_c].argmax(-1) > 0, 2.0, 1.0)
            loss_kl = (F.kl_div(F.log_softmax(lgQ_c[m_c], dim=-1), F.softmax(lgF_c[m_c], dim=-1), reduction="none").sum(-1) * w_tok).sum() / w_tok.sum().clamp(min=1.0)
            loss_mse = ((fQ_c - fF_c) ** 2).mean(1)[m_c].mean() / (fF_c**2).mean(1)[m_c].mean().clamp(min=1e-6)

            cr_batch = [crush_buffer[int(rng.integers(len(crush_buffer)))] for _ in range(bs_crush // 2 + 4)]
            x_cr, ws_cr, ft_cr, tl_cr = CQV2._collate_hard(cr_batch)
            x_cr, ws_cr = x_cr.to(dev, non_blocking=True), ws_cr.to(dev)
            with torch.no_grad():
                fF_cr = stu_lite.feat(x_cr).float()
                lgF_cr = fF_cr.transpose(1, 2) @ W_fp32_t.T + b_fp32_t
            fQ_cr = qnet_l.feat(x_cr).float()
            lgQ_cr = fQ_cr.transpose(1, 2) @ W_q.T + b_q
            Tn_cr = fQ_cr.shape[2]
            il_cr = torch.clamp((ws_cr * Tn_cr + x_cr.shape[3] - 1) // x_cr.shape[3] + 1, max=Tn_cr)
            m_cr = torch.arange(Tn_cr, device=dev)[None] < il_cr[:, None]
            loss_kl_cr = F.kl_div(F.log_softmax(lgQ_cr[m_cr], dim=-1), F.softmax(lgF_cr[m_cr], dim=-1), reduction="batchmean")
            loss_ctc_cr = ctc_fn(F.log_softmax(lgQ_cr, dim=-1).transpose(0, 1), ft_cr.to(dev), il_cr, tl_cr.to(dev))

            bk_batch = [(blank_buffer[int(rng.integers(len(blank_buffer)))], "") for _ in range(max(4, bs_blank // 2))]
            x_b, _, ws_b = CL.collate(bk_batch)
            x_b = x_b.to(dev, non_blocking=True)
            fQ_b = qnet_l.feat(x_b).float()
            lgQ_b = fQ_b.transpose(1, 2) @ W_q.T + b_q
            Tn_b = fQ_b.shape[2]
            nv_b = torch.clamp((ws_b.to(dev) * Tn_b + x_b.shape[3] - 1) // x_b.shape[3] + 1, max=Tn_b)
            m_b = torch.arange(Tn_b, device=dev)[None] < nv_b[:, None]
            lg_bv = lgQ_b[m_b]
            loss_blank = F.cross_entropy(lg_bv, torch.zeros(lg_bv.shape[0], dtype=torch.long, device=dev))

            rp_batch = [replay_buffer[int(rng.integers(len(replay_buffer)))] for _ in range(bs_replay // 2 + 4)]
            x_rp, ws_rp, ft_rp, tl_rp = CQV2._collate_hard(rp_batch)
            x_rp, ws_rp = x_rp.to(dev, non_blocking=True), ws_rp.to(dev)
            with torch.no_grad():
                fF_rp = stu_lite.feat(x_rp).float()
                lgF_rp = fF_rp.transpose(1, 2) @ W_fp32_t.T + b_fp32_t
            fQ_rp = qnet_l.feat(x_rp).float()
            lgQ_rp = fQ_rp.transpose(1, 2) @ W_q.T + b_q
            Tn_rp = fQ_rp.shape[2]
            il_rp = torch.clamp((ws_rp * Tn_rp + x_rp.shape[3] - 1) // x_rp.shape[3] + 1, max=Tn_rp)
            m_rp = torch.arange(Tn_rp, device=dev)[None] < il_rp[:, None]
            loss_kl_rp = F.kl_div(F.log_softmax(lgQ_rp[m_rp], dim=-1), F.softmax(lgF_rp[m_rp], dim=-1), reduction="batchmean")
            loss_ctc_rp = ctc_fn(F.log_softmax(lgQ_rp, dim=-1).transpose(0, 1), ft_rp.to(dev), il_rp, tl_rp.to(dev))

            loss_anc = ((W_q - W_q_anc) ** 2).mean() + 0.2 * ((b_q - b_q_anc) ** 2).mean()
            loss_anc_rare = (
                ((W_q[rare_full_idx_t] - W_q_anc[rare_full_idx_t]) ** 2).mean()
                + 0.2 * ((b_q[rare_full_idx_t] - b_q_anc[rare_full_idx_t]) ** 2).mean()
                if len(rare_full_idx_t) > 0
                else loss_anc.new_zeros(())
            )
            qloss = (
                2.6 * loss_kl
                + 1.8 * loss_mse
                + 0.85 * loss_kl_cr
                + 0.35 * loss_ctc_cr
                + 0.65 * loss_kl_rp
                + 0.45 * loss_ctc_rp
                + 0.20 * loss_blank
                + 2.5e-2 * loss_anc
                + 2.0e-1 * loss_anc_rare
            )

            qopt.zero_grad(set_to_none=True)
            qloss.backward()
            nn.utils.clip_grad_norm_([p for p in qnet_l.parameters() if p.requires_grad] + [W_q, b_q], 2.0)
            qopt.step()
            qsch.step()

            d_ema = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pa, pb in zip(ema_ql.parameters(), qnet_l.parameters()):
                    if pa.is_floating_point():
                        pa.lerp_(pb, 1.0 - d_ema)
                for ba, bb in zip(ema_ql.buffers(), qnet_l.buffers()):
                    ba.copy_(bb)
                ema_Wq.lerp_(W_q, 1.0 - d_ema)
                ema_bq.lerp_(b_q, 1.0 - d_ema)

            if step % q_log_ev == 0 or step == lite_qat_steps:
                print(
                    f"[Crush-v3 Lite-INT8 step {step:4d}/{lite_qat_steps}] kl={loss_kl.item():.4f} "
                    f"ctc_cr={loss_ctc_cr.item():.4f} blank={loss_blank.item():.4f} ({step/max(time.time()-tq0, 1e-6):.1f} it/s)",
                    flush=True,
                )

            if step % q_eval_ev == 0 or step == lite_qat_steps:
                qnet_l.eval()
                ea, erp, ecr, ebk = eval_feat_model(ema_ql.feat, ema_Wq, ema_bq, ref_fp32_real)
                ra, rrp, rcr, rbk = eval_feat_model(qnet_l.feat, W_q, b_q, ref_fp32_real)
                qnet_l.train()
                sc_e = ea + 0.65 * erp + 0.50 * ecr + 0.15 * ebk
                sc_r = ra + 0.65 * rrp + 0.50 * rcr + 0.15 * rbk
                print(
                    f"  lite-int8 val ema: agree={ea:.4f} crush={ecr:.4f} blank={ebk:.3f} | "
                    f"raw: agree={ra:.4f} crush={rcr:.4f} blank={rbk:.3f}",
                    flush=True,
                )
                if lite_qat_steps < 200 or step >= freeze_at:
                    for c_sc, c_ag, c_net, c_W, c_b, tag in (
                        (sc_e, ea, ema_ql, ema_Wq, ema_bq, "ema"),
                        (sc_r, ra, qnet_l, W_q, b_q, "raw"),
                    ):
                        if (lite_qat_steps < 200 or c_ag >= 0.920) and c_sc >= best_lqat_sc:
                            best_lqat_sc = c_sc
                            best_lqat = {
                                "net": copy.deepcopy(c_net.state_dict()),
                                "W": c_W.detach().cpu(),
                                "b": c_b.detach().cpu(),
                            }
                            print(f"  -> new best Lite-INT8 ({tag}, score={best_lqat_sc:.4f})", flush=True)

    qnet_l.load_state_dict(best_lqat["net"])
    qnet_l.eval()
    W_int8_np = best_lqat["W"].numpy().astype(np.float32)
    b_int8_np = best_lqat["b"].numpy().astype(np.float32)
    np.savez(os.path.join(out_int8_dir, "line_head.npz"), W=W_int8_np, b=b_int8_np, tau=np.float32(tau_lite))
    open(os.path.join(out_int8_dir, "chars.txt"), "w", encoding="utf-8").write(chars)

    upd_lite = os.path.join(out_int8_dir, "_upd_lite.onnx")
    CQ._write_updated_pre_onnx(pre_lite, qnet_l, upd_lite)

    l_cand_a = os.path.join(out_int8_dir, "_cand_a.onnx")
    l_cand_b = os.path.join(out_int8_dir, "_cand_b.onnx")
    int8_onnx_p = os.path.join(out_int8_dir, "line_body.onnx")

    have_l_a = False
    try:
        mp_u = onnx.load(upd_lite)
        all_t = {mp_u.graph.input[0].name} | {o for n in mp_u.graph.node for o in n.output if o}
        rmap = {k: TensorData(lowest=np.float32(0.0), highest=np.float32(10.0)) for k in all_t}
        for k, (lo, hi) in qnet_l.get_act_ranges().items():
            rmap[k] = TensorData(lowest=np.float32(lo), highest=np.float32(hi))
        qzr = QDQQuantizer(
            mp_u,
            per_channel=True,
            reduce_range=False,
            weight_qType=QuantType.QInt8,
            activation_qType=QuantType.QUInt8,
            tensors_range=TensorsData(CalibrationMethod.MinMax, rmap),
            nodes_to_quantize=[],
            nodes_to_exclude=excl_lite,
            op_types_to_quantize=["Conv", "Relu"],
            extra_options={},
        )
        qzr.quantize_model()
        qzr.model.save_model_to_file(l_cand_a)
        CQ._attach_meta(l_cand_a, tau_lite)
        have_l_a = True
    except Exception as exc:
        print(f"[Crush-v3 Lite-INT8] Candidate A skipped: {exc}", flush=True)

    quantize_static(
        upd_lite,
        l_cand_b,
        _CalReader(cal_strips),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "Relu"],
        nodes_to_exclude=excl_lite,
        calibrate_method=CalibrationMethod.MinMax,
    )
    CQ._attach_meta(l_cand_b, tau_lite)

    l_best_tag, l_best_sc, l_best_ag, l_best_cr, l_best_bytes = "", -1.0, 0.0, 0.0, b""
    for tag, pc in ([("A_qat_exact", l_cand_a)] if have_l_a else []) + [("B_qat_minmax", l_cand_b)]:
        shutil.copy2(pc, int8_onnx_p)
        rq = LineReader(int8_onnx_p, threads=4)
        pq_r, _ = rq(val_real_crops)
        pq_rp, _ = rq(val_replay_crops)
        pq_c, _ = rq(val_crush_crops)
        pq_b, _ = rq(val_blank)
        ag_r = float(np.mean([a == b for a, b in zip(ref_fp32_real, pq_r)]))
        rp_s = float(np.mean([_edit_sim_fast(p, it[1]) for p, it in zip(pq_rp, val_replay)]))
        cr_s = float(np.mean([_edit_sim_fast(p, it[1]) for p, it in zip(pq_c, val_crush)]))
        bk_s = float(np.mean([p == "" for p in pq_b]))
        sc = (10.0 if ag_r >= 0.920 else 0.0) + ag_r + 0.65 * rp_s + 0.55 * cr_s + 0.15 * bk_s
        print(
            f"  [Lite-INT8 ORT Export {tag:14s}] agree_fp32={ag_r:.4f} rep_sim={rp_s:.4f} crush_sim={cr_s:.4f} blank={bk_s:.3f} "
            f"head_frac={rq.frac:.3f} size={os.path.getsize(int8_onnx_p)/1048576:.3f}MB",
            flush=True,
        )
        if sc > l_best_sc:
            l_best_sc, l_best_ag, l_best_cr, l_best_tag = sc, ag_r, cr_s, tag
            l_best_bytes = open(int8_onnx_p, "rb").read()

    open(int8_onnx_p, "wb").write(l_best_bytes)
    for tmp in (pre_lite, upd_lite, l_cand_a, l_cand_b):
        if os.path.exists(tmp):
            os.remove(tmp)
    int8_mb = round(os.path.getsize(int8_onnx_p) / (1024 * 1024), 3)
    print(f"[Crush-v3 Lite-INT8 DONE] winner={l_best_tag} size={int8_mb:.3f}MB agree={l_best_ag:.4f} crush_sim={l_best_cr:.4f}", flush=True)

    summary = {
        "vocab_size": len(chars),
        "circled_rows_warmstarted": len(circ_rows),
        "g4_qat_int8": {
            "winner": g4_best_tag,
            "line_body_mb": g4_mb,
            "anchor_real_agree": round(g4_best_ag, 4),
            "crush_val_sim": round(g4_best_cr, 4),
            "tau": round(tau_g4, 4),
        },
        "lite_fp32": {
            "line_body_mb": fp32_mb,
            "teacher_real_agree": round(fp32_ag, 4),
            "crush_val_sim": round(fp32_cr, 4),
            "blank_clean_rate": round(fp32_bk, 4),
            "tau": round(tau_lite, 4),
        },
        "lite_int8": {
            "winner": l_best_tag,
            "line_body_mb": int8_mb,
            "fp32_real_agree": round(l_best_ag, 4),
            "crush_val_sim": round(l_best_cr, 4),
        },
    }
    summary_p = os.path.join(out_root, "crush_v3_train_summary.json")
    with open(summary_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Summary] Wrote {summary_p}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Train 7-12px small, crushed, & circled-glyph curriculum across all 3 profiles.")
    ap.add_argument("out_dir", help="Output directory for g4_clean_qat_int8/, g3f_clean_lite_p70/, g3f_clean_lite_p70_int8/")
    ap.add_argument("--g4-steps", type=int, default=2600)
    ap.add_argument("--lite-steps", type=int, default=3000)
    ap.add_argument("--lite-qat-steps", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    args = ap.parse_args()

    train_crush_v3(
        out_root=os.path.abspath(args.out_dir),
        g4_steps=10 if args.smoke else args.g4_steps,
        lite_steps=12 if args.smoke else args.lite_steps,
        lite_qat_steps=10 if args.smoke else args.lite_qat_steps,
        bs_clean=8 if args.smoke else 24,
        bs_crush=8 if args.smoke else 24,
        bs_replay=6 if args.smoke else 24,
        bs_blank=4 if args.smoke else 8,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
