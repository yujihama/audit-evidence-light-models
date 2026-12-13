#!/usr/bin/env python3
"""100% Commercial-Clean Knowledge Distillation + QAT-INT8 for `lite` & `lite-int8` OCR Profiles.

Upgrades both lightweight demo/deployment profiles from old 3,353-char `clean` v1 to 3,459-char `clean_v3`:
  1. `models/g3f_clean_lite_p70` (FP32 ~2.13 MB `line_body.onnx` + `(3460, 192)` `line_head.npz` + `chars.txt`)
  2. `models/g3f_clean_lite_p70_int8` (Static QDQ INT8 ~0.80 MB `line_body.onnx` + `(3460, 192)` `line_head.npz` + `chars.txt`)

Teacher & Lineage:
  - Teacher: Exact PyTorch QDQ reconstruction of `models/g4_clean_qat_int8` (3,459-char `clean_v3`, Rule-Zero 89/90).
  - Strictly SIL OFL-1.1 / Apache-2.0 open fonts (`FONT_DIR` via `free_fonts.py`), permissive text synthesis
    (`commercial_synth.py`), `EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc`, zero `wordfreq`, zero post-OCR string rules.
  - Because `commercial_lite` / `commercial_lite_int8` run with `rescore=null` and `d4_clean_lite` (359 KB) for
    minimum CPU latency, training combines:
      * Full 3,460-class Teacher logit KL distillation + Ridge-initialized feature projection MSE
      * Ground-truth CTC on audit OOV (`稟`, `憑`, `①`..`⑳`), katakana/kanji homoglyphs (`カ`/`力`, `配`/`記`, `バ`/`パ`),
        and CJK-adjacent thin `'I'` (`IF`, `IT`, `ID`, `AI`)
      * Dedicated blank/ruled-cell-border negative strips supervised to pure CTC blank (`""`), eliminating
        stray `'1'` / `'11 1ー'` border hallucinations in empty stamp boxes (`stamp_cell_clean=True`).

Usage:
  FONT_DIR=/path/to/fonts_free python3 commercial_lite_v2.py /tmp/lite_v2_out [--distill-steps 6000] [--qat-steps 2200] [--smoke]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import shutil
import sys
import tempfile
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
import commercial_qat as CQ
import commercial_qat_v2 as CQV2
import commercial_synth as CS
import distill_net as D
import free_fonts
from ocr_pipe import LineReader

S = CS.S


LITE_HOMOGLYPH_PHRASES: Tuple[str, ...] = (
    "分類カテゴリ別の実績完了日と金額集計",
    "施策・手配内容および部材手配の検収確認",
    "旧OS端末交換手配を含む総額の照合",
    "証跡アーカイブ基盤と長期アーカイブ構築",
    "特権ID操作ログ暗号化アーカイブの保全",
    "統合ログアーカイブ基盤保守および手配",
    "基盤IT統制・全社IT資産棚卸・外部IF連携",
    "工場側IF仕様変更・工場側IFデータ連携アダプタ改修",
    "社内規程AI検索・自動審査連携・AI異常検知",
    "販売リベート・代理店リベート月次配賦バッチ",
    "LOG-2026-O019・VCH-2026-O084・AUD-2026-0O42",
    "稟議・支払決裁兼検収証憑および原本照合",
    "アカウント停止手配は実績完了日ベースで完了",
    "貸与PCゼロトラスト端末交換手配リスト出力",
)


def _render_blank_or_border_crop(rng: np.random.Generator) -> np.ndarray:
    """Render empty paper, ruled table cell borders, vertical border ticks, or faint red seal arcs with ZERO text.

    Matches non-text border fragments occasionally proposed by the ultra-light 359 KB `d4_clean_lite` detector
    inside blank stamp cells (`起案`) or left edges of table header cells, training the reader to emit pure CTC blank.
    """
    h = int(rng.integers(22, 46))
    w = int(rng.integers(28, 220))
    bg = int(rng.integers(224, 255))
    arr = np.full((h, w), bg, dtype=np.int16)

    mode = int(rng.integers(0, 5))
    line_gray = int(rng.integers(70, 185))
    th = int(rng.choice([1, 1, 2]))

    if mode in (0, 1, 4):
        # Left and/or right vertical cell border tick (prevents '1' / 'I' hallucination)
        if rng.random() < 0.80:
            x0 = int(rng.integers(0, min(7, max(1, w // 4))))
            arr[:, x0 : min(w, x0 + th)] = line_gray
        if rng.random() < 0.55:
            x1 = int(rng.integers(max(1, w - 7), w))
            arr[:, max(0, x1 - th) : x1] = line_gray
    if mode in (1, 2, 4):
        # Top and/or bottom horizontal cell rule or inner grid intersection (prevents '11 1ー' hallucination)
        if rng.random() < 0.75:
            y0 = int(rng.integers(0, min(6, max(1, h // 3))))
            arr[y0 : min(h, y0 + th), :] = line_gray
        if rng.random() < 0.75:
            y1 = int(rng.integers(max(1, h - 6), h))
            arr[max(0, y1 - th) : y1, :] = line_gray
        if mode == 4 and w > 64:
            xm = int(rng.integers(w // 4, (3 * w) // 4))
            arr[:, xm : min(w, xm + th)] = int(rng.integers(110, 195))
    if mode == 3:
        # Faint grayscale trace of red seal ring edge without characters
        u8_tmp = np.clip(arr, 0, 255).astype(np.uint8)
        cx = int(rng.integers(8, max(9, w - 8)))
        cy = int(rng.integers(-10, h + 10))
        rad = int(rng.integers(14, 38))
        cv2.circle(u8_tmp, (cx, cy), rad, int(rng.integers(150, 210)), int(rng.choice([1, 2])), lineType=cv2.LINE_AA)
        arr = u8_tmp.astype(np.int16)

    noise = rng.normal(0.0, float(rng.uniform(1.2, 5.0)), size=arr.shape)
    u8 = np.clip(arr + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        ang = float(rng.uniform(-2.2, 2.2))
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        u8 = cv2.warpAffine(u8, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    nw = max(16, min(320, int(round(w * (32.0 / max(h, 1))))))
    return cv2.resize(u8, (nw, 32), interpolation=cv2.INTER_AREA if h > 32 else cv2.INTER_CUBIC)


def _render_lite_table_homoglyph_crop(
    rng: np.random.Generator,
    c2i: Dict[str, int],
    jp_fonts: List[str],
    gothic_fonts: List[str],
) -> Tuple[np.ndarray, str, List[int]]:
    """Render crisp/scanned table-cell phrases rich in カ/力, 配/記, ブ/プ, O/0, IF/IT/ID/AI, and shaded headers."""
    r = rng.random()
    if r < 0.52:
        raw = str(rng.choice(LITE_HOMOGLYPH_PHRASES))
    elif r < 0.76:
        raw = CS.labial_contrast_clean(rng, max_chars=34)
    else:
        raw = CS.thin_i_compound_clean(rng, max_chars=34)

    s_norm = unicodedata.normalize("NFKC", raw).replace(" ", "")
    txt = "".join(c for c in s_norm if c in c2i)[:38]
    if len(txt) < 2:
        txt = "分類カテゴリ・施策・手配内容"
    ids = [c2i[c] for c in txt]

    fs = int(rng.integers(13, 25))
    pool = gothic_fonts if rng.random() < 0.75 else jp_fonts
    fp = None
    for idx in rng.permutation(len(pool)):
        cand = pool[int(idx)]
        if CQV2._font_supports_text(cand, txt):
            fp = cand
            break
    if fp is None:
        fp = next((cand for cand in jp_fonts if CQV2._font_supports_text(cand, txt)), jp_fonts[0])
    fo = CQV2._get_font(fp, fs)

    bg = int(rng.integers(224, 246)) if rng.random() < 0.35 else int(rng.integers(242, 255))
    fg = int(rng.integers(12, 62))
    sw = 1 if (fs >= 18 and rng.random() < 0.30) else 0
    pad_x = int(rng.integers(5, 13))
    pad_y = max(3, int(round(fs * rng.uniform(0.18, 0.34))))
    w_est = max(72, int(fo.getlength(txt)) + 2 * pad_x + 18)
    h_est = max(26, int(fs * 1.9) + 2 * pad_y)

    im = Image.new("L", (w_est, h_est), bg)
    ImageDraw.Draw(im).text((pad_x, pad_y), txt, fill=fg, font=fo, stroke_width=sw, stroke_fill=fg)
    arr = np.asarray(im, dtype=np.uint8)
    mask = arr < (bg - 8)
    if mask.any():
        ys, xs = np.where(mask)
        y0 = max(0, int(ys.min()) - max(2, pad_y // 2))
        y1 = min(arr.shape[0], int(ys.max()) + max(3, pad_y // 2 + 1))
        x0 = max(0, int(xs.min()) - pad_x)
        x1 = min(arr.shape[1], int(xs.max()) + pad_x + 1)
        arr = arr[y0:y1, x0:x1]

    if rng.random() < 0.50:
        ang = float(rng.uniform(-2.1, 2.1))
        h0, w0 = arr.shape
        M = cv2.getRotationMatrix2D((w0 * 0.5, h0 * 0.5), ang, 1.0)
        arr = cv2.warpAffine(arr, M, (w0, h0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

    nw = max(24, min(640, int(round(arr.shape[1] * (32.0 / max(arr.shape[0], 1))))))
    crop32 = cv2.resize(arr, (nw, 32), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.45:
        bcol = int(rng.integers(140, 225))
        crop32[0, :] = np.minimum(crop32[0, :], bcol)
        crop32[-1, :] = np.minimum(crop32[-1, :], bcol)
    crop32 = np.clip(crop32.astype(np.float32) + rng.normal(0.0, float(rng.uniform(0.8, 3.6)), size=crop32.shape), 0, 255).astype(np.uint8)
    min_w_ctc = max(24, 4 * len(ids) + 8)
    if crop32.shape[1] < min_w_ctc:
        crop32 = cv2.resize(crop32, (min_w_ctc, 32), interpolation=cv2.INTER_CUBIC)
    return crop32, txt, ids


class ExactQDQTeacher(nn.Module):
    """CUDA-accelerated PyTorch teacher reconstructed 1-to-1 from `models/g4_clean_qat_int8`."""

    def __init__(self, qdq_dir: str, fp32_template_onnx: str, dev: str):
        super().__init__()
        qdq_onnx = os.path.join(qdq_dir, "line_body.onnx")
        m_qdq = onnx.load(qdq_onnx)
        m_fp32 = onnx.load(fp32_template_onnx)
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
        assert len(convs_q) == len(convs_f), f"Teacher Conv mismatch: {len(convs_q)} vs {len(convs_f)}"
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

        tmp_d = tempfile.mkdtemp(prefix="qdq_teach_")
        try:
            deq_p = os.path.join(tmp_d, "deq.onnx")
            pre_p = os.path.join(tmp_d, "pre.onnx")
            onnx.save(m_fp32, deq_p)
            _, q_act, q_wt = CQ.discover_qdq_targets(deq_p, pre_p)
            self.body = CQ.QATBodyNet(pre_p, q_act, q_wt)
        finally:
            shutil.rmtree(tmp_d, ignore_errors=True)

        for n in m_qdq.graph.node:
            if n.op_type == "QuantizeLinear" and n.input[0] in self.body.q_act_map:
                sk = self.body.q_act_map[n.input[0]]
                sc = float(inits_q[n.input[1]].reshape(-1)[0])
                zp = float(inits_q[n.input[2]].reshape(-1)[0])
                fq = self.body.act_fq[sk]
                fq.min_val.fill_(-zp * sc)
                fq.max_val.fill_((255.0 - zp) * sc)
                fq.inited.fill_(1)
                fq.frozen.fill_(1)

        h = np.load(os.path.join(qdq_dir, "line_head.npz"))
        self.W = nn.Parameter(torch.from_numpy(h["W"].astype(np.float32)), requires_grad=False)
        self.b = nn.Parameter(torch.from_numpy(h["b"].astype(np.float32)), requires_grad=False)
        self.chars = open(os.path.join(qdq_dir, "chars.txt"), encoding="utf-8").read().rstrip("\n")
        self.to(dev).eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.body.feat(x).float()
        lg = f.transpose(1, 2) @ self.W.T + self.b
        return f, lg


def _load_trainable_lite_student(lite_onnx_path: str, dev: str) -> D.PrunedNet:
    """Load `models/g3f_clean_lite_p70/line_body.onnx` into an exact trainable `D.PrunedNet(emb=192)`."""
    m = onnx.load(lite_onnx_path)
    inits = {i.name: nh.to_array(i).copy() for i in m.graph.initializer}
    convs = [n for n in m.graph.node if n.op_type == "Conv"]
    gate_c0, gate_c1 = convs[-2], convs[-1]

    body = D.OnnxNet(lite_onnx_path)
    emb_name = body.outs[0]
    need = {emb_name}
    kept = []
    for nd in reversed(body.nodes):
        if any(o in need for o in nd[2]):
            kept.append(nd)
            need.update(k for k in nd[1] if k not in body.names)
    body.nodes = kept[::-1]
    body.outs = [emb_name]
    for p in body.P.values():
        if p.dim() >= 1 and p.is_floating_point():
            p.requires_grad_(True)

    emb_dim = int(inits[gate_c0.input[1]].shape[1])
    stu = D.PrunedNet(body, emb_dim)
    with torch.no_grad():
        stu.gate[0].weight.copy_(torch.from_numpy(inits[gate_c0.input[1]]))
        stu.gate[0].bias.copy_(torch.from_numpy(inits[gate_c0.input[2]]))
        stu.gate[2].weight.copy_(torch.from_numpy(inits[gate_c1.input[1]]))
        stu.gate[2].bias.copy_(torch.from_numpy(inits[gate_c1.input[2]]))
    return stu.to(dev)


@torch.no_grad()
def _init_expanded_lite_head_and_proj(
    stu: D.PrunedNet,
    teacher: ExactQDQTeacher,
    old_head_npz: str,
    old_chars_path: str,
    new_chars: str,
    calib_items: List[Tuple[np.ndarray, str]],
    jp_fonts: List[str],
    dev: str,
) -> Tuple[np.ndarray, np.ndarray, List[int], List[int], nn.Linear]:
    """Preserve all 3,352 existing student rows, prototype-initialize 106 new `clean_v3` rows, and fit Ridge `192->224`."""
    stu.eval()
    h_old = np.load(old_head_npz)
    W_old = h_old["W"].astype(np.float32)  # [3354, 192]
    b_old = h_old["b"].astype(np.float32)
    old_chars = open(old_chars_path, encoding="utf-8").read().rstrip("\n")
    assert old_chars.endswith(S.OTHER) and new_chars.endswith(S.OTHER)

    emb_dim = W_old.shape[1]
    t_dim = int(teacher.W.shape[1])

    # 1. Fit closed-form Ridge projection 192 -> 224 on calibration crops
    xs_list, yt_list = [], []
    for i in range(0, len(calib_items), 32):
        x, _, ws = CL.collate(calib_items[i : i + 32])
        x_d = x.to(dev)
        fS = stu.feat(x_d).float()
        fT, _ = teacher(x_d)
        Tn = fS.shape[2]
        nv = torch.clamp((ws.to(dev) * Tn + x_d.shape[3] - 1) // x_d.shape[3] + 1, max=Tn)
        m = torch.arange(Tn, device=dev)[None] < nv[:, None]
        xs_list.append(fS.transpose(1, 2)[m].cpu().numpy())
        yt_list.append(fT.transpose(1, 2)[m].cpu().numpy())
    XS = np.concatenate(xs_list, axis=0)
    YT = np.concatenate(yt_list, axis=0)
    XS_aug = np.concatenate([XS, np.ones((XS.shape[0], 1), np.float32)], axis=1)
    A = XS_aug.T @ XS_aug + 12.0 * np.eye(emb_dim + 1, dtype=np.float32)
    M = np.linalg.solve(A, XS_aug.T @ YT)  # [193, 224]

    proj = nn.Linear(emb_dim, t_dim, bias=True).to(dev)
    proj.weight.copy_(torch.from_numpy(M[:-1].T.astype(np.float32)))
    proj.bias.copy_(torch.from_numpy(M[-1].astype(np.float32)))

    # 2. Build expanded [3460, 192] head
    n_new_core = len(new_chars) - 1
    W_init = np.zeros((len(new_chars) + 1, emb_dim), dtype=np.float32)
    b_init = np.zeros((len(new_chars) + 1,), dtype=np.float32)

    W_init[0] = W_old[0]
    b_init[0] = b_old[0]
    W_init[-1] = W_old[-1]
    b_init[-1] = b_old[-1]

    old_map = {ch: idx + 1 for idx, ch in enumerate(old_chars[:-1])}
    cjk_tail_W = W_old[max(1, len(old_chars) - 400) : len(old_chars)]
    cjk_tail_b = b_old[max(1, len(old_chars) - 400) : len(old_chars)]
    target_norm = float(np.median(np.linalg.norm(cjk_tail_W, axis=1)))
    target_bias = float(np.median(cjk_tail_b))
    W_blank_t = torch.from_numpy(W_old[0]).to(dev)
    b_blank_t = float(b_old[0])

    old_row_indices: List[int] = [0, len(new_chars)]
    new_row_indices: List[int] = []
    rng = np.random.default_rng(20261213)

    missing_chars: List[Tuple[int, str]] = []
    for i, ch in enumerate(new_chars[:n_new_core]):
        row_idx = i + 1
        if ch in old_map:
            oi = old_map[ch]
            W_init[row_idx] = W_old[oi]
            b_init[row_idx] = b_old[oi]
            old_row_indices.append(row_idx)
        else:
            new_row_indices.append(row_idx)
            missing_chars.append((row_idx, ch))

    # Closed-form weighted ridge discriminant initialization for missing characters in student's 192-dim space
    if missing_chars:
        pos_feats_list: List[np.ndarray] = []
        pos_labels: List[int] = []
        for j, (_, ch) in enumerate(missing_chars):
            covering = [fp for fp in jp_fonts if CQV2._font_supports_char(fp, ch)] or jp_fonts[:4]
            crops_g: List[np.ndarray] = []
            for fp in covering[:8]:
                for fs in (15, 19, 23):
                    fo = CQV2._get_font(fp, fs)
                    w_c = max(28, int(fo.getlength(ch)) + 16)
                    h_c = max(24, int(fs * 1.75) + 8)
                    im = Image.new("L", (w_c, h_c), 252)
                    ImageDraw.Draw(im).text((8, 4), ch, fill=24, font=fo)
                    arr = np.asarray(im, dtype=np.uint8)
                    nw = max(24, int(round(arr.shape[1] * (32.0 / arr.shape[0]))))
                    crops_g.append(cv2.resize(arr, (nw, 32), interpolation=cv2.INTER_CUBIC))
            w_pad = max(32, ((max(c.shape[1] for c in crops_g) + 15) // 16) * 16)
            xg = np.ones((len(crops_g), 1, 32, w_pad), dtype=np.float32)
            for bi, c in enumerate(crops_g):
                xg[bi, 0, :, : c.shape[1]] = c.astype(np.float32) / 255.0
            f_c, zb_c = stu(torch.from_numpy(xg).to(dev))
            f_c = f_c.float()
            for bi, c in enumerate(crops_g):
                n_t = max(2, min(zb_c.shape[1], (c.shape[1] * zb_c.shape[1] + w_pad - 1) // w_pad))
                peak_t = int(zb_c[bi, :n_t].argmax().item())
                pos_feats_list.append(f_c[bi, :, peak_t].cpu().numpy())
                pos_labels.append(j)

        F_pos = np.stack(pos_feats_list, axis=0).astype(np.float64)
        pos_lab_arr = np.array(pos_labels, dtype=np.int32)
        F_bg = XS.astype(np.float64)
        if F_bg.shape[0] > 2800:
            F_bg = F_bg[rng.choice(F_bg.shape[0], size=2800, replace=False)]
        F_all = np.concatenate([F_pos, F_bg], axis=0)
        z_old_max = (F_all @ W_old.T.astype(np.float64) + b_old.astype(np.float64)).max(axis=1)
        M_tot = F_all.shape[0]
        N_pos = F_pos.shape[0]
        X_rd = np.concatenate([F_all, np.ones((M_tot, 1), dtype=np.float64)], axis=1)
        reg = np.eye(emb_dim + 1, dtype=np.float64) * 35.0
        reg[emb_dim, emb_dim] = 1e-3
        med_old_norm = float(np.median(np.linalg.norm(W_old[1:-1], axis=1)))
        z_bg_old_max = z_old_max[N_pos:]
        for j, (row_idx, _) in enumerate(missing_chars):
            is_pos = np.zeros(M_tot, dtype=bool)
            is_pos[:N_pos] = pos_lab_arr == j
            weights = np.where(is_pos, 6.0, 1.0)
            targets = np.where(is_pos, z_old_max + 2.0, np.minimum(z_old_max - 6.0, -4.0))
            Xw = X_rd * weights[:, None]
            theta = np.linalg.solve(Xw.T @ X_rd + reg * 4.0, Xw.T @ targets)
            w_j = theta[:emb_dim]
            wn = float(np.linalg.norm(w_j))
            cap_norm = 0.85 * med_old_norm
            if wn > cap_norm:
                w_j = w_j * (cap_norm / (wn + 1e-8))
            bg_excess = (F_bg @ w_j) - z_bg_old_max
            b_cal = -float(np.max(bg_excess)) - 4.5
            W_init[row_idx] = w_j.astype(np.float32)
            b_init[row_idx] = np.float32(b_cal)

    return W_init, b_init, sorted(old_row_indices), sorted(new_row_indices), proj


@torch.no_grad()
def _recalibrate_student_gate(
    stu: D.PrunedNet,
    hW: torch.Tensor,
    hb: torch.Tensor,
    sample_pool: List[np.ndarray],
    blank_pool: List[np.ndarray],
    dev: str,
    gate_steps: int = 1200,
) -> float:
    """Recalibrate `stu.gate` (Conv1d 192->64->1) and compute conservative `tau` preserving >99.98% non-blank frames."""
    stu.eval()
    X_list, Y_list = [], []
    merged = [(a, False) for a in sample_pool] + [(b, True) for b in blank_pool]
    for i in range(0, len(merged), 32):
        sub = merged[i : i + 32]
        x, _, ws = CL.collate([(a, "") for a, _ in sub])
        x_d = x.to(dev)
        f = stu.feat(x_d).float()
        Tn = f.shape[2]
        nv = torch.clamp((ws.to(dev) * Tn + x_d.shape[3] - 1) // x_d.shape[3] + 1, max=Tn)
        m = torch.arange(Tn, device=dev)[None] < nv[:, None]
        lg = f.transpose(1, 2) @ hW.T + hb
        nb = lg.argmax(dim=-1) > 0
        for bi, (_, is_blank) in enumerate(sub):
            if is_blank:
                nb[bi] = False
        X_list.append(f.transpose(1, 2)[m].detach().cpu())
        Y_list.append(nb[m].float().detach().cpu())

    X = torch.cat(X_list, dim=0)
    Y = torch.cat(Y_list, dim=0)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(42))
    X = X[perm]
    Y = Y[perm]

    nva = max(64, len(X) // 5)
    Xv, Yv = X[:nva].to(dev), Y[:nva]
    Xt, Yt = X[nva:].to(dev), Y[nva:].to(dev)
    if len(Xt) < 32:
        Xt, Yt = Xv, Yv

    gate = stu.gate.to(dev).train()
    for p in gate.parameters():
        p.requires_grad_(True)
    with torch.enable_grad():
        gopt = torch.optim.AdamW(gate.parameters(), lr=2.0e-3, weight_decay=1e-4)
        gsch = torch.optim.lr_scheduler.CosineAnnealingLR(gopt, T_max=max(gate_steps, 1), eta_min=1e-4)
        pos_w = torch.tensor(8.0, device=dev)
        bs_g = min(4096, len(Xt))
        for _ in range(gate_steps):
            idx = torch.randint(0, len(Xt), (bs_g,), device=dev)
            z = gate(Xt[idx].T.unsqueeze(0))[0, 0]
            loss_g = F.binary_cross_entropy_with_logits(z, Yt[idx], pos_weight=pos_w)
            gopt.zero_grad(set_to_none=True)
            loss_g.backward()
            gopt.step()
            gsch.step()

    gate.eval()
    zv = gate(Xv.T.unsqueeze(0))[0, 0].detach().cpu().numpy()
    yv = Yv.numpy() > 0.5
    tau = float(np.quantile(zv[yv], 0.0002)) - 0.50 if yv.any() else -4.8
    missed = int(((zv <= tau) & yv).sum())
    pass_frac = float((zv > tau).mean())
    print(f"[Lite-v2 Gate] tau={tau:.3f} pass_frac={pass_frac:.3f} missed={missed}/{int(yv.sum())}", flush=True)
    return tau


def train_lite_v2(
    out_root: str,
    teacher_dir: str = "models/g4_clean_qat_int8",
    teacher_fp32_template: str = "models/g4_clean/line_body.onnx",
    base_lite_dir: str = "models/g3f_clean_lite_p70",
    det_lite_onnx: str = "models/d4_clean_lite/det.onnx",
    distill_steps: int = 6000,
    qat_steps: int = 2200,
    bs_distill: int = 32,
    bs_hard: int = 32,
    bs_blank: int = 8,
    seed: int = 20261213,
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

    t_dir = os.path.join(HERE, teacher_dir) if not os.path.isabs(teacher_dir) else teacher_dir
    t_tmpl = os.path.join(HERE, teacher_fp32_template) if not os.path.isabs(teacher_fp32_template) else teacher_fp32_template
    b_lite = os.path.join(HERE, base_lite_dir) if not os.path.isabs(base_lite_dir) else base_lite_dir
    d_lite = os.path.join(HERE, det_lite_onnx) if not os.path.isabs(det_lite_onnx) else det_lite_onnx

    teacher = ExactQDQTeacher(t_dir, t_tmpl, dev)
    new_chars = teacher.chars
    old_chars = open(os.path.join(b_lite, "chars.txt"), encoding="utf-8").read().rstrip("\n")

    CS.set_clean_charset("clean_v3")
    S.CHARS = new_chars
    S.C2I = {c: i + 1 for i, c in enumerate(new_chars)}
    S.KEEPSET = set(new_chars) - {S.OTHER}
    c2i_new = S.C2I
    added_chars = "".join(c for c in new_chars[:-1] if c not in set(old_chars[:-1]))

    print(
        f"[Lite-v2] Device={dev} | Vocab: {len(old_chars)} -> {len(new_chars)} (+{len(added_chars)} chars into lite & lite-int8)",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    real_crops = CQV2._harvest_demo_detector_crops(d_lite)
    val_syn = sorted([CS.line_sample_clean(rng, p_code=0.45) for _ in range(120)], key=lambda x: x[0].shape[1])
    val_o0 = sorted(
        [CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.25, p_o0_font=0.8) for _ in range(64)],
        key=lambda x: x[0].shape[1],
    )
    val_real = sorted(real_crops[:200], key=lambda x: x[0].shape[1]) if real_crops else val_syn[:100]

    regimes = (
        "audit_oov",
        "radical_dense",
        "labial_small",
        "skew_seal_long",
        "faint_cjk_ascii",
        "border_neg_no_i",
        "lite_table_homoglyph",
    )

    def render_any_hard(r_gen: np.random.Generator, reg: str) -> Tuple[np.ndarray, str, List[int]]:
        if reg == "lite_table_homoglyph":
            return _render_lite_table_homoglyph_crop(r_gen, c2i_new, jp_font_paths, gothic_paths)
        return CQV2._render_regime_crop(r_gen, reg, c2i_new, jp_font_paths, gothic_paths)

    rng_vh = np.random.default_rng(seed + 333)
    val_hard = [render_any_hard(rng_vh, regimes[i % len(regimes)]) for i in range(112)]
    val_blank = [_render_blank_or_border_crop(rng_vh) for _ in range(32)]

    @torch.no_grad()
    def teacher_decode_pool(pool_items: List[Tuple[np.ndarray, str]]) -> List[str]:
        preds: List[str] = []
        for i in range(0, len(pool_items), 32):
            x, _, ws = CL.collate(pool_items[i : i + 32])
            _, lg = teacher(x.to(dev))
            preds.extend(CL.decode(lg.transpose(1, 2), ws, new_chars, stride=2))
        return preds

    ref_real = teacher_decode_pool(val_real)
    ref_syn = teacher_decode_pool(val_syn)

    # =========================================================================
    # STAGE 1: FP32 Distillation + Hard CTC + Blank-Border Training
    # =========================================================================
    stu = _load_trainable_lite_student(os.path.join(b_lite, "line_body.onnx"), dev)
    W_init, b_init, old_rows, new_rows, proj = _init_expanded_lite_head_and_proj(
        stu,
        teacher,
        os.path.join(b_lite, "line_head.npz"),
        os.path.join(b_lite, "chars.txt"),
        new_chars,
        (val_real[:96] + val_syn[:96]),
        jp_font_paths,
        dev,
    )

    old_idx_t = torch.tensor(old_rows, dtype=torch.long, device=dev)
    new_idx_t = torch.tensor(new_rows, dtype=torch.long, device=dev)
    W_old_p = nn.Parameter(torch.from_numpy(W_init[old_rows].copy()).to(dev), requires_grad=True)
    b_old_p = nn.Parameter(torch.from_numpy(b_init[old_rows].copy()).to(dev), requires_grad=True)
    W_new_p = nn.Parameter(torch.from_numpy(W_init[new_rows].copy()).to(dev), requires_grad=True)
    b_new_p = nn.Parameter(torch.from_numpy(b_init[new_rows].copy()).to(dev), requires_grad=True)

    n_total_rows = len(new_chars) + 1
    emb_dim = W_init.shape[1]

    def assemble_lite_head(wo=W_old_p, bo=b_old_p, wn=W_new_p, bn=b_new_p) -> Tuple[torch.Tensor, torch.Tensor]:
        W_full = wo.new_empty((n_total_rows, emb_dim))
        b_full = bo.new_empty((n_total_rows,))
        W_full.index_copy_(0, old_idx_t, wo)
        b_full.index_copy_(0, old_idx_t, bo)
        if len(new_rows) > 0:
            W_full.index_copy_(0, new_idx_t, wn)
            b_full.index_copy_(0, new_idx_t, bn)
        return W_full, b_full

    added_set = set(added_chars)

    @torch.no_grad()
    def eval_lite(m_net, hW: torch.Tensor, hb: torch.Tensor) -> Tuple[float, float, float, float, float]:
        m_net.eval()
        pr_real, pr_syn, pr_hard, pr_blank = [], [], [], []
        for pool_items, out_l in ((val_real, pr_real), (val_syn, pr_syn)):
            for i in range(0, len(pool_items), 32):
                x, _, ws = CL.collate(pool_items[i : i + 32])
                f = m_net.feat(x.to(dev)).float()
                lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
                out_l.extend(CL.decode(lg, ws, new_chars, stride=2))
        for i in range(0, len(val_hard), 32):
            sub = val_hard[i : i + 32]
            x, ws, _, _ = CQV2._collate_hard(sub)
            f = m_net.feat(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            pr_hard.extend(CL.decode(lg, ws, new_chars, stride=2))
        x_b, _, ws_b = CL.collate([(b, "") for b in val_blank])
        f_b = m_net.feat(x_b.to(dev)).float()
        lg_b = (f_b.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
        pr_blank.extend(CL.decode(lg_b, ws_b, new_chars, stride=2))

        m_net.train()
        ag_r = float(np.mean([p == r for p, r in zip(pr_real, ref_real)]))
        ag_s = float(np.mean([p == r for p, r in zip(pr_syn, ref_syn)]))
        hd_acc = float(np.mean([p == it[1] for p, it in zip(pr_hard, val_hard)]))
        oov_items = [(p, it[1]) for p, it in zip(pr_hard, val_hard) if any(c in added_set for c in it[1])]
        oov_acc = float(np.mean([p == g for p, g in oov_items])) if oov_items else hd_acc
        blank_ok = float(np.mean([p == "" for p in pr_blank]))
        return ag_r, ag_s, hd_acc, oov_acc, blank_ok

    hW0, hb0 = assemble_lite_head()
    a0_r, a0_s, h0_acc, o0_acc, b0_ok = eval_lite(stu, hW0, hb0)
    print(
        f"[Lite-v2 FP32 Step 0] agree_real={a0_r:.4f} syn={a0_s:.4f} | hard={h0_acc:.4f} new_vocab={o0_acc:.4f} blank_clean={b0_ok:.4f}",
        flush=True,
    )

    best_fp32 = {
        "net": copy.deepcopy(stu.state_dict()),
        "W": hW0.detach().cpu(),
        "b": hb0.detach().cpu(),
    }
    best_fp32_sc = a0_r + 0.50 * h0_acc + 0.25 * o0_acc + 0.15 * b0_ok

    regime_probs = np.array([0.18, 0.16, 0.13, 0.14, 0.15, 0.06, 0.18], dtype=np.float64)
    regime_probs /= regime_probs.sum()

    dist_buffer: List[Tuple[np.ndarray, str]] = (
        list(real_crops)
        + list(val_syn)
        + list(val_o0)
        + [(_render_blank_or_border_crop(rng), "") for _ in range(48)]
    )
    hard_buffer: List[Tuple[np.ndarray, str, List[int]]] = [
        render_any_hard(rng, str(rng.choice(regimes, p=regime_probs)))
        for _ in range(min(384, max(64, bs_hard * 4)))
    ]
    blank_buffer: List[np.ndarray] = [_render_blank_or_border_crop(rng) for _ in range(96)]

    W_old_anchor = W_old_p.detach().clone()
    b_old_anchor = b_old_p.detach().clone()
    is_new_class_mask = torch.zeros(n_total_rows, dtype=torch.bool, device=dev)
    if len(new_rows) > 0:
        is_new_class_mask[new_idx_t] = True

    if distill_steps > 0:
        body_keys = list(stu.body.P.keys())
        n_freeze_stem = int(round(len(body_keys) * 0.30))
        for pk in body_keys[:n_freeze_stem]:
            stu.body.P[pk].requires_grad_(False)
        body_dec = [p for p in stu.body.P.values() if p.requires_grad and p.dim() > 1]
        body_nod = [p for p in stu.body.P.values() if p.requires_grad and p.dim() <= 1]
        opt = torch.optim.AdamW(
            [
                {"params": body_dec, "lr": 1.4e-4, "weight_decay": 1e-5},
                {"params": body_nod, "lr": 1.4e-4, "weight_decay": 0.0},
                {"params": list(proj.parameters()), "lr": 4.0e-4, "weight_decay": 1e-5},
                {"params": [W_old_p, b_old_p], "lr": 2.2e-4, "weight_decay": 0.0},
                {"params": [W_new_p, b_new_p], "lr": 9.0e-4, "weight_decay": 0.0},
            ]
        )
        warmup_steps = max(2, int(distill_steps * 0.08))
        def _lr_lambda(s_idx: int) -> float:
            if s_idx < warmup_steps:
                return float(s_idx + 1) / float(warmup_steps)
            prog = float(s_idx - warmup_steps) / float(max(1, distill_steps - warmup_steps))
            return 0.08 + 0.92 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, prog))))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        ctc_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

        ema_stu = copy.deepcopy(stu).eval()
        ema_Wo = W_old_p.detach().clone()
        ema_bo = b_old_p.detach().clone()
        ema_Wn = W_new_p.detach().clone()
        ema_bn = b_new_p.detach().clone()

        eval_every = max(1, min(400, max(8, distill_steps // 5)))
        log_every = max(1, min(200, max(4, distill_steps // 10)))
        t0 = time.time()
        stu.train()

        T_temp = 1.5
        for step in range(1, distill_steps + 1):
            n_ref = 4 if distill_steps >= 200 else 2
            for _ in range(n_ref):
                reg_pick = str(rng.choice(regimes, p=regime_probs))
                hard_buffer[int(rng.integers(len(hard_buffer)))] = render_any_hard(rng, reg_pick)
            if step % 2 == 0:
                blank_buffer[int(rng.integers(len(blank_buffer)))] = _render_blank_or_border_crop(rng)
            if step % 3 == 0:
                if rng.random() < 0.14:
                    d_samp = (_render_blank_or_border_crop(rng), "")
                elif rng.random() < 0.30:
                    d_samp = CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.25, p_o0_font=0.75)
                else:
                    d_samp = CS.line_sample_clean(rng, p_code=0.42, p_lowres=0.22)
                if len(dist_buffer) < 1200:
                    dist_buffer.append(d_samp)
                else:
                    rep_i = int(rng.integers(len(real_crops), len(dist_buffer)))
                    dist_buffer[rep_i] = d_samp

            # 1. Full 3,460-class Teacher Distillation
            d_batch = [dist_buffer[int(rng.integers(len(dist_buffer)))] for _ in range(bs_distill)]
            x_d, _, ws_d = CL.collate(d_batch)
            x_d = x_d.to(dev, non_blocking=True)
            ws_d = ws_d.to(dev)

            with torch.no_grad():
                fT, lgT = teacher(x_d)

            fS_d = stu.feat(x_d).float()
            hW_cur, hb_cur = assemble_lite_head()
            lgS_d = fS_d.transpose(1, 2) @ hW_cur.T + hb_cur

            Tn_d = fS_d.shape[2]
            nv_d = torch.clamp((ws_d * Tn_d + x_d.shape[3] - 1) // x_d.shape[3] + 1, max=Tn_d)
            m_d = torch.arange(Tn_d, device=dev)[None] < nv_d[:, None]

            other_idx = lgT.shape[-1] - 1
            t_top = lgT[m_d].argmax(-1)
            not_tofu = (t_top != other_idx).float()

            pT = F.softmax(lgT[m_d] / T_temp, dim=-1)
            lS = F.log_softmax(lgS_d[m_d] / T_temp, dim=-1)
            tok_kl = F.kl_div(lS, pT, reduction="none").sum(-1) * (T_temp * T_temp)
            w_tok = torch.where(t_top > 0, 2.2, 1.0) * not_tofu
            loss_kl = (tok_kl * w_tok).sum() / w_tok.sum().clamp(min=1.0)

            fS_proj = proj(fS_d.transpose(1, 2)[m_d])
            fT_m = fT.transpose(1, 2)[m_d]
            denom = (fT_m**2).mean().clamp(min=1e-6)
            loss_mse = ((fS_proj - fT_m) ** 2).mean() / denom

            # Keep 106 newly added classes quiet on frames where teacher predicts an existing old class
            if len(new_rows) > 0:
                lg_valid_d = lgS_d[m_d]
                not_new_t = (~is_new_class_mask[t_top]).float() * not_tofu
                max_old_d = lg_valid_d[:, old_idx_t[:-1]].detach().amax(dim=-1)
                max_new_d = lg_valid_d[:, new_idx_t].amax(dim=-1)
                loss_new_quiet = ((F.relu(max_new_d - (max_old_d - 2.6)) ** 2) * not_new_t).sum() / not_new_t.sum().clamp(min=1.0)
            else:
                loss_new_quiet = loss_kl * 0.0

            # 2. Hard-Regime CTC + No-Tofu
            h_batch = [hard_buffer[int(rng.integers(len(hard_buffer)))] for _ in range(bs_hard)]
            x_h, ws_h, flat_t, t_lens = CQV2._collate_hard(h_batch)
            x_h = x_h.to(dev, non_blocking=True)
            ws_h = ws_h.to(dev)
            flat_t = flat_t.to(dev)
            t_lens = t_lens.to(dev)

            fS_h = stu.feat(x_h).float()
            lgS_h = fS_h.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_h = fS_h.shape[2]
            in_lens = torch.clamp((ws_h * Tn_h + x_h.shape[3] - 1) // x_h.shape[3] + 1, max=Tn_h)
            logp_ctc = F.log_softmax(lgS_h, dim=-1).transpose(0, 1)
            loss_ctc = ctc_fn(logp_ctc, flat_t, in_lens, t_lens)

            m_h = torch.arange(Tn_h, device=dev)[None] < in_lens[:, None]
            max_valid_h = lgS_h[m_h][:, :-1].detach().amax(dim=-1)
            tofu_h = lgS_h[m_h][:, -1]
            loss_no_tofu = (F.relu(tofu_h - (max_valid_h - 2.0)) ** 2).mean()

            # 3. Blank / Ruled-Border Negative Supervision (all valid frames -> CTC blank 0)
            b_batch = [(blank_buffer[int(rng.integers(len(blank_buffer)))], "") for _ in range(bs_blank)]
            x_b, _, ws_b = CL.collate(b_batch)
            x_b = x_b.to(dev, non_blocking=True)
            fS_b = stu.feat(x_b).float()
            lgS_b = fS_b.transpose(1, 2) @ hW_cur.T + hb_cur
            Tn_b = fS_b.shape[2]
            nv_b = torch.clamp((ws_b.to(dev) * Tn_b + x_b.shape[3] - 1) // x_b.shape[3] + 1, max=Tn_b)
            m_b = torch.arange(Tn_b, device=dev)[None] < nv_b[:, None]
            lg_bv = lgS_b[m_b]
            loss_blank = F.cross_entropy(lg_bv, torch.zeros(lg_bv.shape[0], dtype=torch.long, device=dev))

            loss_old_anc = ((W_old_p - W_old_anchor) ** 2).mean() + 0.2 * ((b_old_p - b_old_anchor) ** 2).mean()
            loss = 2.2 * loss_kl + 1.0 * loss_mse + 0.45 * loss_new_quiet + 0.65 * loss_ctc + 0.30 * loss_no_tofu + 0.45 * loss_blank + 1.5e-2 * loss_old_anc

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in stu.parameters() if p.requires_grad]
                + list(proj.parameters())
                + [W_old_p, b_old_p, W_new_p, b_new_p],
                2.5,
            )
            opt.step()
            sched.step()

            d_ema = min(0.996, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pa, pb in zip(ema_stu.parameters(), stu.parameters()):
                    if pa.is_floating_point():
                        pa.lerp_(pb, 1.0 - d_ema)
                for ba, bb in zip(ema_stu.buffers(), stu.buffers()):
                    ba.copy_(bb)
                ema_Wo.lerp_(W_old_p, 1.0 - d_ema)
                ema_bo.lerp_(b_old_p, 1.0 - d_ema)
                ema_Wn.lerp_(W_new_p, 1.0 - d_ema)
                ema_bn.lerp_(b_new_p, 1.0 - d_ema)

            if step % log_every == 0 or step == distill_steps:
                print(
                    f"[Lite-v2 FP32 step {step:4d}/{distill_steps}] kl={loss_kl.item():.4f} mse={loss_mse.item():.4f} "
                    f"ctc={loss_ctc.item():.4f} blank={loss_blank.item():.4f} ({step/max(time.time()-t0, 1e-6):.1f} it/s)",
                    flush=True,
                )

            if step % eval_every == 0 or step == distill_steps:
                eW, eb = assemble_lite_head(ema_Wo, ema_bo, ema_Wn, ema_bn)
                er, es, eh, eo, ebk = eval_lite(ema_stu, eW, eb)
                cW, cb = assemble_lite_head()
                rr, rs, rh, ro, rbk = eval_lite(stu, cW, cb)
                sc_e = er + 0.50 * eh + 0.25 * eo + 0.15 * ebk
                sc_r = rr + 0.50 * rh + 0.25 * ro + 0.15 * rbk
                print(
                    f"  val ema: agree_real={er:.4f} syn={es:.4f} hard={eh:.4f} new={eo:.4f} blank={ebk:.3f} | "
                    f"raw: agree_real={rr:.4f} hard={rh:.4f} new={ro:.4f} blank={rbk:.3f}",
                    flush=True,
                )
                for c_sc, c_bk, c_net, c_W, c_b, tag in (
                    (sc_e, ebk, ema_stu, eW, eb, "ema"),
                    (sc_r, rbk, stu, cW, cb, "raw"),
                ):
                    if (distill_steps < 200 or c_bk >= 0.90) and c_sc >= best_fp32_sc:
                        best_fp32_sc = c_sc
                        best_fp32 = {
                            "net": copy.deepcopy(c_net.state_dict()),
                            "W": c_W.detach().cpu(),
                            "b": c_b.detach().cpu(),
                        }
                        print(f"  -> new best FP32 ({tag}, score={best_fp32_sc:.4f})", flush=True)

    stu.load_state_dict(best_fp32["net"])
    stu.eval()
    W_fp32_t = best_fp32["W"].to(dev)
    b_fp32_t = best_fp32["b"].to(dev)
    fp32_ag_r, fp32_ag_s, fp32_hd, fp32_oov, fp32_bk = eval_lite(stu, W_fp32_t, b_fp32_t)
    stu.eval()

    gate_sample_pool = [a for a, _ in val_real[:120]] + [a for a, _ in val_syn[:120]] + [a for a, _, _ in val_hard[:80]]
    tau_fp32 = _recalibrate_student_gate(
        stu,
        W_fp32_t,
        b_fp32_t,
        gate_sample_pool,
        blank_buffer[:48],
        dev,
        gate_steps=1200 if distill_steps >= 200 else 120,
    )

    out_fp32_dir = os.path.join(out_root, "g3f_clean_lite_p70")
    os.makedirs(out_fp32_dir, exist_ok=True)
    fp32_onnx_path = os.path.join(out_fp32_dir, "line_body.onnx")
    D.export_body(
        copy.deepcopy(stu).cpu().float(),
        fp32_onnx_path,
        {
            "tau": f"{tau_fp32:.6f}",
            "head": "line_head.npz",
            "teacher": "g4_clean_qat_int8",
            "shape": "p70",
            "lineage": "commercial_clean",
        },
    )
    W_fp32_np = best_fp32["W"].numpy().astype(np.float32)
    b_fp32_np = best_fp32["b"].numpy().astype(np.float32)
    np.savez(os.path.join(out_fp32_dir, "line_head.npz"), W=W_fp32_np, b=b_fp32_np, tau=np.float32(tau_fp32))
    open(os.path.join(out_fp32_dir, "chars.txt"), "w", encoding="utf-8").write(new_chars)

    fp32_mb = round(os.path.getsize(fp32_onnx_path) / (1024 * 1024), 3)
    rd_fp32 = LineReader(fp32_onnx_path, threads=4)
    ref_fp32_real, _ = rd_fp32([a for a, _ in val_real])
    print(
        f"[Lite-v2 FP32 DONE] size={fp32_mb:.3f}MB agree_teacher={fp32_ag_r:.4f} hard={fp32_hd:.4f} blank_clean={fp32_bk:.3f} head_frac={rd_fp32.frac:.3f}",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: QAT-INT8 (`g3f_clean_lite_p70_int8`, ~0.80 MB Static QDQ INT8)
    # =========================================================================
    out_int8_dir = os.path.join(out_root, "g3f_clean_lite_p70_int8")
    os.makedirs(out_int8_dir, exist_ok=True)
    pre_onnx = os.path.join(out_int8_dir, "_pre_lite.onnx")
    nodes_to_exclude, q_act_tensors, q_weight_tensors = CQ.discover_qdq_targets(fp32_onnx_path, pre_onnx)

    qnet = CQ.QATBodyNet(pre_onnx, q_act_tensors, q_weight_tensors).to(dev)
    for p in qnet.gate.parameters():
        p.requires_grad_(False)
    for p in stu.parameters():
        p.requires_grad_(False)
    stu.eval()

    # Build 32 x 16 x 512 calibration strips
    cal_pool = [a for a, _ in val_real] + [a for a, _ in val_syn] + [a for a, _, _ in val_hard[:56]] + blank_buffer[:16]
    cal_strips = []
    rng_cal = np.random.default_rng(17)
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

    qnet.eval()
    qnet.start_calib()
    with torch.no_grad():
        for st in cal_strips:
            qnet.feat(torch.from_numpy(st["image"]).to(dev))
    qnet.end_calib()
    qnet.freeze_observers()

    W_q = nn.Parameter(torch.from_numpy(W_fp32_np.copy()).to(dev), requires_grad=True)
    b_q = nn.Parameter(torch.from_numpy(b_fp32_np.copy()).to(dev), requires_grad=True)
    W_q_anchor = W_q.detach().clone()
    b_q_anchor = b_q.detach().clone()

    @torch.no_grad()
    def eval_qnet(m_q, hW: torch.Tensor, hb: torch.Tensor) -> Tuple[float, float, float]:
        m_q.eval()
        pq_r, pq_h, pq_b = [], [], []
        for i in range(0, len(val_real), 32):
            x, _, ws = CL.collate(val_real[i : i + 32])
            f = m_q.feat(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            pq_r.extend(CL.decode(lg, ws, new_chars, stride=2))
        for i in range(0, len(val_hard), 32):
            sub = val_hard[i : i + 32]
            x, ws, _, _ = CQV2._collate_hard(sub)
            f = m_q.feat(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            pq_h.extend(CL.decode(lg, ws, new_chars, stride=2))
        x_b, _, ws_b = CL.collate([(b, "") for b in val_blank])
        f_b = m_q.feat(x_b.to(dev)).float()
        lg_b = (f_b.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
        pq_b.extend(CL.decode(lg_b, ws_b, new_chars, stride=2))
        m_q.train()
        ag_fp32 = float(np.mean([p == r for p, r in zip(pq_r, ref_fp32_real)]))
        hd_a = float(np.mean([p == it[1] for p, it in zip(pq_h, val_hard)]))
        bk_a = float(np.mean([p == "" for p in pq_b]))
        return ag_fp32, hd_a, bk_a

    qa0, qh0, qb0 = eval_qnet(qnet, W_q, b_q)
    print(f"[Lite-v2 QAT Step 0] agree_fp32={qa0:.4f} hard={qh0:.4f} blank_clean={qb0:.3f}", flush=True)

    best_qat = {
        "net": copy.deepcopy(qnet.state_dict()),
        "W": W_q.detach().cpu(),
        "b": b_q.detach().cpu(),
    }
    best_qat_sc = qa0 + 0.40 * qh0 + 0.15 * qb0

    if qat_steps > 0:
        if qat_steps >= 200:
            for m_fq in qnet.act_fq.values():
                m_fq.frozen.fill_(0)

        q_dec = [p for p in qnet.P.values() if p.requires_grad and p.dim() > 1]
        q_nod = [p for p in qnet.P.values() if p.requires_grad and p.dim() <= 1]
        qopt = torch.optim.AdamW(
            [
                {"params": q_dec, "lr": 3.5e-5, "weight_decay": 1e-5},
                {"params": q_nod, "lr": 3.5e-5, "weight_decay": 0.0},
                {"params": [W_q, b_q], "lr": 8.0e-5, "weight_decay": 0.0},
            ]
        )
        qsched = torch.optim.lr_scheduler.CosineAnnealingLR(qopt, T_max=max(qat_steps, 1), eta_min=1e-6)
        ctc_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

        ema_q = copy.deepcopy(qnet).eval()
        ema_Wq = W_q.detach().clone()
        ema_bq = b_q.detach().clone()

        freeze_at = max(1, int(qat_steps * 0.35))
        q_eval_every = max(1, min(250, max(6, qat_steps // 5)))
        q_log_every = max(1, min(200, max(4, qat_steps // 10)))
        t_q0 = time.time()
        qnet.train()

        for step in range(1, qat_steps + 1):
            if step == freeze_at:
                qnet.freeze_observers()
                if qat_steps >= 200:
                    best_qat_sc = -1.0

            d_batch = [dist_buffer[int(rng.integers(len(dist_buffer)))] for _ in range(bs_distill)]
            x_d, _, ws_d = CL.collate(d_batch)
            x_d = x_d.to(dev, non_blocking=True)
            ws_d = ws_d.to(dev)

            with torch.no_grad():
                fF = stu.feat(x_d).float()
                lgF = fF.transpose(1, 2) @ W_fp32_t.T + b_fp32_t

            fQ = qnet.feat(x_d).float()
            lgQ = fQ.transpose(1, 2) @ W_q.T + b_q

            Tn_d = fQ.shape[2]
            nv_d = torch.clamp((ws_d * Tn_d + x_d.shape[3] - 1) // x_d.shape[3] + 1, max=Tn_d)
            m_d = torch.arange(Tn_d, device=dev)[None] < nv_d[:, None]

            pF = F.softmax(lgF[m_d], dim=-1)
            lQ = F.log_softmax(lgQ[m_d], dim=-1)
            f_top = lgF[m_d].argmax(-1)
            w_tok = torch.where(f_top > 0, 2.0, 1.0)
            loss_kl = (F.kl_div(lQ, pF, reduction="none").sum(-1) * w_tok).sum() / w_tok.sum().clamp(min=1.0)

            denom = (fF**2).mean(1)[m_d].mean().clamp(min=1e-6)
            loss_mse = ((fQ - fF) ** 2).mean(1)[m_d].mean() / denom

            h_batch = [hard_buffer[int(rng.integers(len(hard_buffer)))] for _ in range(bs_hard // 2)]
            x_h, ws_h, flat_t, t_lens = CQV2._collate_hard(h_batch)
            x_h = x_h.to(dev, non_blocking=True)
            ws_h = ws_h.to(dev)
            fQ_h = qnet.feat(x_h).float()
            lgQ_h = fQ_h.transpose(1, 2) @ W_q.T + b_q
            Tn_h = fQ_h.shape[2]
            in_lens = torch.clamp((ws_h * Tn_h + x_h.shape[3] - 1) // x_h.shape[3] + 1, max=Tn_h)
            loss_ctc = ctc_fn(F.log_softmax(lgQ_h, dim=-1).transpose(0, 1), flat_t.to(dev), in_lens, t_lens.to(dev))

            b_batch = [(blank_buffer[int(rng.integers(len(blank_buffer)))], "") for _ in range(max(4, bs_blank // 2))]
            x_b, _, ws_b = CL.collate(b_batch)
            x_b = x_b.to(dev, non_blocking=True)
            fQ_b = qnet.feat(x_b).float()
            lgQ_b = fQ_b.transpose(1, 2) @ W_q.T + b_q
            Tn_b = fQ_b.shape[2]
            nv_b = torch.clamp((ws_b.to(dev) * Tn_b + x_b.shape[3] - 1) // x_b.shape[3] + 1, max=Tn_b)
            m_b = torch.arange(Tn_b, device=dev)[None] < nv_b[:, None]
            lg_bv = lgQ_b[m_b]
            loss_blank = F.cross_entropy(lg_bv, torch.zeros(lg_bv.shape[0], dtype=torch.long, device=dev))

            loss_anc = ((W_q - W_q_anchor) ** 2).mean() + 0.2 * ((b_q - b_q_anchor) ** 2).mean()
            qloss = 2.4 * loss_kl + 1.8 * loss_mse + 0.35 * loss_ctc + 0.30 * loss_blank + 2.5e-2 * loss_anc

            qopt.zero_grad(set_to_none=True)
            qloss.backward()
            nn.utils.clip_grad_norm_([p for p in qnet.parameters() if p.requires_grad] + [W_q, b_q], 2.0)
            qopt.step()
            qsched.step()

            d_ema = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pa, pb in zip(ema_q.parameters(), qnet.parameters()):
                    if pa.is_floating_point():
                        pa.lerp_(pb, 1.0 - d_ema)
                for ba, bb in zip(ema_q.buffers(), qnet.buffers()):
                    ba.copy_(bb)
                ema_Wq.lerp_(W_q, 1.0 - d_ema)
                ema_bq.lerp_(b_q, 1.0 - d_ema)

            if step % q_log_every == 0 or step == qat_steps:
                print(
                    f"[Lite-v2 QAT step {step:4d}/{qat_steps}] kl={loss_kl.item():.4f} mse={loss_mse.item():.4f} "
                    f"ctc={loss_ctc.item():.4f} blank={loss_blank.item():.4f} ({step/max(time.time()-t_q0, 1e-6):.1f} it/s)",
                    flush=True,
                )

            if step % q_eval_every == 0 or step == qat_steps:
                ea, eh, eb = eval_qnet(ema_q, ema_Wq, ema_bq)
                ra, rh, rb = eval_qnet(qnet, W_q, b_q)
                sc_e = ea + 0.40 * eh + 0.15 * eb
                sc_r = ra + 0.40 * rh + 0.15 * rb
                print(
                    f"  qat val ema: agree_fp32={ea:.4f} hard={eh:.4f} blank={eb:.3f} | "
                    f"raw: agree_fp32={ra:.4f} hard={rh:.4f} blank={rb:.3f}",
                    flush=True,
                )
                if qat_steps < 200 or step >= freeze_at:
                    for c_sc, c_ag, c_net, c_W, c_b, tag in (
                        (sc_e, ea, ema_q, ema_Wq, ema_bq, "ema"),
                        (sc_r, ra, qnet, W_q, b_q, "raw"),
                    ):
                        if (qat_steps < 200 or c_ag >= 0.930) and c_sc >= best_qat_sc:
                            best_qat_sc = c_sc
                            best_qat = {
                                "net": copy.deepcopy(c_net.state_dict()),
                                "W": c_W.detach().cpu(),
                                "b": c_b.detach().cpu(),
                            }
                            print(f"  -> new best QAT ({tag}, score={best_qat_sc:.4f})", flush=True)

    qnet.load_state_dict(best_qat["net"])
    qnet.eval()
    W_int8_np = best_qat["W"].numpy().astype(np.float32)
    b_int8_np = best_qat["b"].numpy().astype(np.float32)
    np.savez(os.path.join(out_int8_dir, "line_head.npz"), W=W_int8_np, b=b_int8_np, tau=np.float32(tau_fp32))
    open(os.path.join(out_int8_dir, "chars.txt"), "w", encoding="utf-8").write(new_chars)

    updated_pre = os.path.join(out_int8_dir, "_updated_pre_lite.onnx")
    CQ._write_updated_pre_onnx(pre_onnx, qnet, updated_pre)

    class _CalReader(CalibrationDataReader):
        def __init__(self, items):
            self.items = iter(items)

        def get_next(self):
            return next(self.items, None)

    cand_a = os.path.join(out_int8_dir, "_cand_a.onnx")
    cand_b = os.path.join(out_int8_dir, "_cand_b.onnx")
    int8_onnx_path = os.path.join(out_int8_dir, "line_body.onnx")

    have_a = False
    try:
        mp_u = onnx.load(updated_pre)
        all_t = {mp_u.graph.input[0].name} | {o for n in mp_u.graph.node for o in n.output if o}
        range_map = {k: TensorData(lowest=np.float32(0.0), highest=np.float32(10.0)) for k in all_t}
        for k, (lo, hi) in qnet.get_act_ranges().items():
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
        CQ._attach_meta(cand_a, tau_fp32)
        have_a = True
    except Exception as exc:
        print(f"[Lite-v2 QAT] Candidate A skipped: {exc}", flush=True)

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
    CQ._attach_meta(cand_b, tau_fp32)

    val_real_crops = [a for a, _ in val_real]
    val_hard_crops = [a for a, _, _ in val_hard]
    best_tag, best_ort_sc, best_ag, best_hd, best_bytes = "", -1.0, 0.0, 0.0, b""
    for tag, p_cand in ([("A_qat_exact", cand_a)] if have_a else []) + [("B_qat_minmax", cand_b)]:
        shutil.copy2(p_cand, int8_onnx_path)
        rq = LineReader(int8_onnx_path, threads=4)
        pq_r, _ = rq(val_real_crops)
        pq_h, _ = rq(val_hard_crops)
        pq_b, _ = rq(val_blank)
        ag_r = float(np.mean([a == b for a, b in zip(ref_fp32_real, pq_r)]))
        hd_a = float(np.mean([p == it[1] for p, it in zip(pq_h, val_hard)]))
        bk_a = float(np.mean([p == "" for p in pq_b]))
        sc = (10.0 if ag_r >= 0.930 else 0.0) + ag_r + 0.45 * hd_a + 0.15 * bk_a
        print(
            f"  [ORT INT8 Export {tag:14s}] agree_fp32={ag_r:.4f} hard_acc={hd_a:.4f} "
            f"blank_clean={bk_a:.3f} head_frac={rq.frac:.3f} size={os.path.getsize(int8_onnx_path)/1048576:.3f}MB",
            flush=True,
        )
        if sc > best_ort_sc:
            best_ort_sc, best_ag, best_hd, best_tag = sc, ag_r, hd_a, tag
            best_bytes = open(int8_onnx_path, "rb").read()

    open(int8_onnx_path, "wb").write(best_bytes)
    for tmp in (pre_onnx, updated_pre, cand_a, cand_b):
        if os.path.exists(tmp):
            os.remove(tmp)

    int8_mb = round(os.path.getsize(int8_onnx_path) / (1024 * 1024), 3)
    print(
        f"[Lite-v2 INT8 DONE] winner={best_tag} size={int8_mb:.3f}MB agree_fp32={best_ag:.4f} hard_acc={best_hd:.4f}",
        flush=True,
    )

    summary = {
        "old_vocab_size": len(old_chars),
        "new_vocab_size": len(new_chars),
        "added_chars_count": len(added_chars),
        "fp32": {
            "line_body_mb": fp32_mb,
            "teacher_real_agree": round(fp32_ag_r, 4),
            "hard_val_acc": round(fp32_hd, 4),
            "blank_clean_rate": round(fp32_bk, 4),
            "tau": round(tau_fp32, 4),
        },
        "int8": {
            "winner": best_tag,
            "line_body_mb": int8_mb,
            "fp32_real_agree": round(best_ag, 4),
            "hard_val_acc": round(best_hd, 4),
        },
    }
    summary_path = os.path.join(out_root, "lite_v2_train_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Summary] Wrote {summary_path}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Distill & QAT-INT8 `g3f_clean_lite_p70` + `g3f_clean_lite_p70_int8` (clean_v3 3,459 chars).")
    ap.add_argument("out_dir", help="Output directory for g3f_clean_lite_p70/ and g3f_clean_lite_p70_int8/")
    ap.add_argument("--distill-steps", type=int, default=6000)
    ap.add_argument("--qat-steps", type=int, default=2200)
    ap.add_argument("--bs-distill", type=int, default=32)
    ap.add_argument("--bs-hard", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke test (16 distill + 12 QAT steps)")
    args = ap.parse_args()

    d_steps = 16 if args.smoke else args.distill_steps
    q_steps = 12 if args.smoke else args.qat_steps
    bs_d = 8 if args.smoke else args.bs_distill
    bs_h = 8 if args.smoke else args.bs_hard
    bs_b = 4 if args.smoke else 8

    train_lite_v2(
        out_root=os.path.abspath(args.out_dir),
        distill_steps=d_steps,
        qat_steps=q_steps,
        bs_distill=bs_d,
        bs_hard=bs_h,
        bs_blank=bs_b,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
