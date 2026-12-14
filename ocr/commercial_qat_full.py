#!/usr/bin/env python3
"""100% commercial-clean 自己蒸留 QAT による行読み取りモデルの「全段 INT8 化」。

背景:
  `models/g4_clean_qat_int8` は後段(cnn.9 / seq.*)だけが QDQ INT8 で、推論時間の約 6 割を占める前段
  `cnn.2`〜`cnn.8` の Conv が FP32 のまま残っている。`g1_clean`(2段目)と `code_clean`(英数字専用)は全層 FP32。
  本スクリプトは現行モデル自身を教師にして(ラベル不要の自己蒸留)、残りの Conv を QDQ INT8 化する。

方針:
  - 教師 = 現行モデル(QDQ 元は FakeQuant で 1 対 1 に再構成、FP32 元はそのまま)。重みは教師から引き継ぐ。
  - 入力直後の Conv・埋め込み(`emb`)・空白ゲート(`gate`)は FP32 のまま残し、分類ヘッド(`line_head.npz`)と
    `tau` は教師のものを変更しない。後段のしきい値や確信度の意味を保つため。
  - 損失 = 教師ロジットへの KL(非空白フレームを 2 倍) + 正規化した特徴 MSE。
  - 学習画像は開放フォントの合成行・極小/つぶれ行・`demo_samples` の検出切り抜きのみ(ラベル不使用)。
  - 書き出しは ORT の QDQ(per-channel INT8 重み / UINT8 活性)。教師 ONNX との読み取り一致率と速度を出力する。

使い方:
  FONT_DIR=/path/to/fonts_free python3 commercial_qat_full.py models/g4_clean_qat_int8 /out/g4_clean_qat_int8_full \
      --kind qdq --fp32-template models/g4_clean/line_body.onnx --steps 12000
  FONT_DIR=... python3 commercial_qat_full.py models/g1_clean /out/g1_clean_int8 --kind fp32 --steps 8000
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnx
from onnx import numpy_helper as nh
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_qat as CQ
import commercial_synth as CS
import free_fonts
from ocr_pipe import LineReader

S = CS.S
MAIN_CHARS_DIR = os.path.join(HERE, "models", "g4_clean_qat_int8")


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(HERE, p)


def dequantize_qdq_to_template(qdq_onnx: str, fp32_template: str, out_onnx: str) -> Dict[str, Tuple[float, float]]:
    """QDQ モデルの逆量子化済み重みを同構造の FP32 テンプレートへ書き戻し、既存の活性レンジ(テンソル名 → (min, max))を返す。"""
    m_qdq = onnx.load(qdq_onnx)
    m_fp32 = onnx.load(fp32_template)
    inits_q = {i.name: nh.to_array(i) for i in m_qdq.graph.initializer}
    dq_map: Dict[str, np.ndarray] = {}
    for n in m_qdq.graph.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in inits_q:
            x = inits_q[n.input[0]].astype(np.float32)
            sc = inits_q[n.input[1]].astype(np.float32)
            zp = inits_q[n.input[2]].astype(np.float32) if len(n.input) > 2 and n.input[2] in inits_q else np.zeros_like(sc)
            axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
            if sc.ndim == 1 and x.ndim > 1:
                shape = [1] * x.ndim
                shape[axis] = -1
                sc = sc.reshape(shape)
                zp = zp.reshape(shape)
            dq_map[n.output[0]] = (x - zp) * sc
    convs_q = [n for n in m_qdq.graph.node if n.op_type == "Conv"]
    convs_f = [n for n in m_fp32.graph.node if n.op_type == "Conv"]
    assert len(convs_q) == len(convs_f), f"Conv 数が一致しません: {len(convs_q)} vs {len(convs_f)}"
    init_f = {i.name: i for i in m_fp32.graph.initializer}
    for cq, cf in zip(convs_q, convs_f):
        wq = dq_map[cq.input[1]] if cq.input[1] in dq_map else inits_q[cq.input[1]].astype(np.float32)
        init_f[cf.input[1]].CopyFrom(nh.from_array(wq.astype(np.float32), name=cf.input[1]))
        if len(cq.input) > 2 and len(cf.input) > 2:
            bq = dq_map[cq.input[2]] if cq.input[2] in dq_map else inits_q[cq.input[2]].astype(np.float32)
            init_f[cf.input[2]].CopyFrom(nh.from_array(bq.astype(np.float32), name=cf.input[2]))
    onnx.save(m_fp32, out_onnx)
    ranges: Dict[str, Tuple[float, float]] = {}
    for n in m_qdq.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] not in inits_q:
            sc = float(inits_q[n.input[1]].reshape(-1)[0])
            zp = float(inits_q[n.input[2]].reshape(-1)[0])
            ranges[n.input[0]] = (-zp * sc, (255.0 - zp) * sc)
    return ranges


def discover_targets(body_onnx: str, pre_onnx: str, fp32_prefixes: Tuple[str, ...]):
    """`CQ.discover_qdq_targets` の除外範囲を指定できる版。先頭 Conv と末尾 3 Conv(emb / gate×2)は常に FP32 のまま残す。"""
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    quant_pre_process(body_onnx, pre_onnx, skip_symbolic_shape=True)
    mp = onnx.load(pre_onnx)
    for idx, n in enumerate(mp.graph.node):
        if not n.name:
            n.name = f"{n.op_type}_{idx}"
    onnx.save(mp, pre_onnx)

    convs = [(n.name, n.output[0]) for n in mp.graph.node if n.op_type == "Conv"]
    relus = {n.input[0]: n.name for n in mp.graph.node if n.op_type == "Relu"}
    excl_convs = [convs[0], convs[-3], convs[-2], convs[-1]]
    excl_names = {nm for nm, _ in excl_convs}
    excl = {n.name for n in mp.graph.node if n.op_type in ("Conv", "Relu") and (n.name in excl_names or (fp32_prefixes and n.name.startswith(fp32_prefixes)))}
    excl.update(relus[o] for _, o in excl_convs if o in relus)
    nodes_to_exclude = sorted(excl)

    class _Dummy(CalibrationDataReader):
        def __init__(self):
            self._it = iter([{mp.graph.input[0].name: np.ones((2, 1, 32, 320), dtype=np.float32)}])

        def get_next(self):
            return next(self._it, None)

    dry = pre_onnx + ".dry.onnx"
    quantize_static(pre_onnx, dry, _Dummy(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True, op_types_to_quantize=["Conv", "Relu"], nodes_to_exclude=nodes_to_exclude, calibrate_method=CalibrationMethod.MinMax)
    md = onnx.load(dry)
    q_act = sorted({n.input[0] for n in md.graph.node if n.op_type == "QuantizeLinear"})
    os.remove(dry)
    q_wt = {n.input[1] for n in mp.graph.node if n.op_type == "Conv" and n.name not in excl}
    return nodes_to_exclude, q_act, q_wt, [nm for nm, _ in convs]


def _setup_synth(font_dir: str):
    """合成器を clean_v3(主モデルの 3,459 字)に合わせる。ラベルは使わないため、どのモデルの学習でも同じ画像分布を使う。"""
    CS.verify_clean_lineage()
    CS.set_clean_charset("clean_v3")
    chars = open(os.path.join(MAIN_CHARS_DIR, "chars.txt"), encoding="utf-8").read().rstrip("\n")
    S.CHARS = chars
    S.C2I = {c: i + 1 for i, c in enumerate(chars)}
    S.KEEPSET = set(chars) - {S.OTHER}
    jp_raw, _, _ = free_fonts.listing(font_dir)
    jp = [p for p, _ in jp_raw] or sorted(os.path.join(font_dir, f) for f in os.listdir(font_dir) if f.lower().endswith((".ttf", ".otf")))
    gothic = [p for p in jp if any(g in os.path.basename(p) for g in CS._GOTHIC_FONT_SUBSTRS)] or jp
    return S.C2I, jp, gothic


def _aug_real(rng: np.random.Generator, a: np.ndarray) -> np.ndarray:
    w = a.shape[1]
    if w > 96 and rng.random() < 0.5:
        ww = int(rng.integers(64, w + 1))
        x0 = int(rng.integers(0, w - ww + 1))
        a = a[:, x0:x0 + ww]
    f = a.astype(np.float32)
    if rng.random() < 0.6:
        f = (f - 128.0) * float(rng.uniform(0.8, 1.15)) + 128.0 + float(rng.uniform(-14, 14))
    if rng.random() < 0.25:
        f = np.roll(f, int(rng.choice([-1, 1])), axis=0)
    if rng.random() < 0.15:
        f = cv2.GaussianBlur(f, (3, 3), float(rng.uniform(0.4, 0.9)))
    return np.clip(f, 0, 255).astype(np.uint8)


_CQV2_REGIMES = ("audit_oov", "radical_dense", "labial_small", "skew_seal_long", "faint_cjk_ascii", "border_neg_no_i")


def _one_sample(rng, c2i, jp, gothic, real_pool, V3, CQV2, oov_items, max_w):
    """ラベルは使わない(教師の出力に合わせるだけ)。通常行に加えて、量子化で崩れやすい難条件(未知字・罫線・印影・色文字・傾き)を混ぜる。"""
    r = rng.random()
    if r < 0.28:
        a = CS.line_sample_clean(rng, max_w=max_w, p_code=float(rng.choice([0.3, 0.45, 0.7])), max_chars=int(rng.choice([38, 48])))[0]
    elif r < 0.42:
        a = V3._render_small_or_crushed_crop(rng, c2i, jp, gothic)[0]
    elif r < 0.54 and real_pool:
        a = _aug_real(rng, real_pool[int(rng.integers(len(real_pool)))])
    elif r < 0.60:
        a = CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.25, p_o0_font=0.8)[0]
    elif r < 0.74:
        a = CQV2._render_regime_crop(rng, str(rng.choice(_CQV2_REGIMES)), c2i, jp, gothic)[0]
    elif r < 0.80:
        a = V3._render_skew_seal_long_crop(rng, c2i, jp, gothic)[0]
    elif r < 0.85:
        a = V3._render_homoglyph_color_crop(rng, c2i, jp, gothic)[0]
    elif r < 0.95 and oov_items:
        a = V3._render_oov_tofu_crop(rng, c2i, jp, gothic, oov_items)[0]
    elif r < 0.98:
        a = V3._render_squashed_border_blank_crop(rng)
    else:
        a = V3._render_hanko_circle_crop(rng, c2i, jp)[0]
    if a is None or a.ndim != 2 or a.shape[0] != 32 or a.shape[1] < 16:
        return None
    return np.ascontiguousarray(a[:, :max_w])


def _collate(items: List[np.ndarray]):
    w = (max(a.shape[1] for a in items) + 63) // 64 * 64
    x = torch.ones(len(items), 1, 32, w)
    for i, a in enumerate(items):
        x[i, 0, :, :a.shape[1]] = torch.from_numpy(a.astype(np.float32) / 255.0)
    return x, torch.tensor([a.shape[1] for a in items])


class DistillStream(torch.utils.data.IterableDataset):
    def __init__(self, seed: int, bs: int, font_dir: str, real_pool: List[np.ndarray], max_w: int = 768):
        self.seed, self.bs, self.font_dir, self.real_pool, self.max_w = seed, bs, font_dir, real_pool, max_w

    def __iter__(self):
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        import commercial_crush_v3 as V3
        import commercial_qat_v2 as CQV2
        c2i, jp, gothic = _setup_synth(self.font_dir)
        oov_items = V3._build_oov_font_pool(self.font_dir, c2i)
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            buf = []
            while len(buf) < self.bs * 4:
                try:
                    a = _one_sample(rng, c2i, jp, gothic, self.real_pool, V3, CQV2, oov_items, self.max_w)
                except Exception:
                    a = None
                if a is not None:
                    buf.append(a)
            buf.sort(key=lambda a: a.shape[1])
            groups = [buf[i:i + self.bs] for i in range(0, len(buf), self.bs)]
            for gi in rng.permutation(len(groups)):
                yield _collate(groups[int(gi)])


def _decode(lg: torch.Tensor, ws: torch.Tensor, w_pad: int) -> List[Tuple[int, ...]]:
    """lg: [B, T, N] → 行ごとの CTC 貪欲復号(クラス番号の列)。"""
    ids = lg.argmax(-1).cpu().numpy()
    Tn = ids.shape[1]
    out = []
    for k in range(ids.shape[0]):
        n = min(Tn, (int(ws[k]) * Tn + w_pad - 1) // w_pad + 1)
        row = ids[k, :n]
        keep = row > 0
        keep[1:] &= row[1:] != row[:-1]
        out.append(tuple(int(v) for v in row[keep]))
    return out


def train(src_dir: str, out_dir: str, kind: str, fp32_template: str, fp32_prefixes: Tuple[str, ...], steps: int, bs: int, lr: float,
          workers: int, freeze_obs_frac: float, max_minutes: float, seed: int, smoke: bool, act_scale: float = 1.0) -> Dict[str, object]:
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.calibrate import TensorData, TensorsData
    from onnxruntime.quantization.qdq_quantizer import QDQQuantizer
    import commercial_crush_v3 as V3
    import commercial_qat_v2 as CQV2

    src_dir, out_dir = _abs(src_dir), os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "_work")
    os.makedirs(work, exist_ok=True)
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    font_dir = os.path.abspath(os.environ["FONT_DIR"])
    src_onnx = os.path.join(src_dir, "line_body.onnx")

    # 推論時と同一の分類ヘッド(差分ファイル込み)を LineReader から取得する
    rd_src = LineReader(src_onnx, threads=4)
    W_t, b_v, tau = rd_src.head
    head_W = torch.from_numpy(np.ascontiguousarray(W_t.T)).to(dev)
    head_b = torch.from_numpy(b_v.copy()).to(dev)
    chars = rd_src.chars
    other_id = len(chars) if chars.endswith(S.OTHER) else 0

    deq = os.path.join(work, "deq.onnx")
    old_ranges: Dict[str, Tuple[float, float]] = {}
    if kind == "qdq":
        old_ranges = dequantize_qdq_to_template(src_onnx, _abs(fp32_template), deq)
    else:
        shutil.copy2(src_onnx, deq)

    # 教師: QDQ 元は従来の除外範囲(CQ.discover_qdq_targets)で FakeQuant 再構成、FP32 元は量子化なし
    t_pre = os.path.join(work, "teacher_pre.onnx")
    if kind == "qdq":
        _, t_act, t_wt = CQ.discover_qdq_targets(deq, t_pre)
        T = CQ.QATBodyNet(t_pre, t_act, t_wt).to(dev)
        for tn, (lo, hi) in old_ranges.items():
            if tn in T.q_act_map:
                fq = T.act_fq[T.q_act_map[tn]]
                fq.min_val.fill_(lo); fq.max_val.fill_(hi); fq.inited.fill_(1); fq.frozen.fill_(1)
        miss = [tn for tn in T.q_act_map if tn not in old_ranges]
        assert not miss, f"教師の活性レンジが見つかりません: {miss[:4]}"
    else:
        _, t_act, t_wt, _ = discover_targets(deq, t_pre, ())
        T = CQ.QATBodyNet(t_pre, t_act, t_wt).to(dev)
        T.qat_enabled = False
    T.eval()
    for p in T.parameters():
        p.requires_grad_(False)

    pre = os.path.join(work, "student_pre.onnx")
    nodes_to_exclude, q_act, q_wt, conv_names = discover_targets(deq, pre, fp32_prefixes)
    net = CQ.QATBodyNet(pre, q_act, q_wt).to(dev)
    for p in net.gate.parameters():
        p.requires_grad_(False)
    new_act = []
    for tn, sk in net.q_act_map.items():
        fq = net.act_fq[sk]
        if tn in old_ranges:
            lo, hi = old_ranges[tn]
            fq.min_val.fill_(lo); fq.max_val.fill_(hi); fq.inited.fill_(1); fq.frozen.fill_(1)
        else:
            new_act.append(sk)
    print(f"[QAT-full] dev={dev} src={os.path.basename(src_dir)} kind={kind} convs={len(conv_names)} fp32_kept={len([n for n in nodes_to_exclude if 'Relu' not in n])} "
          f"q_weights={len(q_wt)} q_act={len(q_act)} (new={len(new_act)}) tau={tau:.4f}", flush=True)
    print("[QAT-full] FP32 のまま残す Conv:", [n for n in conv_names if n in set(nodes_to_exclude)], flush=True)

    c2i, jp, gothic = _setup_synth(font_dir)
    rng = np.random.default_rng(seed)
    real_all = [c for c, _ in CQV2._harvest_demo_detector_crops(os.path.join(HERE, "models", "d4_clean", "det.onnx"), max_crops=2000)]
    val_r = [c for i, c in enumerate(real_all) if i % 3 == 0]
    real_tr = [c for i, c in enumerate(real_all) if i % 3 != 0]
    n_val = 40 if smoke else 300
    val_s = [CS.line_sample_clean(rng, p_code=0.45)[0] for _ in range(n_val)]
    val_c = []
    while len(val_c) < n_val:
        try:
            val_c.append(V3._render_small_or_crushed_crop(rng, c2i, jp, gothic)[0])
        except Exception:
            pass
    val_h = []
    oov_items = V3._build_oov_font_pool(font_dir, c2i)
    while len(val_h) < n_val:
        try:
            rr = rng.random()
            h_img = (CQV2._render_regime_crop(rng, str(rng.choice(_CQV2_REGIMES)), c2i, jp, gothic)[0] if rr < 0.6 else
                     V3._render_homoglyph_color_crop(rng, c2i, jp, gothic)[0] if rr < 0.72 else
                     V3._render_oov_tofu_crop(rng, c2i, jp, gothic, oov_items)[0] if (rr < 0.9 and oov_items) else V3._render_squashed_border_blank_crop(rng))
            if h_img is not None and h_img.ndim == 2 and h_img.shape[0] == 32 and h_img.shape[1] >= 16:
                val_h.append(h_img)
        except Exception:
            pass
    vals = {"real": sorted(val_r, key=lambda a: a.shape[1]), "syn": sorted(val_s, key=lambda a: a.shape[1]), "crush": sorted(val_c, key=lambda a: a.shape[1]),
            "hard": sorted(val_h, key=lambda a: a.shape[1])}
    print(f"[QAT-full] real crops: train={len(real_tr)} val={len(val_r)} | val syn={len(val_s)} crush={len(val_c)}", flush=True)

    @torch.no_grad()
    def preds(m, val):
        m.eval()
        out = []
        for i in range(0, len(val), 32):
            x, ws = _collate([a[:, :768] for a in val[i:i + 32]])
            f = m.feat(x.to(dev)).float()
            out.extend(_decode(f.transpose(1, 2) @ head_W.T + head_b, ws, x.shape[3]))
        return out

    ref = {k: preds(T, v) for k, v in vals.items()}

    def agree(m):
        r = {k: float(np.mean([a == b for a, b in zip(preds(m, v), ref[k])])) for k, v in vals.items()}
        return r, r["real"] + 0.5 * r["syn"] + 0.5 * r["crush"] + 0.5 * r["hard"]

    # 新しく量子化する活性テンソルだけを較正する(既存レンジは教師のまま固定)
    cal_pool = val_r + val_s[: n_val // 2] + val_c[: n_val // 2] + val_h[: n_val // 2]
    rng_cal = np.random.default_rng(7)
    cal_strips = []
    for _ in range(4 if smoke else 32):
        batch = np.ones((16, 1, 32, 512), dtype=np.float32)
        for bi in range(16):
            pos = 0
            while pos < 496:
                c = cal_pool[int(rng_cal.integers(len(cal_pool)))]
                w = min(c.shape[1], 512 - pos)
                batch[bi, 0, :, pos:pos + w] = c[:, :w].astype(np.float32) / 255.0
                pos += w + 8
        cal_strips.append(batch)
    net.eval()
    for sk in new_act:
        net.act_fq[sk].start_calib()
    with torch.no_grad():
        for st in cal_strips:
            net.feat(torch.from_numpy(st).to(dev))
    for sk in new_act:
        net.act_fq[sk].end_calib()
        if act_scale != 1.0:
            # 最大値そのままのレンジは外れ値に引っ張られて刻みが粗くなる。上限を詰めて(飽和を許して)通常域の分解能を上げる
            net.act_fq[sk].max_val.mul_(act_scale)

    a0, best = agree(net)
    print(f"[QAT-full] step-0 (較正のみ) 教師一致率: real={a0['real']:.4f} syn={a0['syn']:.4f} crush={a0['crush']:.4f} hard={a0['hard']:.4f}", flush=True)
    ck = os.path.join(work, "best.pt")
    torch.save(net.state_dict(), ck)
    hist = [dict(step=0, **a0)]

    if steps > 0:
        body_dec = [p for p in net.P.values() if p.requires_grad and p.dim() > 1]
        body_nod = [p for p in net.P.values() if p.requires_grad and p.dim() <= 1]
        opt = torch.optim.AdamW([{"params": body_dec, "lr": lr, "weight_decay": 1e-5}, {"params": body_nod, "lr": lr, "weight_decay": 0.0}], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.03)
        dl = torch.utils.data.DataLoader(DistillStream(seed, bs, font_dir, real_tr), batch_size=None, num_workers=workers,
                                         persistent_workers=workers > 0, prefetch_factor=6 if workers > 0 else None,
                                         multiprocessing_context="spawn" if workers > 0 else None)
        it = iter(dl)
        ema = copy.deepcopy(net).eval()
        freeze_at = max(1, int(steps * freeze_obs_frac))
        eval_every = 4 if smoke else min(500, max(100, steps // 16))
        t0 = time.time()
        tl = np.zeros(2)
        net.train()
        for step in range(1, steps + 1):
            if step == freeze_at:
                net.freeze_observers()
                print(f"step {step}: 活性レンジを固定", flush=True)
            x, ws = next(it)
            x = x.to(dev, non_blocking=True)
            ws = ws.to(dev)
            with torch.no_grad():
                fT = T.feat(x).float()
                lgT = fT.transpose(1, 2) @ head_W.T + head_b
            fS = net.feat(x).float()
            lgS = fS.transpose(1, 2) @ head_W.T + head_b
            Tn = fS.shape[2]
            n_valid = torch.clamp((ws * Tn + x.shape[3] - 1) // x.shape[3] + 1, max=Tn)
            m = torch.arange(Tn, device=dev)[None] < n_valid[:, None]
            pT = F.softmax(lgT[m], dim=-1)
            tok_kl = F.kl_div(F.log_softmax(lgS[m], dim=-1), pT, reduction="none").sum(-1)
            aT = lgT[m].argmax(-1)
            # 非空白コマは 2 倍、教師が未知字(□)と判定したコマは 4 倍(未知字の検知を量子化後も保つ)
            w_tok = torch.where(aT > 0, 2.0, 1.0)
            if other_id > 0:
                w_tok = torch.where(aT == other_id, 4.0, w_tok)
            kl = (tok_kl * w_tok).mean()
            fTm, fSm = fT.transpose(1, 2)[m], fS.transpose(1, 2)[m]
            mse = ((fSm - fTm) ** 2).mean() / (fTm ** 2).mean().clamp(min=1e-6)
            loss = kl + 1.0 * mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(body_dec + body_nod, 2.0)
            opt.step()
            sched.step()
            d_ema = min(0.997, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for a, b_p in zip(ema.parameters(), net.parameters()):
                    if a.is_floating_point():
                        a.lerp_(b_p, 1.0 - d_ema)
                for a, b_buf in zip(ema.buffers(), net.buffers()):
                    a.copy_(b_buf)
            tl += [float(kl.item()), float(mse.item())]
            if step % 100 == 0:
                print(f"step {step}/{steps} kl={tl[0]/100:.5f} mse={tl[1]/100:.5f} {step/(time.time()-t0):.2f} it/s", flush=True)
                tl[:] = 0
            timed_out = max_minutes > 0 and (time.time() - t0) > max_minutes * 60
            if step % eval_every == 0 or step == steps or timed_out:
                ae, se = agree(ema)
                ar, sr = agree(net)
                net.train()
                print(f"  val 教師一致率 ema real={ae['real']:.4f} syn={ae['syn']:.4f} crush={ae['crush']:.4f} hard={ae['hard']:.4f} | raw real={ar['real']:.4f} syn={ar['syn']:.4f} crush={ar['crush']:.4f} hard={ar['hard']:.4f}", flush=True)
                hist.append(dict(step=step, **(ae if se >= sr else ar)))
                if max(se, sr) >= best and step >= freeze_at:
                    best = max(se, sr)
                    torch.save((ema if se >= sr else net).state_dict(), ck)
                    print(f"  -> best 更新 ({'ema' if se >= sr else 'raw'}, score={best:.4f})", flush=True)
                elif step < freeze_at:
                    torch.save(net.state_dict(), os.path.join(work, "last.pt"))
            if timed_out:
                print(f"step {step}: --max-minutes に達したため学習を打ち切り", flush=True)
                if step < freeze_at:
                    net.freeze_observers()
                    torch.save(net.state_dict(), ck)
                break
        del it, dl

    net.load_state_dict(torch.load(ck, map_location=dev))
    net.eval()
    net.freeze_observers()
    a_fin, _ = agree(net)
    print(f"[QAT-full] 採用チェックポイントの教師一致率(PyTorch): real={a_fin['real']:.4f} syn={a_fin['syn']:.4f} crush={a_fin['crush']:.4f} hard={a_fin['hard']:.4f}", flush=True)

    upd = os.path.join(work, "updated_pre.onnx")
    CQ._write_updated_pre_onnx(pre, net, upd)
    src_md = {p.key: p.value for p in onnx.load(src_onnx).metadata_props}

    def finish(p):
        mq = onnx.load(p)
        while len(mq.metadata_props):
            mq.metadata_props.pop()
        for k, v in {**src_md, "tau": f"{tau:.6f}", "head": "line_head.npz", "qat": "per_channel_qdq_int8_full", "lineage": "commercial_clean"}.items():
            e = mq.metadata_props.add()
            e.key, e.value = k, str(v)
        onnx.save(mq, p)

    np.savez(os.path.join(out_dir, "line_head.npz"), W=np.ascontiguousarray(W_t.T).astype(np.float32), b=b_v.astype(np.float32), tau=np.float32(tau))
    shutil.copy2(os.path.join(src_dir, "chars.txt"), os.path.join(out_dir, "chars.txt"))

    inp_name = onnx.load(upd).graph.input[0].name

    class CalReader(CalibrationDataReader):
        def __init__(self):
            self.items = iter([{inp_name: s} for s in cal_strips])

        def get_next(self):
            return next(self.items, None)

    cands = []
    try:
        mp_u = onnx.load(upd)
        all_t = {mp_u.graph.input[0].name} | {o for n in mp_u.graph.node for o in n.output if o}
        range_map = {k: TensorData(lowest=np.float32(0.0), highest=np.float32(10.0)) for k in all_t}
        for k, (lo, hi) in net.get_act_ranges().items():
            range_map[k] = TensorData(lowest=np.float32(lo), highest=np.float32(hi))
        qz = QDQQuantizer(mp_u, per_channel=True, reduce_range=False, weight_qType=QuantType.QInt8, activation_qType=QuantType.QUInt8,
                          tensors_range=TensorsData(CalibrationMethod.MinMax, range_map), nodes_to_quantize=[], nodes_to_exclude=nodes_to_exclude,
                          op_types_to_quantize=["Conv", "Relu"], extra_options={})
        qz.quantize_model()
        pa = os.path.join(work, "cand_a.onnx")
        qz.model.save_model_to_file(pa)
        finish(pa)
        cands.append(("A_qat_exact", pa))
    except Exception as exc:
        print(f"候補 A (QAT レンジそのまま) を作れませんでした: {exc!r}", flush=True)
    pb = os.path.join(work, "cand_b.onnx")
    quantize_static(upd, pb, CalReader(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    op_types_to_quantize=["Conv", "Relu"], nodes_to_exclude=nodes_to_exclude, calibrate_method=CalibrationMethod.MinMax)
    finish(pb)
    cands.append(("B_qat_minmax", pb))

    # ORT(CPU)上で教師 ONNX と読み取り文字列を突き合わせ、速度も測る
    bench_x = [np.ascontiguousarray(c) for c in (val_r + val_s)[:96]]

    def ort_eval(onnx_path):
        rd = LineReader(onnx_path, threads=1)
        txt = {k: rd.run(v)[0] for k, v in vals.items()}
        rd.run(bench_x[:8])
        t = time.perf_counter()
        for _ in range(3):
            rd.run(bench_x)
        return txt, (time.perf_counter() - t) / 3 * 1000, rd.frac

    out_onnx = os.path.join(out_dir, "line_body.onnx")
    t_txt, t_ms, t_frac = ort_eval(src_onnx)
    results = {}
    best_tag, best_sc, best_bytes = None, -1.0, None
    for tag, p in cands:
        shutil.copy2(p, out_onnx)
        c_txt, c_ms, c_frac = ort_eval(out_onnx)
        ag = {k: float(np.mean([a == b for a, b in zip(c_txt[k], t_txt[k])])) for k in vals}
        sc = ag["real"] + 0.5 * ag["syn"] + 0.5 * ag["crush"] + 0.5 * ag["hard"]
        results[tag] = dict(agree=ag, ms=round(c_ms, 1), head_frac=round(c_frac, 4), size_mb=round(os.path.getsize(p) / 1048576, 2))
        print(f"  書き出し {tag}: ORT 教師一致率 real={ag['real']:.4f} syn={ag['syn']:.4f} crush={ag['crush']:.4f} hard={ag['hard']:.4f} | {c_ms:.0f}ms (教師 {t_ms:.0f}ms) head_frac={c_frac:.3f} (教師 {t_frac:.3f})", flush=True)
        if sc > best_sc:
            best_tag, best_sc, best_bytes = tag, sc, open(p, "rb").read()
    open(out_onnx, "wb").write(best_bytes)
    summary = dict(src=os.path.basename(src_dir), kind=kind, winner=best_tag, teacher_ms=round(t_ms, 1), candidates=results, step0=a0, final_torch=a_fin,
                   history=hist, fp32_kept=[n for n in conv_names if n in set(nodes_to_exclude)], steps=steps, tau=tau)
    json.dump(summary, open(os.path.join(out_dir, "qat_full_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    shutil.rmtree(work, ignore_errors=True)
    print(f"QAT_FULL_DONE winner={best_tag} out={out_onnx} ({os.path.getsize(out_onnx)/1048576:.2f} MB)", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="自己蒸留 QAT で行読み取りモデルの残り FP32 Conv を QDQ INT8 化する。")
    ap.add_argument("src_dir", help="教師兼初期値のモデルディレクトリ (line_body.onnx / line_head.npz / chars.txt)")
    ap.add_argument("out_dir")
    ap.add_argument("--kind", choices=["qdq", "fp32"], default="qdq", help="src が部分 QDQ INT8 か FP32 か")
    ap.add_argument("--fp32-template", default="models/g4_clean/line_body.onnx", help="--kind qdq のとき、同構造の FP32 ONNX")
    ap.add_argument("--fp32-prefixes", default="", help="FP32 のまま残す Conv 名の接頭辞(カンマ区切り)。先頭 Conv と emb/gate は常に残す")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--freeze-obs-frac", type=float, default=0.35)
    ap.add_argument("--act-scale", type=float, default=1.0, help="新しく量子化する活性の上限に掛ける係数(1 未満で飽和を許し分解能を上げる)")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="学習の打ち切り時間(分)。0 で無制限")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    train(a.src_dir, a.out_dir, a.kind, a.fp32_template, tuple(p for p in a.fp32_prefixes.split(",") if p), 12 if a.smoke else a.steps,
          8 if a.smoke else a.batch, a.lr, 0 if a.smoke else a.workers, a.freeze_obs_frac, a.max_minutes, a.seed, a.smoke, a.act_scale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
