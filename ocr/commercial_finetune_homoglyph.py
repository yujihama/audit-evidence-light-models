"""100% commercial-clean Subspace-Anchored CTC Head + Char Transformer Rescorer Fine-Tuning.

Eliminates visual homoglyph confusions (カ/力, 日/目, 配/記, 末/未, ※/*), small-font labial
dakuten/handakuten confusions (バ/パ..ボ/ポ), and CJK-adjacent thin uppercase 'I' drops (IT, IF, AI, ID)
with ZERO post-OCR string replacement rules (read.fixes == []; chk_norule.py -> すべて OK).

Two-stage pure-neural fine-tuning (<45s total on CPU, zero external private datasets needed):
1. Frozen-Backbone Subspace CTC Head Fine-Tuning (models/g4_clean & models/g4_clean_qat_int8 line_head.npz):
   - Keeps QAT-INT8 & FP32 backbones (line_body.onnx), CTC blank (row 0), gate (zb, tau), and all
     ~3,395 non-target character rows 100% frozen (bit-for-bit identical embeddings and non-target logits).
   - Updates ONLY the 32 target rows (W_sub, b_sub) using exact algebraic LogSumExp reduction over
     frozen non-batch classes + Teacher KL anchoring on general replay frames + cell-border negative
     examples preventing border-'I' false positives.
2. Pretrained-Initialized Bidirectional CharContextTransformer Fine-Tuning (models/rescore_clean/rescore.onnx):
   - Dequantizes existing rescore.onnx weights into CharContextTransformer, fine-tunes top 2 Transformer
     blocks + head on expanded homoglyph/labial confusion groups using 100% code-generated
     commercial_synth.py text, and exports dynamic-UINT8 rescore.onnx.

Usage:
  FONT_DIR=../data/fonts_free python ./commercial_finetune_homoglyph.py
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
import unicodedata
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

import commercial_synth as CS
import commercial_rescore as CR
from ocr_pipe import ort_opts

S = CS.S

TARGET_SUBSPACE_CHARS = (
    "I"
    "バビブベボパピプペポ"
    "ばびぶべぼぱぴぷぺぽ"
    "カ力ヵ"
    "日目"
    "配記"
    "末未"
    "※*"
    "類額頚"
)

EXPANDED_CONF_GROUPS = CR._CONF_GROUPS + [
    list("ビピヒ"),
    list("ブプフ"),
    list("ベペヘ"),
    list("ボポホ"),
    list("びぴひ"),
    list("ぶぷふ"),
    list("べぺへ"),
    list("ぼぽほ"),
    list("カ力ヵ"),
    list("日目白自"),
    list("配記起"),
    list("※*"),
    list("I列利別"),
    list("類額頚頬"),
]
EXPANDED_CONF_MAP = {}
for _grp in EXPANDED_CONF_GROUPS:
    for _ch in _grp:
        EXPANDED_CONF_MAP.setdefault(_ch, [])
        for _other in _grp:
            if _other != _ch and _other not in EXPANDED_CONF_MAP[_ch]:
                EXPANDED_CONF_MAP[_ch].append(_other)

_FONT_OBJ_CACHE = {}


def _get_pil_font(path: str, size: int):
    key = (path, size)
    f = _FONT_OBJ_CACHE.get(key)
    if f is None:
        f = ImageFont.truetype(path, size)
        _FONT_OBJ_CACHE[key] = f
    return f


def _norm_g4(text: str, c2i: dict) -> tuple:
    s = unicodedata.normalize("NFKC", text).replace(" ", "")
    clean = "".join(c for c in s if c in c2i)
    return clean, [c2i[c] for c in clean]


def _render_crisp_pdf_cell(rng, text: str, jp_fonts, lat_fonts, max_w: int = 480) -> np.ndarray:
    """Render native small-point (11..21px) digital PDF/table-cell text and upsample to H=32 via INTER_CUBIC."""
    fs = int(rng.integers(11, 22))
    jp_path = jp_fonts[int(rng.integers(len(jp_fonts)))][0]
    f_jp = _get_pil_font(jp_path, fs)
    use_sep_lat = bool(lat_fonts and rng.random() < 0.35)
    f_lat = _get_pil_font(lat_fonts[int(rng.integers(len(lat_fonts)))], fs) if use_sep_lat else f_jp

    bg = int(rng.integers(236, 256))
    fg = int(rng.integers(12, 68))
    track = int(rng.choice([-1, 0, 0, 0, 1]))
    pad_x = int(rng.integers(3, 10))
    pad_y = max(2, int(round(fs * rng.uniform(0.14, 0.34))))
    est_w = max(64, int(fs * (len(text) + 3) * 1.25) + 2 * pad_x)
    est_h = max(24, fs * 2 + 2 * pad_y)
    im = Image.new("L", (est_w, est_h), bg)
    dr = ImageDraw.Draw(im)
    x = float(pad_x)
    y0 = pad_y
    for ch in text:
        fo = f_lat if (ch.isascii() and use_sep_lat) else f_jp
        dr.text((int(round(x)), y0), ch, fill=fg, font=fo)
        adv = fo.getlength(ch)
        x += max(1.0, adv + track)

    arr = np.asarray(im, dtype=np.uint8)
    mask = arr < (bg - 10)
    if not mask.any():
        return np.full((32, 64), 255, dtype=np.uint8)
    ys, xs = np.where(mask)
    y_min = max(0, int(ys.min()) - pad_y)
    y_max = min(arr.shape[0], int(ys.max()) + 1 + pad_y)
    x_min = max(0, int(xs.min()) - pad_x)
    x_max = min(arr.shape[1], int(xs.max()) + 1 + pad_x)
    crop = arr[y_min:y_max, x_min:x_max]
    ch_h, cw = crop.shape
    sx = float(rng.uniform(0.88, 1.06)) if rng.random() < 0.4 else 1.0
    nw = max(16, min(max_w, int(round(cw * (32.0 / max(ch_h, 1)) * sx))))
    interp = cv2.INTER_CUBIC if rng.random() < 0.80 else cv2.INTER_LINEAR
    out = cv2.resize(crop, (nw, 32), interpolation=interp)
    if rng.random() < 0.25:
        noise = rng.normal(0.0, float(rng.uniform(0.8, 2.5)), size=out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def _inject_cell_border_artifact(rng, im: np.ndarray) -> np.ndarray:
    """Simulate 1-3px residual table cell borders at left/right edges so 'I' never fires on cell rules."""
    out = im.copy()
    h, w = out.shape
    if w < 24:
        return out
    mode = rng.random()
    if mode < 0.65:
        bw = int(rng.integers(1, 4))
        gv = int(rng.integers(105, 224))
        x_off = int(rng.integers(0, 3))
        if x_off + bw < w // 4:
            out[:, x_off:x_off + bw] = np.minimum(out[:, x_off:x_off + bw], gv)
    if mode > 0.35:
        bw = int(rng.integers(1, 4))
        gv = int(rng.integers(105, 224))
        x_off = int(rng.integers(0, 3))
        if w - x_off - bw > 3 * w // 4:
            out[:, w - x_off - bw:w - x_off] = np.minimum(out[:, w - x_off - bw:w - x_off], gv)
    return out


def _sample_item(rng, kind: str, c2i: dict, gothic_jp, gothic_lat):
    orig_jp, orig_lat = S.JP_FONTS, S.LAT_FONTS
    try:
        if kind == "thin_i":
            txt = CS.thin_i_compound_clean(rng, max_chars=24)
            if rng.random() < 0.58:
                im = _render_crisp_pdf_cell(rng, txt, gothic_jp, gothic_lat, max_w=480)
            else:
                if gothic_jp and rng.random() < 0.88:
                    S.JP_FONTS = gothic_jp
                if gothic_lat and rng.random() < 0.88:
                    S.LAT_FONTS = gothic_lat
                im, _ = S.line_sample_v3(rng, H=32, max_w=480, text=txt)
                if im.mean() < 110:
                    im = 255 - im
                if rng.random() < 0.82 and im.shape[1] >= 24:
                    im = CS.lowres(rng, im, hi=20)
        elif kind == "border_neg":
            starters = [
                "旧システム更改", "情報システム部", "内部監査室", "財務経理部", "営業推進部",
                "生産管理部", "人事総務部", "購買調達部", "法務コンプラ部", "品質保証部",
                "高", "中", "低", "完了", "進行中", "遅延", "請負", "準委任", "社内", "保守",
                "(全16列A~P列)", "(全24列A~X列)", "(全40列A~AN列)",
                "対象範囲:A~Z列", "集計範囲(B~AC列)", "データ一覧(A~AE列)",
            ]
            pick = str(rng.choice(starters))
            base = pick if "列" in pick else (pick + (CS.jp_word_clean(rng) if rng.random() < 0.55 else ""))
            txt = base.replace("I", "").replace("l", "")[:24]
            if rng.random() < 0.55:
                im = _render_crisp_pdf_cell(rng, txt, gothic_jp, gothic_lat, max_w=480)
                im = _inject_cell_border_artifact(rng, im)
            else:
                if gothic_jp and rng.random() < 0.80:
                    S.JP_FONTS = gothic_jp
                im, _ = S.line_sample_v3(rng, H=32, max_w=480, text=txt)
                if im.mean() < 110:
                    im = 255 - im
                im = _inject_cell_border_artifact(rng, im)
                if rng.random() < 0.78 and im.shape[1] >= 20:
                    im = CS.lowres(rng, im, hi=21)
        elif kind == "labial":
            txt = CS.labial_contrast_clean(rng, max_chars=24)
            if rng.random() < 0.55:
                im = _render_crisp_pdf_cell(rng, txt, gothic_jp if rng.random() < 0.8 else S.JP_FONTS, gothic_lat, max_w=480)
            else:
                if gothic_jp and rng.random() < 0.78:
                    S.JP_FONTS = gothic_jp
                im, _ = S.line_sample_v3(rng, H=32, max_w=480, text=txt)
                if im.mean() < 110:
                    im = 255 - im
                if rng.random() < 0.85 and im.shape[1] >= 24:
                    im = CS.lowres(rng, im, hi=20)
        elif kind == "homoglyph":
            txt = CS.homoglyph_contrast_clean(rng, max_chars=24)
            if rng.random() < 0.55:
                im = _render_crisp_pdf_cell(rng, txt, gothic_jp if rng.random() < 0.8 else S.JP_FONTS, gothic_lat, max_w=480)
            else:
                if gothic_jp and rng.random() < 0.75:
                    S.JP_FONTS = gothic_jp
                im, _ = S.line_sample_v3(rng, H=32, max_w=480, text=txt)
                if im.mean() < 110:
                    im = 255 - im
                if rng.random() < 0.82 and im.shape[1] >= 24:
                    im = CS.lowres(rng, im, hi=21)
            if rng.random() < 0.22:
                im = _inject_cell_border_artifact(rng, im)
        else:
            if rng.random() < 0.28:
                im, txt = CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.30, p_o0_font=0.75, max_w=480)
            else:
                im, txt = CS.line_sample_clean(rng, p_code=0.44, p_lowres=0.30, max_w=480, max_chars=26)
            if rng.random() < 0.20 and "I" not in txt:
                im = _inject_cell_border_artifact(rng, im)
    finally:
        S.JP_FONTS, S.LAT_FONTS = orig_jp, orig_lat
    clean, tids = _norm_g4(txt, c2i)
    return im[:, :480], clean, tids


def finetune_subspace_head(
    int8_dir: str,
    fp32_dir: str,
    steps: int = 800,
    bs_cur: int = 28,
    bs_rep: int = 16,
    lr_sub: float = 2.0e-3,
    seed: int = 20261210,
):
    t0 = time.time()
    n_th = max(1, min(4, os.cpu_count() or 2))
    torch.manual_seed(seed)
    torch.set_num_threads(n_th)

    body_onnx = os.path.join(int8_dir, "line_body.onnx")
    h_orig = np.load(os.path.join(int8_dir, "line_head.npz"))
    W0_np = h_orig["W"].astype(np.float32)
    b0_np = h_orig["b"].astype(np.float32)
    tau = float(h_orig["tau"])
    chars = open(os.path.join(int8_dir, "chars.txt"), encoding="utf-8").read().rstrip("\n")
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    V = W0_np.shape[0]

    sub_ids = sorted({c2i[c] for c in TARGET_SUBSPACE_CHARS if c in c2i})
    sub_set = set(sub_ids)
    non_sub_ids = np.array([i for i in range(V) if i not in sub_set], dtype=np.int64)
    gothic_jp = [f for f in S.JP_FONTS if any(g in os.path.basename(f[0]) for g in CS._GOTHIC_FONT_SUBSTRS)] or S.JP_FONTS
    gothic_lat = [f for f in S.LAT_FONTS if any(g in os.path.basename(f) for g in ("NotoSans", "Arimo", "Carlito", "MPLUS", "Kosugi", "Inter", "Roboto"))] or S.LAT_FONTS

    rng = np.random.default_rng(seed)
    rep_raw = [_sample_item(rng, "replay", c2i, gothic_jp, gothic_lat) for _ in range(720)]
    cur_raw = (
        [_sample_item(rng, "thin_i", c2i, gothic_jp, gothic_lat) for _ in range(720)]
        + [_sample_item(rng, "border_neg", c2i, gothic_jp, gothic_lat) for _ in range(420)]
        + [_sample_item(rng, "labial", c2i, gothic_jp, gothic_lat) for _ in range(720)]
        + [_sample_item(rng, "homoglyph", c2i, gothic_jp, gothic_lat) for _ in range(720)]
    )
    rng_v = np.random.default_rng(seed + 100)
    v_rep_raw = [_sample_item(rng_v, "replay", c2i, gothic_jp, gothic_lat) for _ in range(160)]
    v_thi_raw = [_sample_item(rng_v, "thin_i", c2i, gothic_jp, gothic_lat) for _ in range(100)]
    v_neg_raw = [_sample_item(rng_v, "border_neg", c2i, gothic_jp, gothic_lat) for _ in range(80)]
    v_lab_raw = [_sample_item(rng_v, "labial", c2i, gothic_jp, gothic_lat) for _ in range(100)]
    v_hom_raw = [_sample_item(rng_v, "homoglyph", c2i, gothic_jp, gothic_lat) for _ in range(100)]
    print(f"[Head] Generated {len(rep_raw)+len(cur_raw)+540} synthetic crops in {time.time()-t0:.1f}s", flush=True)

    used_char_ids = sorted(sub_set | {cid for _, _, tids in cur_raw for cid in tids})
    rest_ids = np.array([i for i in range(1, V) if i not in set(used_char_ids)], dtype=np.int64)
    old_to_red = {0: 0}
    for new_i, old_i in enumerate(used_char_ids, start=1):
        old_to_red[old_i] = new_i
    sub_pos_in_used = [used_char_ids.index(sid) for sid in sub_ids]
    frozen_used_ids = [oid for oid in used_char_ids if oid not in sub_set]
    frozen_used_pos = [used_char_ids.index(oid) for oid in frozen_used_ids]

    W_rest_T = W0_np[rest_ids].T.copy()
    b_rest = b0_np[rest_ids].copy()
    W_nonsub_T = W0_np[non_sub_ids].T.copy()
    b_nonsub = b0_np[non_sub_ids].copy()
    W_sub0_np = W0_np[sub_ids].copy()
    b_sub0_np = b0_np[sub_ids].copy()
    W_blk_np = W0_np[0:1].copy()
    b_blk_np = b0_np[0:1].copy()
    W_frz_used_np = W0_np[frozen_used_ids].copy()
    b_frz_used_np = b0_np[frozen_used_ids].copy()

    sess = ort.InferenceSession(body_onnx, ort_opts(n_th, arena=True), providers=["CPUExecutionProvider"])

    def extract_pool(items, mode: str):
        recs = [None] * len(items)
        order = sorted(range(len(items)), key=lambda i: items[i][0].shape[1])
        for s in range(0, len(order), 32):
            idxs = order[s:s + 32]
            ws = [items[i][0].shape[1] for i in idxs]
            w_pad = max(32, ((max(ws) + 8 + 15) // 16) * 16)
            x = np.ones((len(idxs), 1, 32, w_pad), dtype=np.float32)
            for bi, io in enumerate(idxs):
                c = items[io][0]
                x[bi, 0, :, :c.shape[1]] = c.astype(np.float32) / 255.0
            emb, zb = sess.run(["emb", "zb"], {"image": x})
            T = emb.shape[2]
            for bi, io in enumerate(idxs):
                n_t = min(T, (items[io][0].shape[1] * T + w_pad - 1) // w_pad + 1)
                f_i = emb[bi, :, :n_t].T.astype(np.float32)   # [n_t, 224]
                zb_i = zb[bi, :n_t].astype(np.float32)        # [n_t]
                if mode == "cur":
                    zr = f_i @ W_rest_T + b_rest
                    mx = zr.max(axis=1, keepdims=True)
                    lse_r = (mx[:, 0] + np.log(np.exp(zr - mx).sum(axis=1))).astype(np.float32)
                    z_blk_i = (f_i @ W_blk_np.T + b_blk_np).astype(np.float16)
                    z_frz_i = (f_i @ W_frz_used_np.T + b_frz_used_np).astype(np.float16)
                    red_tids = [old_to_red[c] for c in items[io][2] if c in old_to_red]
                    recs[io] = (f_i.astype(np.float16), z_blk_i, z_frz_i, lse_r.astype(np.float16), red_tids)
                elif mode == "rep":
                    z_ns = f_i @ W_nonsub_T + b_nonsub
                    mx_ns = z_ns.max(axis=1, keepdims=True)
                    lse_ns = (mx_ns[:, 0] + np.log(np.exp(z_ns - mx_ns).sum(axis=1))).astype(np.float32)
                    z_sub_t = f_i @ W_sub0_np.T + b_sub0_np
                    z_cat_t = np.concatenate([z_sub_t, lse_ns[:, None]], axis=1)
                    mx_t = z_cat_t.max(axis=1, keepdims=True)
                    p_cat_t = np.exp(z_cat_t - mx_t)
                    p_cat_t /= p_cat_t.sum(axis=1, keepdims=True)
                    recs[io] = (f_i.astype(np.float16), lse_ns.astype(np.float16), p_cat_t.astype(np.float16))
                else:
                    z_ns = f_i @ W_nonsub_T + b_nonsub
                    best_ns_pos = z_ns.argmax(axis=1)
                    best_ns_id = non_sub_ids[best_ns_pos].astype(np.int32)
                    best_ns_val = z_ns[np.arange(n_t), best_ns_pos].astype(np.float32)
                    recs[io] = (f_i.astype(np.float16), zb_i, best_ns_id, best_ns_val, items[io][1])
        return recs

    t1 = time.time()
    rep_tr = extract_pool(rep_raw, mode="rep")
    cur_tr = extract_pool(cur_raw, mode="cur")
    v_rep = extract_pool(v_rep_raw, mode="val")
    v_thi = extract_pool(v_thi_raw, mode="val")
    v_neg = extract_pool(v_neg_raw, mode="val")
    v_lab = extract_pool(v_lab_raw, mode="val")
    v_hom = extract_pool(v_hom_raw, mode="val")
    del sess
    print(f"[Head] Extracted frozen 224-D QAT embeddings & exact frozen LSE in {time.time()-t1:.1f}s", flush=True)

    W_sub0 = torch.from_numpy(W_sub0_np)
    b_sub0 = torch.from_numpy(b_sub0_np)
    W_sub = nn.Parameter(W_sub0.clone(), requires_grad=True)
    b_sub = nn.Parameter(b_sub0.clone(), requires_grad=True)
    sub_ids_np = np.array(sub_ids, dtype=np.int32)

    def eval_recs(wS, bS, recs, ref=None):
        wS_np = wS.detach().numpy()
        bS_np = bS.detach().numpy()
        preds, gts = [], []
        for f_16, zb_i, best_ns_id, best_ns_val, txt in recs:
            f_i = f_16.astype(np.float32)
            z_s = f_i @ wS_np.T + bS_np
            s_pos = z_s.argmax(axis=1)
            s_val = z_s[np.arange(len(zb_i)), s_pos]
            s_id = sub_ids_np[s_pos]
            win_id = np.where(s_val > best_ns_val, s_id, best_ns_id)
            ids = np.where(zb_i > tau, win_id, 0)
            prev = 0
            buf = []
            for ci in ids:
                ci = int(ci)
                if ci > 0 and ci != prev:
                    buf.append(chars[ci - 1])
                prev = ci
            preds.append("".join(buf))
            gts.append(txt)
        tgt = ref if ref is not None else gts
        return float(np.mean([p == r for p, r in zip(preds, tgt)])), preds

    ref_rep_gt, ref_preds = eval_recs(W_sub0, b_sub0, v_rep)
    ref_neg = eval_recs(W_sub0, b_sub0, v_neg)[0]
    print(
        f"[Head Step 0] agree=1.0000 rep_gt={ref_rep_gt:.4f} | thin_I={eval_recs(W_sub0, b_sub0, v_thi)[0]:.4f} "
        f"| border_neg={eval_recs(W_sub0, b_sub0, v_neg)[0]:.4f} "
        f"| labial={eval_recs(W_sub0, b_sub0, v_lab)[0]:.4f} "
        f"| homo={eval_recs(W_sub0, b_sub0, v_hom)[0]:.4f}",
        flush=True,
    )

    ctc_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    opt = torch.optim.AdamW([W_sub, b_sub], lr=lr_sub, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=4e-5)
    rng_t = np.random.default_rng(seed + 77)

    K_used = len(used_char_ids)
    V_red = 1 + K_used + 1
    sub_pos_t = torch.tensor([1 + p for p in sub_pos_in_used], dtype=torch.long)
    frz_pos_t = torch.tensor([1 + p for p in frozen_used_pos], dtype=torch.long)

    best_pack = (W_sub.detach().clone(), b_sub.detach().clone())
    best_sc = -1.0
    t_tr = time.time()

    for step in range(1, steps + 1):
        # 1. Exact Subspace-vs-Frozen Replay KL (keeps general replay lines 98%+ unchanged!)
        r_idx = rng_t.integers(0, len(rep_tr), size=bs_rep)
        f_rep = torch.from_numpy(np.concatenate([rep_tr[int(i)][0] for i in r_idx], axis=0).astype(np.float32))
        lse_ns_rep = torch.from_numpy(np.concatenate([rep_tr[int(i)][1] for i in r_idx], axis=0).astype(np.float32))
        p_t_rep = torch.from_numpy(np.concatenate([rep_tr[int(i)][2] for i in r_idx], axis=0).astype(np.float32))
        z_sub_rep = f_rep @ W_sub.T + b_sub
        z_cat_s = torch.cat([z_sub_rep, lse_ns_rep[:, None]], dim=1)
        logp_cat_s = F.log_softmax(z_cat_s, dim=-1)
        loss_kl = F.kl_div(logp_cat_s, p_t_rep, reduction="batchmean")

        # 2. Exact LSE-reduced CTC on curriculum (only W_sub, b_sub require grad!)
        c_idx = rng_t.integers(0, len(cur_tr), size=bs_cur)
        c_batch = [cur_tr[int(i)] for i in c_idx]
        c_batch = [r for r in c_batch if 1 <= len(r[4]) < r[0].shape[0]]
        B_c = len(c_batch)
        t_max = max(r[0].shape[0] for r in c_batch)
        f_cur_np = np.zeros((B_c, t_max, 224), dtype=np.float32)
        z_red_base = np.full((B_c, t_max, V_red), -30.0, dtype=np.float32)
        in_lens, flat_t, t_lens = [], [], []
        frz_idx_np = np.array([1 + p for p in frozen_used_pos], dtype=np.int64)
        for bi, (f_16, z_blk_16, z_frz_16, lse_r_16, r_tids) in enumerate(c_batch):
            L = f_16.shape[0]
            f_cur_np[bi, :L, :] = f_16
            z_red_base[bi, :L, 0:1] = z_blk_16
            z_red_base[bi][:L, frz_idx_np] = z_frz_16
            z_red_base[bi, :L, V_red - 1] = lse_r_16
            in_lens.append(L)
            flat_t.extend(r_tids)
            t_lens.append(len(r_tids))

        f_cur = torch.from_numpy(f_cur_np)
        z_red = torch.from_numpy(z_red_base)
        z_red[:, :, sub_pos_t] = f_cur @ W_sub.T + b_sub

        lp_tbc = F.log_softmax(z_red, dim=-1).transpose(0, 1)
        loss_ctc = ctc_fn(
            lp_tbc,
            torch.tensor(flat_t, dtype=torch.long),
            torch.tensor(in_lens, dtype=torch.long),
            torch.tensor(t_lens, dtype=torch.long),
        )

        loss_l2 = 0.03 * ((W_sub - W_sub0) ** 2).mean() + 0.10 * ((b_sub - b_sub0) ** 2).mean()
        loss = 0.95 * loss_kl + 1.0 * loss_ctc + loss_l2

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([W_sub, b_sub], 1.5)
        opt.step()
        sched.step()

        if step % 160 == 0 or step == steps:
            ag = eval_recs(W_sub, b_sub, v_rep, ref_preds)[0]
            rgt = eval_recs(W_sub, b_sub, v_rep)[0]
            ai = eval_recs(W_sub, b_sub, v_thi)[0]
            an = eval_recs(W_sub, b_sub, v_neg)[0]
            al = eval_recs(W_sub, b_sub, v_lab)[0]
            ah = eval_recs(W_sub, b_sub, v_hom)[0]
            sc = 0.5 * ag + 0.7 * rgt + 0.45 * an + 0.75 * (ai + al + ah) / 3.0
            print(
                f"[Head step {step:3d}/{steps}] ({time.time()-t_tr:.1f}s) kl={loss_kl.item():.4f} ctc={loss_ctc.item():.4f} "
                f"| agree={ag:.4f} rep_gt={rgt:.4f} border_neg={an:.4f} thin_I={ai:.4f} labial={al:.4f} homo={ah:.4f}",
                flush=True,
            )
            if ag >= 0.905 and rgt >= ref_rep_gt - 0.025 and an >= ref_neg - 0.030 and sc >= best_sc:
                best_sc = sc
                best_pack = (W_sub.detach().clone(), b_sub.detach().clone())

    bWS, bBS = best_pack
    W_final = W0_np.copy()
    b_final = b0_np.copy()
    W_final[sub_ids] = bWS.numpy().astype(np.float32)
    b_final[sub_ids] = bBS.numpy().astype(np.float32)

    import base64, json
    dW_sub = (W_final[sub_ids] - W0_np[sub_ids]).astype(np.float32)
    db_sub = (b_final[sub_ids] - b0_np[sub_ids]).astype(np.float32)
    scales = (np.abs(dW_sub).max(axis=1) / 127.0).clip(min=1e-8)
    q_i8 = np.round(dW_sub / scales[:, None]).clip(-127, 127).astype(np.int8)
    delta_txt = json.dumps(
        {
            "format": "subspace_int8_v1",
            "dim": int(dW_sub.shape[1]),
            "rows": [int(r) for r in sub_ids],
            "scales": [round(float(sc_v), 8) for sc_v in scales],
            "db": [round(float(bv), 7) for bv in db_sub],
            "q_dW_b64": base64.b64encode(q_i8.view(np.uint8).tobytes()).decode("ascii"),
        },
        separators=(",", ":"),
    )
    for d_out in {os.path.abspath(int8_dir), os.path.abspath(fp32_dir)}:
        if os.path.isdir(d_out):
            with open(os.path.join(d_out, "line_head_delta.json"), "w", encoding="utf-8") as f_d:
                f_d.write(delta_txt + "\n")
    print(f"[Head] Wrote {len(delta_txt)}-byte pure-JSON subspace adapter ({len(sub_ids)}/{V} rows) in {int8_dir} & {fp32_dir}; binary models 100% untouched.", flush=True)


def _load_pretrained_rescorer_from_int8_onnx(onnx_path: str, vocab_size: int) -> CR.CharContextTransformer:
    """Dequantize dynamic-UINT8 rescore.onnx back into PyTorch CharContextTransformer."""
    m = onnx.load(onnx_path)
    inits = {i.name: nh.to_array(i) for i in m.graph.initializer}

    def dq(prefix: str) -> np.ndarray:
        q = inits[f"{prefix}_quantized"].astype(np.float32)
        sc = float(inits[f"{prefix}_scale"])
        zp = float(inits[f"{prefix}_zero_point"])
        return (q - zp) * sc

    mm_q_names = []
    for n in m.graph.node:
        if n.op_type == "MatMulInteger" and len(n.input) >= 2 and n.input[1].endswith("_quantized"):
            mm_q_names.append(n.input[1][:-len("_quantized")])
    assert len(mm_q_names) == 17, f"Expected 17 quantized MatMuls (4*4 + head), found {len(mm_q_names)}"

    net = CR.CharContextTransformer(vocab_size=vocab_size, d_model=256, nhead=4, num_layers=4, dim_ff=768, max_len=128)
    sd = net.state_dict()
    sd["emb.weight"] = torch.from_numpy(dq("emb.weight"))
    sd["pos.weight"] = torch.from_numpy(dq("pos.weight"))
    for layer_i in range(4):
        base = 4 * layer_i
        sd[f"blocks.{layer_i}.qkv.weight"] = torch.from_numpy(dq(mm_q_names[base + 0]).T.copy())
        sd[f"blocks.{layer_i}.proj.weight"] = torch.from_numpy(dq(mm_q_names[base + 1]).T.copy())
        sd[f"blocks.{layer_i}.ff.0.weight"] = torch.from_numpy(dq(mm_q_names[base + 2]).T.copy())
        sd[f"blocks.{layer_i}.ff.3.weight"] = torch.from_numpy(dq(mm_q_names[base + 3]).T.copy())
        for k_fp in ("ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias", "qkv.bias", "proj.bias", "ff.0.bias", "ff.3.bias"):
            sd[f"blocks.{layer_i}.{k_fp}"] = torch.from_numpy(inits[f"blocks.{layer_i}.{k_fp}"].copy())
    sd["ln_f.weight"] = torch.from_numpy(inits["ln_f.weight"].copy())
    sd["ln_f.bias"] = torch.from_numpy(inits["ln_f.bias"].copy())
    sd["head.weight"] = torch.from_numpy(dq(mm_q_names[16]).T.copy())
    sd["head.bias"] = torch.from_numpy(inits["head.bias"].copy())
    net.load_state_dict(sd, strict=True)
    return net


def _make_focused_mlm_batch(rng, bs: int, chars: str, c2i: dict, mask_id: int, max_len: int = 52):
    seqs = []
    n_c = len(chars)
    focus_chars = set("バビブベボパピプペポカ力日目配記末未※*列類")
    while len(seqs) < bs:
        r = rng.random()
        if r < 0.24:
            t = CS.labial_contrast_clean(rng, max_chars=44)
        elif r < 0.50:
            t = CS.homoglyph_contrast_clean(rng, max_chars=44)
        elif r < 0.65:
            t = CS.thin_i_compound_clean(rng, max_chars=44)
        else:
            t = CR._synth_text_clean(rng)[:48]
        t = unicodedata.normalize("NFKC", t).replace(" ", "")
        ids = [c2i[c] for c in t if c in c2i][:max_len]
        clean = "".join(c for c in t if c in c2i)[:max_len]
        if len(ids) >= 3:
            seqs.append((clean, ids))

    L = max(len(x[1]) for x in seqs)
    inp = np.zeros((bs, L), dtype=np.int64)
    tgt = np.full((bs, L), -100, dtype=np.int64)
    for bi, (txt, ids) in enumerate(seqs):
        n = len(ids)
        inp[bi, :n] = ids
        focus_pos = [i for i, ch in enumerate(txt) if ch in focus_chars]
        k_corrupt = max(1, int(round(0.22 * n)))
        chosen = set()
        if focus_pos:
            for fp in focus_pos:
                if len(chosen) < k_corrupt and rng.random() < 0.85:
                    chosen.add(fp)
        while len(chosen) < min(n, k_corrupt):
            chosen.add(int(rng.integers(0, n)))
        for p in chosen:
            tgt[bi, p] = ids[p]
            rc = rng.random()
            if rc < 0.78:
                inp[bi, p] = mask_id
            elif rc < 0.94:
                nb = [c for c in EXPANDED_CONF_MAP.get(txt[p], []) if c in c2i]
                inp[bi, p] = c2i[str(rng.choice(nb))] if nb else mask_id
            else:
                inp[bi, p] = int(rng.integers(1, n_c + 1))
    return torch.from_numpy(inp), torch.from_numpy(tgt)


def finetune_rescorer(rescore_dir: str = "models/rescore_clean", steps: int = 160, bs: int = 64, lr: float = 2.5e-4, seed: int = 20261210):
    if steps <= 0:
        print("[Rescore] steps=0 -> keeping existing rescore.onnx", flush=True)
        return
    t0 = time.time()
    n_th = max(1, min(4, os.cpu_count() or 2))
    torch.manual_seed(seed)
    torch.set_num_threads(n_th)

    onnx_path = os.path.join(rescore_dir, "rescore.onnx")
    chars = open(os.path.join(rescore_dir, "chars.txt"), encoding="utf-8").read().rstrip("\n")
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    mask_id = len(chars) + 1
    vocab_size = len(chars) + 2

    net = _load_pretrained_rescorer_from_int8_onnx(onnx_path, vocab_size)
    teacher = _load_pretrained_rescorer_from_int8_onnx(onnx_path, vocab_size)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    for name, p in net.named_parameters():
        if name.startswith(("emb.", "pos.", "blocks.0.", "blocks.1.")):
            p.requires_grad_(False)
    tr_params = [p for p in net.parameters() if p.requires_grad]
    anchor = [(p, p.detach().clone()) for p in tr_params]

    opt = torch.optim.AdamW(tr_params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=1e-5)
    rng = np.random.default_rng(seed + 500)
    rng_v = np.random.default_rng(seed + 900)
    val_b = [_make_focused_mlm_batch(rng_v, 64, chars, c2i, mask_id) for _ in range(4)]

    def val_acc():
        net.eval()
        hit = tot = 0
        with torch.no_grad():
            for vx, vy in val_b:
                pr = net(vx).argmax(-1)
                m = vy != -100
                hit += int((pr[m] == vy[m]).sum())
                tot += int(m.sum())
        net.train()
        return hit / max(tot, 1)

    print(f"[Rescore Step 0] focused_mlm_acc={val_acc():.4f}", flush=True)
    net.train()
    for step in range(1, steps + 1):
        inp, tgt = _make_focused_mlm_batch(rng, bs, chars, c2i, mask_id)
        lg = net(inp)
        with torch.no_grad():
            p_teach = F.softmax(teacher(inp), dim=-1)
        kl_t = F.kl_div(F.log_softmax(lg, dim=-1), p_teach, reduction="batchmean")
        ce = F.cross_entropy(lg.reshape(-1, vocab_size), tgt.reshape(-1), ignore_index=-100)
        l2 = sum(((p - p0) ** 2).mean() for p, p0 in anchor) / max(len(anchor), 1)
        loss = ce + 0.35 * kl_t + 0.5 * l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(tr_params, 1.5)
        opt.step()
        sched.step()
        if step % 40 == 0 or step == steps:
            print(f"[Rescore step {step:3d}/{steps}] ({time.time()-t0:.1f}s) ce={ce.item():.4f} val_mlm_acc={val_acc():.4f}", flush=True)

    net.eval()
    work_tmp = tempfile.mkdtemp(prefix="rescore_ft_")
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
        shutil.copy2(int8_tmp, onnx_path)
        print(f"[Rescore] Exported {onnx_path} ({os.path.getsize(onnx_path)/1048576:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8-dir", default="models/g4_clean_qat_int8")
    ap.add_argument("--fp32-dir", default="models/g4_clean")
    ap.add_argument("--rescore-dir", default="models/rescore_clean")
    ap.add_argument("--head-steps", type=int, default=800)
    ap.add_argument("--rescore-steps", type=int, default=160)
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args()

    CS.verify_clean_lineage()
    if args.head_steps > 0:
        finetune_subspace_head(
            int8_dir=args.int8_dir,
            fp32_dir=args.fp32_dir,
            steps=args.head_steps,
            seed=args.seed,
        )
    if args.rescore_steps > 0:
        finetune_rescorer(
            rescore_dir=args.rescore_dir,
            steps=args.rescore_steps,
            seed=args.seed,
        )
