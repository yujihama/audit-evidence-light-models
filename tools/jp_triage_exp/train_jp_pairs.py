"""Step 2: Automatically mine Japanese confusable characters on TRAIN synthetic lines,
build balanced 32x52 contextual glyph patches, train a compact CNN on WSL2 CUDA GPU,
and export fused Conv+ReLU+Gemm ONNX verified against Windows CPU onnxruntime.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OCR_DIR = ROOT / "ocr"
if str(OCR_DIR) not in sys.path:
    sys.path.insert(0, str(OCR_DIR))

from field_audit.pair_check import H, W, patch as extract_patch  # noqa: E402
from field_audit.vision import prepare  # noqa: E402
from ocr_pipe import LineReader, _pb_field  # noqa: E402

from ctc_and_features import tight_text_band  # noqa: E402
from vocab_and_data import (  # noqa: E402
    CONFUSABLE_TYPO_MAP,
    SEEN_MODES,
    apply_degradation,
    get_pil_font,
    load_font_splits,
    verified_vocabularies,
)

WSL_PYTHON = "/home/yuji/.venvs/comfy-h3-cu130/bin/python3"
SEED_MINE = 773101
SEED_PATCH = 773202
TRAIN_SEED = 773303

KNOWN_CONFUSABLE_GROUPS = (
    "屋屍居届層局",
    "因両肉内同岡周回画",
    "聞閲関開間問閣",
    "ポボパバピビプブペベぽぼぱばぴびぷぶぺべ",
    "運連達違通追道進造速蓮",
    "精積構清請",
    "依毀衣",
    "校枚枝",
    "付忖討村材",
    "経軽総続統",
    "車申単庫",
)


def _to_wsl(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        return "/mnt/" + s[0].lower() + s[2:].replace("\\", "/")
    return s.replace("\\", "/")


def _render_short_line(text: str, font_path: str, mode: str, rng: random.Random, noise: np.random.Generator) -> np.ndarray:
    px = rng.randint(14, 24)
    sq_x = rng.uniform(0.70, 1.02) if mode == "squash_h" else rng.uniform(0.90, 1.04)
    f = get_pil_font(font_path, px)
    x0, y0, x1, y1 = f.getbbox(text)
    tw = max(8, x1 - x0 + 10)
    th = max(12, y1 - y0 + 8)
    im = Image.new("L", (tw, th), 255)
    ImageDraw.Draw(im).text((5 - x0, 4 - y0), text, font=f, fill=rng.randint(0, 42))
    if abs(sq_x - 1.0) >= 0.03:
        im = im.resize((max(8, round(tw * sq_x)), th), Image.Resampling.LANCZOS)
    arr = np.asarray(im)
    pad_y = rng.randint(2, 5)
    pad_x = rng.randint(4, 10)
    arr = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=255)
    arr = apply_degradation(arr, mode, noise)
    return arr


def _prep_line32(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    nw = max(4, round(32 * w / max(1, h)))
    return cv2.resize(gray, (nw, 32), interpolation=cv2.INTER_AREA if h >= 32 else cv2.INTER_CUBIC)


def mine_confusables(n_lines: int = 3600, max_alphabet: int = 120) -> tuple[list[str], dict]:
    """Run all 3 locked JP models on TRAIN-only synthetic lines and mine confusable characters."""
    t0 = time.perf_counter()
    all_fonts, train_fonts, _, _ = load_font_splits()
    master, _, _, use_chars = verified_vocabularies()
    char_list = sorted(c for c in use_chars if c.strip() and c not in "□■")
    rng = random.Random(SEED_MINE)
    noise = np.random.default_rng(SEED_MINE)

    readers = {
        "print": LineReader(str(OCR_DIR / "models/line_print_only/line_body.onnx"), threads=2, fix=False),
        "paper": LineReader(str(OCR_DIR / "models/line_paper_clean/line_body.onnx"), threads=2, fix=False),
        "hard": LineReader(str(OCR_DIR / "models/h1_clean/line_body.onnx"), threads=2, fix=False),
    }

    # Generate short lines: 65% TRAIN master words (never OOV_VALID), 35% random char n-grams
    texts = []
    crops32 = []
    for i in range(n_lines):
        fn = rng.choice(train_fonts)
        fp = all_fonts[fn][0]
        mode = SEEN_MODES[i % len(SEEN_MODES)]
        if mode == "print":
            mode = rng.choice(("copy", "fax", "small", "squash_h", "shadow"))
        if rng.random() < 0.65:
            txt = rng.choice(master)
        else:
            txt = "".join(rng.choices(char_list, k=rng.randint(3, 6)))
        arr = _render_short_line(txt, fp, mode, rng, noise)
        crops32.append(_prep_line32(arr))
        texts.append(txt)

    pair_counts: Counter[tuple[str, str]] = Counter()
    char_counts: Counter[str] = Counter()
    disagree_lines = 0

    for off in range(0, len(crops32), 256):
        batch = crops32[off : off + 256]
        gt_b = texts[off : off + 256]
        outs = {}
        topks = {}
        for nm, rdr in readers.items():
            res = rdr.run(batch, return_topk=3)
            outs[nm] = res[0]
            topks[nm] = res[3] if len(res) > 3 else [None] * len(batch)
        for bi, gt in enumerate(gt_b):
            ws = [outs[nm][bi] for nm in ("print", "paper", "hard")]
            if len(set(ws)) > 1 or any(w != gt for w in ws):
                disagree_lines += 1
            for w in ws:
                if len(w) == len(gt):
                    for a, b in zip(gt, w):
                        if a != b and a in use_chars and b in use_chars:
                            pair_counts[(min(a, b), max(a, b))] += 2
                            char_counts[a] += 2
                            char_counts[b] += 2
            for w1, w2 in ((ws[0], ws[1]), (ws[0], ws[2]), (ws[1], ws[2])):
                if len(w1) == len(w2) and w1 != w2:
                    for a, b in zip(w1, w2):
                        if a != b and a in use_chars and b in use_chars:
                            pair_counts[(min(a, b), max(a, b))] += 1
                            char_counts[a] += 1
                            char_counts[b] += 1
            # Also collect top-2 CTC peak confusions from each model
            for nm, rdr in readers.items():
                tk = topks[nm][bi]
                if not tk:
                    continue
                for ids, lps, _p1 in tk:
                    if len(ids) >= 2 and math.exp(lps[1]) >= 0.06:
                        c1 = rdr.chars[ids[0] - 1]
                        c2 = rdr.chars[ids[1] - 1]
                        if c1 != c2 and c1 in use_chars and c2 in use_chars:
                            pair_counts[(min(c1, c2), max(c1, c2))] += 1
                            char_counts[c1] += 1
                            char_counts[c2] += 1

    # Prioritize characters involved in top confusable pairs (purely data-mined on TRAIN)
    selected: list[str] = []
    seen = set()
    auto_mined: list[str] = []
    for (a, b), _cnt in pair_counts.most_common():
        for ch in (a, b):
            if ch not in seen and ch in use_chars and len(selected) < max_alphabet:
                selected.append(ch)
                auto_mined.append(ch)
                seen.add(ch)
        if len(selected) >= max_alphabet:
            break
    if len(selected) < max_alphabet:
        for ch, _ in char_counts.most_common():
            if ch not in seen and ch in use_chars:
                selected.append(ch)
                auto_mined.append(ch)
                seen.add(ch)
            if len(selected) >= max_alphabet:
                break

    canonical_discovered = {c: (c in seen) for c in "聞閲関ポボパバ屋屍居運連両因"}

    # Union explicit known confusable groups + CONFUSABLE_TYPO_MAP pairs omitted from frequency cutoff
    explicit_added: list[str] = []
    explicit_pool = "".join(KNOWN_CONFUSABLE_GROUPS) + "".join(
        k + "".join(vs) for k, vs in CONFUSABLE_TYPO_MAP.items()
    )
    for ch in explicit_pool:
        if ch not in seen and ch in use_chars:
            selected.append(ch)
            explicit_added.append(ch)
            seen.add(ch)

    info = dict(
        mined_lines=n_lines,
        disagree_lines=disagree_lines,
        unique_pairs=len(pair_counts),
        top_pairs=[[a, b, int(c)] for (a, b), c in pair_counts.most_common(40)],
        auto_mined_size=len(auto_mined),
        explicit_added=explicit_added,
        explicit_added_size=len(explicit_added),
        alphabet_size=len(selected),
        canonical_discovered_automatically=canonical_discovered,
        canonical_covered_v2={c: (c in seen) for c in "聞閲関ポボパバ屋屍居運連両因"},
        seconds=round(time.perf_counter() - t0, 2),
    )
    print(
        f"[mine] lines={n_lines} disagree={disagree_lines} pairs={len(pair_counts)} "
        f"auto={len(auto_mined)} +explicit={len(explicit_added)} => alphabet={len(selected)} "
        f"({info['seconds']}s) auto_canonical={canonical_discovered}",
        flush=True,
    )
    return selected, info


def render_patch_dataset(
    alphabet: list[str],
    out_npz: Path,
    train_per_class: int = 260,
    val_per_class: int = 36,
) -> dict:
    """Render balanced 32x52 contextual 3-char patches (left + target + right) using TRAIN_FONTS only."""
    t0 = time.perf_counter()
    all_fonts, train_fonts, _, _ = load_font_splits()
    _, _, _, use_chars = verified_vocabularies()
    alpha_set = set(alphabet)
    other_pool = sorted(c for c in use_chars if c not in alpha_set and c.strip() and c not in "□■")
    neighbor_pool = sorted(c for c in use_chars if c.strip() and c not in "□■")
    n_classes = len(alphabet) + 1  # last class = "other"

    def build_split(per_cls: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = random.Random(seed)
        noise = np.random.default_rng(seed)
        total = n_classes * per_cls
        X = np.empty((total, H, W), dtype=np.uint8)
        y = np.empty((total,), dtype=np.int16)
        idx = 0
        for cls_i in range(n_classes):
            is_other = cls_i == len(alphabet)
            for k in range(per_cls):
                ch = rng.choice(other_pool) if is_other else alphabet[cls_i]
                left_c = rng.choice(neighbor_pool)
                right_c = rng.choice(neighbor_pool)
                fn = rng.choice(train_fonts)
                fp = all_fonts[fn][0]
                mode = SEEN_MODES[(idx + k) % len(SEEN_MODES)]
                px = rng.randint(15, 25)
                sq_x = rng.uniform(0.68, 1.02) if mode == "squash_h" else rng.uniform(0.88, 1.04)
                f = get_pil_font(fp, px)
                spacing = rng.randint(-1, 3)
                # Render 3 chars with exact center tracking
                g_boxes = []
                cur_x = 8
                tmp_parts = []
                for cc in (left_c, ch, right_c):
                    bx = f.getbbox(cc)
                    gw = max(2, bx[2] - bx[0])
                    gh = max(2, bx[3] - bx[1])
                    adv = max(gw, round(f.getlength(cc)))
                    tmp_parts.append((cc, bx, cur_x, gw, gh))
                    g_boxes.append((cur_x, cur_x + gw))
                    cur_x += adv + spacing
                tw = cur_x + 8
                th = px + 14
                im = Image.new("L", (tw, th), 255)
                dr = ImageDraw.Draw(im)
                base_y = th // 2
                col = rng.randint(0, 48)
                for cc, bx, cx0, gw, gh in tmp_parts:
                    dy = base_y - (bx[1] + bx[3]) // 2
                    dr.text((cx0 - bx[0], dy), cc, font=f, fill=col)
                center_x = 0.5 * (g_boxes[1][0] + g_boxes[1][1])
                if abs(sq_x - 1.0) >= 0.03:
                    nw = max(10, round(tw * sq_x))
                    im = im.resize((nw, th), Image.Resampling.LANCZOS)
                    center_x *= sq_x
                arr = np.asarray(im)
                # On 20% of training strips, inject outer top/bottom rules or specks matching real cropped rows
                if rng.random() < 0.20:
                    pad_t = rng.randint(5, 11)
                    pad_b = rng.randint(5, 11)
                    arr = np.pad(arr, ((pad_t, pad_b), (0, 0)), mode="constant", constant_values=255)
                    if rng.random() < 0.65:
                        ry = rng.randint(0, 2)
                        arr[ry : ry + rng.randint(1, 2), :] = rng.randint(60, 155)
                    else:
                        sx0 = rng.randint(0, max(1, arr.shape[1] - 12))
                        arr[0:3, sx0 : sx0 + rng.randint(4, 14)] = rng.randint(40, 140)
                    if rng.random() < 0.65:
                        ry = arr.shape[0] - rng.randint(1, 3)
                        arr[ry : ry + rng.randint(1, 2), :] = rng.randint(60, 155)
                    else:
                        sx0 = rng.randint(0, max(1, arr.shape[1] - 12))
                        arr[arr.shape[0] - 3 :, sx0 : sx0 + rng.randint(4, 14)] = rng.randint(40, 140)
                arr = apply_degradation(arr, mode, noise)
                # Wider localization jitter (±4.0 px), vertical shift (±2.0 px), and scale jitter (height 20..26)
                center_x += rng.uniform(-4.0, 4.0)
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                meta, ink, _ = prepare(bgr, 0, np.zeros(arr.shape, bool))
                band = tight_text_band(ink)
                if band[3] < 4:
                    # Fallback if very faint
                    ink = 255 - arr
                    band = (0, 2, arr.shape[1], max(6, arr.shape[0] - 4))
                X[idx] = extract_patch(
                    ink,
                    band,
                    center_x,
                    height=rng.randint(20, 26),
                    shift=rng.uniform(-2.0, 2.0),
                )
                y[idx] = cls_i
                idx += 1
        return X, y

    X_tr, y_tr = build_split(train_per_class, SEED_PATCH)
    X_va, y_va = build_split(val_per_class, SEED_PATCH + 99991)
    # Shuffle train
    perm = np.random.default_rng(SEED_PATCH + 1).permutation(len(y_tr))
    X_tr, y_tr = X_tr[perm], y_tr[perm]
    np.savez_compressed(out_npz, X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va)
    sec = round(time.perf_counter() - t0, 2)
    print(f"[patches] train={X_tr.shape} val={X_va.shape} classes={n_classes} ({sec}s)", flush=True)
    return dict(train_n=int(len(y_tr)), val_n=int(len(y_va)), n_classes=n_classes, seconds=sec)


def _export_fused_cnn_onnx(weights: dict[str, np.ndarray], out_path: Path) -> None:
    """Pure-Python ONNX (opset 13) serializer for fused Conv(3x3)+Relu stack + Gemm."""
    mk_t = (
        lambda nm, a, dt=1: b"".join(_pb_field(1, 0, d) for d in a.shape)
        + _pb_field(2, 0, dt)
        + _pb_field(8, 2, nm)
        + _pb_field(9, 2, a.tobytes())
    )

    def mk_vi(nm: bytes, dt: int, dims: list):
        d_pb = b"".join(
            _pb_field(1, 2, _pb_field(2, 2, d) if isinstance(d, bytes) else _pb_field(1, 0, int(d)))
            for d in dims
        )
        return _pb_field(1, 2, nm) + _pb_field(2, 2, _pb_field(1, 2, _pb_field(1, 0, dt) + _pb_field(2, 2, d_pb)))

    mk_ai = lambda nm, val: _pb_field(1, 2, nm) + _pb_field(3, 0, val) + _pb_field(20, 0, 2)
    mk_ais = lambda nm, vals: _pb_field(1, 2, nm) + b"".join(_pb_field(8, 0, v) for v in vals) + _pb_field(20, 0, 7)

    nodes = []
    inits = []
    cur = b"ink"
    n_convs = int(weights["n_convs"])
    for i in range(n_convs):
        W_c = np.ascontiguousarray(weights[f"c{i}_w"], dtype="<f4")
        b_c = np.ascontiguousarray(weights[f"c{i}_b"], dtype="<f4")
        stride = int(weights[f"c{i}_stride"])
        pad = int(weights[f"c{i}_pad"])
        inits.append(_pb_field(5, 2, mk_t(f"cw{i}".encode(), W_c, 1)))
        inits.append(_pb_field(5, 2, mk_t(f"cb{i}".encode(), b_c, 1)))
        c_out = f"co{i}".encode()
        r_out = f"ro{i}".encode()
        nodes.append(
            _pb_field(1, 2, cur)
            + _pb_field(1, 2, f"cw{i}".encode())
            + _pb_field(1, 2, f"cb{i}".encode())
            + _pb_field(2, 2, c_out)
            + _pb_field(4, 2, b"Conv")
            + _pb_field(5, 2, mk_ais(b"strides", [stride, stride]))
            + _pb_field(5, 2, mk_ais(b"pads", [pad, pad, pad, pad]))
        )
        nodes.append(_pb_field(1, 2, c_out) + _pb_field(2, 2, r_out) + _pb_field(4, 2, b"Relu"))
        cur = r_out

    inits.append(_pb_field(5, 2, mk_t(b"flat_shape", np.array([0, -1], dtype="<i8"), 7)))
    nodes.append(
        _pb_field(1, 2, cur)
        + _pb_field(1, 2, b"flat_shape")
        + _pb_field(2, 2, b"flat")
        + _pb_field(4, 2, b"Reshape")
    )
    W_fc = np.ascontiguousarray(weights["fc_w"], dtype="<f4")  # [out, in]
    b_fc = np.ascontiguousarray(weights["fc_b"], dtype="<f4")
    inits.append(_pb_field(5, 2, mk_t(b"fcw", W_fc, 1)))
    inits.append(_pb_field(5, 2, mk_t(b"fcb", b_fc, 1)))
    nodes.append(
        _pb_field(1, 2, b"flat")
        + _pb_field(1, 2, b"fcw")
        + _pb_field(1, 2, b"fcb")
        + _pb_field(2, 2, b"logits")
        + _pb_field(4, 2, b"Gemm")
        + _pb_field(5, 2, mk_ai(b"transB", 1))
    )
    n_out = int(W_fc.shape[0])
    graph = (
        b"".join(_pb_field(1, 2, nd) for nd in nodes)
        + _pb_field(2, 2, b"jp_pairs")
        + b"".join(inits)
        + _pb_field(11, 2, mk_vi(b"ink", 1, [b"batch", 1, H, W]))
        + _pb_field(12, 2, mk_vi(b"logits", 1, [b"batch", n_out]))
    )
    model_bytes = _pb_field(1, 0, 8) + _pb_field(7, 2, graph) + _pb_field(8, 2, _pb_field(2, 0, 13))
    out_path.write_bytes(model_bytes)


def train_and_export(data_npz: Path, out_dir: Path, alphabet: list[str], mine_info: dict, patch_info: dict, epochs: int = 12) -> dict:
    """Run PyTorch CUDA training in WSL2, analytically fuse BN, export native ONNX, verify ORT parity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fused_npz = out_dir / "fused_weights.npz"
    metrics_json = out_dir / "train_metrics.json"
    sample_npz = out_dir / "parity_sample.npz"

    wsl_script = f"""
import json, time, copy
import numpy as np
import torch
from torch import nn

torch.manual_seed({TRAIN_SEED})
device = "cuda" if torch.cuda.is_available() else "cpu"
d = np.load("{_to_wsl(data_npz)}")
X_tr = torch.from_numpy(d["X_tr"]).unsqueeze(1).to(device)
y_tr = torch.from_numpy(d["y_tr"].astype(np.int64)).to(device)
X_va = torch.from_numpy(d["X_va"]).unsqueeze(1).to(device)
y_va = torch.from_numpy(d["y_va"].astype(np.int64)).to(device)
n_cls = int(y_tr.max().item() + 1)
assert X_tr.shape[2:] == ({H}, {W})

def blk(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

net = nn.Sequential(
    blk(1, 24, 2),   # 16x26
    blk(24, 32, 1),
    blk(32, 48, 2),  # 8x13
    blk(48, 64, 1),
    blk(64, 96, 2),  # 4x7
    blk(96, 64, 1),
    nn.Flatten(),
    nn.Linear(64 * 4 * 7, n_cls),
).to(device)

ema = copy.deepcopy(net).eval().requires_grad_(False)
batch = 256
steps_ep = (len(y_tr) + batch - 1) // batch
opt = torch.optim.AdamW(net.parameters(), lr=0.0028, weight_decay=0.012)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0028, total_steps={epochs} * steps_ep, pct_start=0.14)
t0 = time.monotonic()
step = 0
hist = []
for ep in range(1, {epochs} + 1):
    net.train()
    tot = 0.0
    nb = 0
    for idx in torch.randperm(len(y_tr), device=device).split(batch):
        step += 1
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = net(X_tr[idx].float() / 255.0)
            loss = nn.functional.cross_entropy(logits, y_tr[idx], label_smoothing=0.02)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            tot += float(loss.item())
            nb += 1
            alpha = max(0.015, 5.0 / (5.0 + step))
            for p_e, p_n in zip(ema.parameters(), net.parameters()):
                p_e.lerp_(p_n, alpha)
            for b_e, b_n in zip(ema.buffers(), net.buffers()):
                if b_e.is_floating_point():
                    b_e.lerp_(b_n, alpha)
    ema.eval()
    with torch.no_grad():
        va_preds = torch.cat([ema(b.float() / 255.0) for b in X_va.split(256)]).argmax(1)
        acc = float((va_preds == y_va).float().mean().item())
        known_mask = y_va < (n_cls - 1)
        known_acc = float((va_preds[known_mask] == y_va[known_mask]).float().mean().item())
    hist.append(dict(epoch=ep, loss=round(tot / nb, 5), val_acc=round(acc, 5), val_known_acc=round(known_acc, 5)))
    print(f"ep {{ep}} {{round(time.monotonic() - t0, 1)}}s loss={{tot/nb:.4f}} val={{acc:.4f}} known={{known_acc:.4f}}", flush=True)

ema = ema.cpu().eval()
fused = dict(n_convs=np.array(6, dtype=np.int32))
ci = 0
for mod in ema:
    if isinstance(mod, nn.Sequential):
        conv, bn, _ = mod
        w = conv.weight.detach().float().numpy()
        mean = bn.running_mean.detach().float().numpy()
        var = bn.running_var.detach().float().numpy()
        gamma = bn.weight.detach().float().numpy()
        beta = bn.bias.detach().float().numpy()
        scale = gamma / np.sqrt(var + bn.eps)
        w_f = w * scale[:, None, None, None]
        b_f = beta - mean * scale
        fused[f"c{{ci}}_w"] = w_f.astype(np.float32)
        fused[f"c{{ci}}_b"] = b_f.astype(np.float32)
        fused[f"c{{ci}}_stride"] = np.array(conv.stride[0], dtype=np.int32)
        fused[f"c{{ci}}_pad"] = np.array(conv.padding[0], dtype=np.int32)
        ci += 1
fc = ema[-1]
fused["fc_w"] = fc.weight.detach().float().numpy().astype(np.float32)
fused["fc_b"] = fc.bias.detach().float().numpy().astype(np.float32)
np.savez("{_to_wsl(fused_npz)}", **fused)

samp_x = X_va[:32].cpu().float() / 255.0
with torch.no_grad():
    samp_y = ema(samp_x).numpy().astype(np.float32)
np.savez("{_to_wsl(sample_npz)}", x=samp_x.numpy().astype(np.float32), y=samp_y)
params = sum(p.numel() for p in ema.parameters())
with open("{_to_wsl(metrics_json)}", "w") as f:
    json.dump(dict(device=device, torch=str(torch.__version__), parameters=params, epochs={epochs}, history=hist, seconds=round(time.monotonic() - t0, 2)), f, indent=2)
"""
    print("[train] starting WSL2 PyTorch CUDA training...", flush=True)
    proc = subprocess.run(["wsl", WSL_PYTHON, "-c", wsl_script], capture_output=False, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL2 training failed with code {proc.returncode}")

    onnx_path = out_dir / "jp_pairs.onnx"
    with np.load(fused_npz) as fz:
        weights = {k: fz[k] for k in fz.files}
    _export_fused_cnn_onnx(weights, onnx_path)

    # Verify ONNX numerical parity on Windows CPUExecutionProvider
    with np.load(sample_npz) as sp:
        sx, sy = sp["x"], sp["y"]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    oy = sess.run(["logits"], {"ink": sx})[0]
    max_diff = float(np.max(np.abs(sy - oy)))
    np.testing.assert_allclose(sy, oy, rtol=1e-4, atol=1e-4)
    print(f"[onnx] verified CPU parity max_diff={max_diff:.2e} size={onnx_path.stat().st_size} bytes", flush=True)

    import hashlib

    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    train_metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    meta = dict(
        sha256=sha,
        shape=[H, W],
        alphabet=alphabet,
        n_classes=len(alphabet) + 1,
        train_seed=TRAIN_SEED,
        parity_max_diff=max_diff,
        size_bytes=onnx_path.stat().st_size,
        mining=mine_info,
        patches=patch_info,
        training=train_metrics,
    )
    (out_dir / "jp_pairs.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    # Clean temporary weight/sample npz
    fused_npz.unlink(missing_ok=True)
    sample_npz.unlink(missing_ok=True)
    metrics_json.unlink(missing_ok=True)
    return meta


def build_jp_pairs_model(tmp_dir: Path, model_out: Path, epochs: int = 12) -> dict:
    if (model_out / "jp_pairs.onnx").exists() and (model_out / "jp_pairs.json").exists():
        print("[jp_pairs] reusing existing model in", model_out, flush=True)
        return json.loads((model_out / "jp_pairs.json").read_text(encoding="utf-8"))
    alphabet, mine_info = mine_confusables(n_lines=4800, max_alphabet=160)
    patch_npz = tmp_dir / "jp_pair_patches.npz"
    patch_info = render_patch_dataset(alphabet, patch_npz, train_per_class=260, val_per_class=36)
    meta = train_and_export(patch_npz, model_out, alphabet, mine_info, patch_info, epochs=epochs)
    patch_npz.unlink(missing_ok=True)
    return meta
