"""100% commercial-clean Lightweight Line Detector (d4_clean_lite) distilled from d4_clean.

Uses structured channel pruning (ratio=0.68) on folded models/d4_clean/det.onnx
to inherit d4_clean's 60k-step learned multi-scale features, followed by pure
continuous soft-map teacher distillation on clean+noisy real/synthetic document crops.

Lineage policy:
- Strictly commercial-clean: FONT_DIR open fonts, prep_clean.pkl (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc),
  detsynth/detsynth2 synthetic pages, zero wordfreq, zero Windows fonts.

Usage:
  python commercial_det_lite.py DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--teacher models/d4_clean/det.onnx] [--steps 3500] [--batch 16]
"""
import argparse
import copy
import os
import pickle
import sys
import time
import numpy as np
import onnx
from onnx import numpy_helper as nh
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_synth as CS
import commercial_det as CD
from detnet import Export

SZ = CD.SZ


class OnnxDetTeacher(nn.Module):
    """Run folded det.onnx directly in PyTorch (CUDA/FP16) as a frozen distillation teacher."""

    def __init__(self, det_onnx: str):
        super().__init__()
        m = onnx.load(det_onnx)
        self.inp = m.graph.input[0].name
        self.out_name = m.graph.output[0].name
        self.nodes = []
        self.P = nn.ParameterDict()
        self.B = set()
        self.names = {}

        def _reg(name, arr):
            pk = f"p{len(self.names)}"
            self.names[name] = pk
            if np.issubdtype(arr.dtype, np.floating):
                self.P[pk] = nn.Parameter(torch.from_numpy(arr.copy()), requires_grad=False)
            else:
                self.register_buffer(pk, torch.from_numpy(arr.copy()))
                self.B.add(pk)

        for i in m.graph.initializer:
            _reg(i.name, nh.to_array(i))
        for n in m.graph.node:
            at = {a.name: (list(a.ints) if a.ints else nh.to_array(a.t) if a.HasField("t") else a.f if a.HasField("f") else a.i) for a in n.attribute}
            if n.op_type == "Constant":
                _reg(n.output[0], np.array(at["value"]))
                continue
            self.nodes.append((n.op_type, list(n.input), list(n.output), at))

    def _get(self, k, v):
        if k in self.names:
            pk = self.names[k]
            return self.P[pk] if pk in self.P else getattr(self, pk)
        return v[k]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = {self.inp: x}
        for op, i, o, at in self.nodes:
            if op == "Conv":
                w = self._get(i[1], v)
                b = self._get(i[2], v) if len(i) > 2 else None
                p = at.get("pads", [0, 0, 0, 0])
                r = F.conv2d(self._get(i[0], v), w, b, at.get("strides", [1, 1]), p[:2], at.get("dilations", [1, 1]), at.get("group", 1))
            elif op == "Relu":
                r = F.relu(self._get(i[0], v))
            elif op == "Add":
                r = self._get(i[0], v) + self._get(i[1], v)
            elif op == "Resize":
                t0 = self._get(i[0], v)
                if len(i) >= 3 and i[2]:
                    sc = self._get(i[2], v).detach().cpu().numpy().tolist()
                    r = F.interpolate(t0, scale_factor=(float(sc[2]), float(sc[3])), mode="nearest")
                else:
                    r = F.interpolate(t0, scale_factor=2.0, mode="nearest")
            elif op == "Concat":
                r = torch.cat([self._get(k, v) for k in i], dim=int(at.get("axis", 1)))
            elif op == "Sigmoid":
                r = torch.sigmoid(self._get(i[0], v))
            elif op == "Slice":
                t0 = self._get(i[0], v)
                starts = self._get(i[1], v).detach().cpu().tolist()
                ends = self._get(i[2], v).detach().cpu().tolist()
                axes = self._get(i[3], v).detach().cpu().tolist() if len(i) > 3 else list(range(len(starts)))
                sl = [slice(None)] * t0.dim()
                for ax, st, en in zip(axes, starts, ends):
                    sl[int(ax)] = slice(int(st), int(en))
                r = t0[tuple(sl)]
            else:
                raise NotImplementedError(op)
            v[o[0]] = r
        return v[self.out_name]


class PrunedDetNet(nn.Module):
    """Trainable raw-logit+height detector parsed & structurally pruned from folded det.onnx."""

    def __init__(self, det_onnx: str):
        super().__init__()
        m = onnx.load(det_onnx)
        self.inp = m.graph.input[0].name
        raw_nodes = []
        self.P = nn.ParameterDict()
        self.names = {}

        def _reg(name, arr):
            pk = f"p{len(self.names)}"
            self.names[name] = pk
            if np.issubdtype(arr.dtype, np.floating):
                self.P[pk] = nn.Parameter(torch.from_numpy(arr.copy()), requires_grad=True)
            else:
                self.register_buffer(pk, torch.from_numpy(arr.copy()))

        init_names = {i.name for i in m.graph.initializer}
        for i in m.graph.initializer:
            _reg(i.name, nh.to_array(i))
        for n in m.graph.node:
            at = {a.name: (list(a.ints) if a.ints else nh.to_array(a.t) if a.HasField("t") else a.f if a.HasField("f") else a.i) for a in n.attribute}
            if n.op_type == "Constant":
                arr = np.array(at["value"])
                pk = f"p{len(self.names)}"
                self.names[n.output[0]] = pk
                self.register_buffer(pk, torch.from_numpy(arr.copy()))
                continue
            raw_nodes.append((n.op_type, list(n.input), list(n.output), at))

        # Keep backbone+FPN+head nodes strictly up to the last Conv (/net/out/Conv -> raw [B, 2, H/2, W/2])
        last_conv_idx = max(idx for idx, nd in enumerate(raw_nodes) if nd[0] == "Conv")
        self.raw_out = raw_nodes[last_conv_idx][2][0]
        need = {self.raw_out}
        kept = []
        for nd in reversed(raw_nodes[:last_conv_idx + 1]):
            if any(o in need for o in nd[2]):
                kept.append(nd)
                need.update(k for k in nd[1] if k not in init_names and k not in self.names)
        self.nodes = kept[::-1]

        # Drop unused parameters from Slice/Concat constants
        used_keys = {self.names[k] for nd in self.nodes for k in nd[1] if k in self.names}
        for pk in list(self.P.keys()):
            if pk not in used_keys:
                del self.P[pk]

    def _get(self, k, v):
        if k in self.names:
            pk = self.names[k]
            return self.P[pk] if pk in self.P else getattr(self, pk)
        return v[k]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = {self.inp: x}
        for op, i, o, at in self.nodes:
            if op == "Conv":
                w = self._get(i[1], v)
                b = self._get(i[2], v) if len(i) > 2 else None
                p = at.get("pads", [0, 0, 0, 0])
                r = F.conv2d(self._get(i[0], v), w, b, at.get("strides", [1, 1]), p[:2], at.get("dilations", [1, 1]), at.get("group", 1))
            elif op == "Relu":
                r = F.relu(self._get(i[0], v))
            elif op == "Add":
                r = self._get(i[0], v) + self._get(i[1], v)
            elif op == "Resize":
                r = F.interpolate(self._get(i[0], v), scale_factor=2.0, mode="nearest")
            elif op == "Concat":
                r = torch.cat([self._get(k, v) for k in i], dim=int(at.get("axis", 1)))
            else:
                raise NotImplementedError(op)
            v[o[0]] = r
        return v[self.raw_out]


def prune_det_teacher(teacher_onnx: str, batches, ratio: float = 0.68, device: str = "cuda"):
    """Structurally prune channels of folded det.onnx while folding dropped-channel means into biases."""
    net = PrunedDetNet(teacher_onnx).to(device).eval()
    par = {}

    def find(k):
        while par.setdefault(k, k) != k:
            par[k] = par[par[k]]
            k = par[k]
        return k

    w_of = lambda nd: net.P[net.names[nd[1][1]]]
    is_dw = lambda nd: nd[3].get("group", 1) > 1
    feat_concats = []
    for nd in net.nodes:
        op, i, o, _ = nd
        if op == "Conv":
            if is_dw(nd):
                par[find(o[0])] = find(i[0])
            else:
                find(o[0])
                find(i[0])
        elif op == "Add":
            par[find(i[1])] = find(i[0])
            par[find(o[0])] = find(i[0])
        elif op in ("Relu", "Resize"):
            par[find(o[0])] = find(i[0])
        elif op == "Concat":
            feat_concats.append((o[0], list(i)))
            find(o[0])

    rec = {}
    with torch.no_grad():
        for xb in batches:
            v = {net.inp: xb.to(device)}
            for nd in net.nodes:
                op, i, o, at = nd
                if op == "Conv":
                    inp = net._get(i[0], v)
                    if not is_dw(nd):
                        a_ = inp.detach().transpose(0, 1).flatten(1)
                        e = rec.setdefault(i[0], [0.0, 0.0, 0])
                        e[0] = e[0] + (a_ ** 2).mean(1)
                        e[1] = e[1] + a_.mean(1)
                        e[2] += 1
                    w = net._get(i[1], v)
                    b = net._get(i[2], v) if len(i) > 2 else None
                    p = at.get("pads", [0, 0, 0, 0])
                    r = F.conv2d(inp, w, b, at.get("strides", [1, 1]), p[:2], at.get("dilations", [1, 1]), at.get("group", 1))
                elif op == "Relu":
                    r = F.relu(net._get(i[0], v))
                elif op == "Add":
                    r = net._get(i[0], v) + net._get(i[1], v)
                elif op == "Resize":
                    r = F.interpolate(net._get(i[0], v), scale_factor=2.0, mode="nearest")
                elif op == "Concat":
                    r = torch.cat([net._get(k, v) for k in i], dim=int(at.get("axis", 1)))
                else:
                    raise NotImplementedError(op)
                v[o[0]] = r

    rec = {k: (val[0] / val[2], val[1] / val[2]) for k, val in rec.items()}
    imp = {}
    concat_group_map = {find(co): cis for co, cis in feat_concats}
    out_g = find(net.raw_out)
    in_g = find(net.inp)

    for nd in net.nodes:
        if nd[0] == "Conv" and not is_dw(nd):
            inp_t = nd[1][0]
            fg = find(inp_t)
            w2 = (w_of(nd).data ** 2).flatten(2).sum(2).sum(0)
            msq = rec[inp_t][0]
            if fg in concat_group_map:
                off = 0
                for ci in concat_group_map[fg]:
                    c_len = next(w_of(n2).shape[0] for n2 in net.nodes if n2[0] == "Conv" and not is_dw(n2) and find(n2[2][0]) == find(ci))
                    g_ = find(ci)
                    imp[g_] = imp.get(g_, 0) + msq[off:off + c_len] * w2[off:off + c_len]
                    off += c_len
            else:
                imp[fg] = imp.get(fg, 0) + msq * w2

    keep = {}
    for g_, v_imp in imp.items():
        n = len(v_imp)
        if g_ in (in_g, out_g) or n <= 2:
            k = n
        else:
            k = max(8, int(round(n * ratio / 4)) * 4)
        keep[g_] = torch.sort(torch.topk(v_imp, k).indices).values

    for co, cis in feat_concats:
        parts = []
        off = 0
        for ci in cis:
            c_len = next(w_of(n2).shape[0] for n2 in net.nodes if n2[0] == "Conv" and not is_dw(n2) and find(n2[2][0]) == find(ci))
            parts.append(keep[find(ci)] + off)
            off += c_len
        keep[find(co)] = torch.cat(parts)

    for nd in net.nodes:
        if nd[0] != "Conv":
            continue
        _, i, o, at = nd
        w = w_of(nd).data
        b = net.P[net.names[i[2]]].data if len(i) > 2 else torch.zeros(w.shape[0], device=w.device)
        ko = keep.get(find(o[0]))
        if is_dw(nd):
            w = w[ko]
            b = b[ko]
            at["group"] = int(len(ko))
        else:
            ki = keep.get(find(i[0]))
            if ki is not None and len(ki) < w.shape[1]:
                mean = rec[i[0]][1]
                drop = torch.ones(w.shape[1], dtype=torch.bool, device=w.device)
                drop[ki] = False
                b = b + (w.flatten(2).sum(2)[:, drop] * mean[drop]).sum(1)
                w = w[:, ki]
            if ko is not None and len(ko) < w.shape[0]:
                w = w[ko]
                b = b[ko]
        net.P[net.names[i[1]]] = nn.Parameter(w.clone())
        if len(i) > 2:
            net.P[net.names[i[2]]] = nn.Parameter(b.clone())
        else:
            pk = f"p{len(net.names)}"
            net.names[o[0] + "_bias"] = pk
            net.P[pk] = nn.Parameter(b.clone())
            i.append(o[0] + "_bias")

    for p in net.P.values():
        p.requires_grad_(True)
    return net


def _export_det(net, onnx_path):
    m = copy.deepcopy(net).eval().cpu()
    torch.onnx.export(
        Export(m),
        torch.ones(1, 1, 640, 640),
        onnx_path,
        input_names=["image"],
        output_names=["map"],
        dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h2", 3: "w2"}},
        opset_version=17,
        dynamo=False,
    )
    return onnx_path


def train_det_lite(
    data_root: str,
    prep_pkl: str,
    out_dir: str,
    teacher_onnx: str = "models/d4_clean/det.onnx",
    steps: int = 3500,
    anchor_steps: int = 0,
    bs: int = 16,
    workers: int = 4,
    lr: float = 1.5e-3,
    real_frac: float = 0.55,
    ratio: float = 0.68,
):
    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = (dev == "cuda")

    teach = pickle.load(open(prep_pkl, "rb")) if prep_pkl and os.path.exists(prep_pkl) else {}
    CS.assert_clean_keys(teach.keys())
    keys = sorted(teach)
    tr_keys = CD._clean_tr_keys(keys, data_root)
    val_keys = [k for i, k in enumerate(keys) if i % 40 == 0]
    rng = np.random.default_rng(777)
    val_r = [CD.real_sample_clean(rng, teach, val_keys, data_root, key=k, size=960, aug=False) for k in val_keys[:48]] if val_keys else []
    val_imgs = [a for a, _, _ in val_r]

    cal_batches = [
        torch.from_numpy(np.stack([p.astype(np.float32) / 255.0 for p in val_imgs[i:i + 4]])[:, None])
        for i in range(0, min(len(val_imgs), 48) - 3, 4)
    ]

    teacher = OnnxDetTeacher(teacher_onnx).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    net = prune_det_teacher(teacher_onnx, cal_batches, ratio=ratio, device=dev)
    print(
        f"d4_clean_lite (pruned ratio={ratio}): params={sum(p.numel() for p in net.parameters())} "
        f"real_pages={len(tr_keys)} val_real={len(val_imgs)} steps={steps} batch={bs}",
        flush=True,
    )

    @torch.no_grad()
    def eval_teacher_map(m):
        if not val_imgs:
            return 0.0, 1.0
        m.eval()
        maes, inter, union = [], 0.0, 0.0
        for p in val_imgs[:40]:
            x = torch.from_numpy(p.astype(np.float32) / 255.0)[None, None].to(dev)
            pt = teacher(x)[:, 0].float()
            pr = m(x)[:, 0].float().sigmoid()
            maes.append(float((pr - pt).abs().mean()))
            inter += float((pr * pt).sum())
            union += float(pr.sum() + pt.sum())
        m.train()
        return float(np.mean(maes)), (2.0 * inter + 1.0) / (union + 1.0)

    mae0, dice0 = eval_teacher_map(net)
    print(f"  step-0 pruned val vs teacher: map_prob_MAE={mae0:.4f} soft_dice={dice0:.4f}", flush=True)
    pt_path = os.path.join(out_dir, "det.pt")
    torch.save(net.state_dict(), pt_path)

    total_steps = steps + max(0, int(anchor_steps))
    if total_steps > 0:
        net.train()
        dl = torch.utils.data.DataLoader(
            CD.CleanAnchorStream(41, data_root, prep_pkl, real_frac=real_frac, tr_keys=tr_keys),
            batch_size=bs,
            num_workers=workers,
            persistent_workers=workers > 0,
            prefetch_factor=4 if workers > 0 else None,
            multiprocessing_context="spawn" if workers > 0 else None,
        )
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)
        scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
        ema = copy.deepcopy(net).eval()

        t0 = time.time()
        tl = np.zeros(3)
        eval_every = min(500, max(100, total_steps // 4))
        best_mae = 1e9

        for step, (x1, x0) in enumerate(dl, 1):
            x1 = x1.to(dev, non_blocking=True)
            x0 = x0.to(dev, non_blocking=True)
            # Mix clean (50%) and degraded (50%) student inputs against clean teacher target
            use_noisy = (torch.arange(len(x0), device=dev) % 2 == 0).view(-1, 1, 1, 1)
            x_in = torch.where(use_noisy, x1, x0)

            with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                to = teacher(x0)
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                o = net(x_in)

            lg = o[:, 0].float()
            hs = o[:, 1].float()
            pr = lg.sigmoid()
            pt = to[:, 0].float().clamp(1e-5, 1.0 - 1e-5)
            ht = to[:, 1].float()

            bce_kl = F.binary_cross_entropy_with_logits(lg, pt, reduction="none") - F.binary_cross_entropy(pt, pt, reduction="none")
            l_bce = (bce_kl * (1.0 + 6.0 * pt)).mean()
            l_dice = 1.0 - (2.0 * (pr * pt).sum() + 1.0) / (pr.sum() + pt.sum() + 1.0)
            hp = pt > 0.20
            l_h = ((hs[hp] - ht[hp]).abs() * pt[hp]).sum() / pt[hp].sum().clamp(min=1.0) if hp.any() else lg.sum() * 0.0
            loss = l_bce + l_dice + 3.0 * l_h

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            d_ema = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for a, b_p in zip(ema.parameters(), net.parameters()):
                    a.lerp_(b_p, 1.0 - d_ema)

            tl += [float(l_bce.item()), float(l_dice.item()), float(l_h.item())]
            if step % 250 == 0 or step == total_steps:
                n_ = 250 if step % 250 == 0 else (step % 250)
                print(f"step {step}/{total_steps} bce={tl[0]/n_:.4f} dice={tl[1]/n_:.4f} h={tl[2]/n_:.4f} {step/(time.time()-t0):.1f} it/s", flush=True)
                tl[:] = 0
            if step % eval_every == 0 or step == total_steps:
                mae_e, dice_e = eval_teacher_map(ema)
                print(f"  val ema vs teacher: map_prob_MAE={mae_e:.4f} soft_dice={dice_e:.4f}", flush=True)
                if mae_e <= best_mae:
                    best_mae = mae_e
                    torch.save(ema.state_dict(), pt_path)
            if step >= total_steps:
                break

    net.load_state_dict(torch.load(pt_path, map_location=dev))
    onnx_path = _export_det(net, os.path.join(out_dir, "det.onnx"))
    if os.path.exists(pt_path):
        os.remove(pt_path)
    sz_kb = os.path.getsize(onnx_path) / 1024.0
    print(f"DET_LITE_DONE {onnx_path} ({sz_kb:.1f} KB)", flush=True)
    return onnx_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("prep_pkl")
    ap.add_argument("out_dir")
    ap.add_argument("--teacher", default="models/d4_clean/det.onnx")
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--anchor-steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--real-frac", type=float, default=0.55)
    ap.add_argument("--ratio", type=float, default=0.68)
    args = ap.parse_args()
    train_det_lite(args.data_root, args.prep_pkl, args.out_dir, args.teacher, args.steps, args.anchor_steps, args.batch, args.workers, args.lr, args.real_frac, args.ratio)
