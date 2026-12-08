"""100% commercial-clean Quantization-Aware Training (QAT-INT8) for g4_clean main OCR reader.

Trains a teacher-preserving FakeQuant student aligned 1-to-1 with ONNX Runtime's
quant_pre_process + Conv+Relu QDQ topology, initialized from models/g4_clean
(line_body.onnx + line_head.npz) using pure Teacher Knowledge Distillation against
the frozen FP32 g4_clean teacher, then updates the ONNX initializers in-place and
exports per-channel Static QDQ INT8 ONNX (line_body.onnx) + line_head.npz + chars.txt.

Lineage policy:
- Strictly commercial-clean: FONT_DIR open fonts, prep_clean.pkl (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc),
  commercial_synth.py text, zero wordfreq, zero post-processing rules.

Usage:
  python commercial_qat.py DATA_ROOT PREP_CLEAN_PKL OUT_DIR [--teacher models/g4_clean] [--steps 3000] [--batch 64]
"""
import argparse
import copy
import os
import shutil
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
import commercial_line as CL
import distill_net as D
from ocr_pipe import LineReader

S = CS.S


def _sanitize_key(name: str) -> str:
    return "t_" + name.replace("/", "_sl_").replace(".", "_dot_").replace(":", "_col_")


def fake_quant_weight_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel int8 [-127, 127] FakeQuant with Straight-Through Estimator."""
    qmax = 127.0
    amax = w.detach().abs().flatten(1).amax(dim=1)
    scale = (amax / qmax).clamp(min=1e-8).view(-1, *([1] * (w.dim() - 1)))
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    w_dq = w_q * scale
    return w + (w_dq - w).detach()


class ActFakeQuant(nn.Module):
    """Per-tensor asymmetric uint8 [0, 255] activation FakeQuant aligned with ORT MinMax QDQ."""

    def __init__(self, momentum: float = 0.005):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("inited", torch.tensor(0, dtype=torch.uint8))
        self.register_buffer("frozen", torch.tensor(0, dtype=torch.uint8))
        self.register_buffer("calibrating", torch.tensor(0, dtype=torch.uint8))
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(1.0))

    def start_calib(self):
        self.inited.fill_(0)
        self.frozen.fill_(0)
        self.calibrating.fill_(1)

    def end_calib(self):
        self.calibrating.fill_(0)

    def freeze(self):
        self.calibrating.fill_(0)
        self.frozen.fill_(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cal = int(self.calibrating.item()) == 1
        if cal or (self.training and int(self.frozen.item()) == 0):
            with torch.no_grad():
                x_min = torch.minimum(x.detach().float().amin(), torch.tensor(0.0, device=x.device))
                x_max = torch.maximum(x.detach().float().amax(), torch.tensor(0.0, device=x.device))
                if int(self.inited.item()) == 0:
                    self.min_val.copy_(x_min)
                    self.max_val.copy_(torch.maximum(x_max, x_min + 1e-5))
                    self.inited.fill_(1)
                elif cal:
                    # Exact running min/max during initial calibration (matches CalibrationMethod.MinMax)
                    self.min_val.copy_(torch.minimum(self.min_val, x_min))
                    self.max_val.copy_(torch.maximum(self.max_val, x_max))
                else:
                    m = self.momentum
                    self.min_val.lerp_(x_min, m)
                    self.max_val.lerp_(torch.maximum(x_max, self.min_val + 1e-5), m)
            if cal:
                return x
        mn = self.min_val.to(x.dtype)
        mx = torch.maximum(self.max_val.to(x.dtype), mn + 1e-5)
        scale = (mx - mn) / 255.0
        zp = torch.clamp(torch.round(-mn / scale), 0.0, 255.0)
        q = torch.clamp(torch.round(x / scale) + zp, 0.0, 255.0)
        dq = (q - zp) * scale
        return x + (dq - x).detach()


def discover_qdq_targets(teacher_body: str, pre_onnx: str):
    """Run ORT quant_pre_process + dry-run Conv+Relu QDQ to discover exact quantized tensors."""
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    quant_pre_process(teacher_body, pre_onnx, skip_symbolic_shape=True)
    mp = onnx.load(pre_onnx)
    for idx, n in enumerate(mp.graph.node):
        if not n.name:
            n.name = f"{n.op_type}_{idx}"
    onnx.save(mp, pre_onnx)

    convs = [(n.name, n.output[0]) for n in mp.graph.node if n.op_type == "Conv"]
    relus = {n.input[0]: n.name for n in mp.graph.node if n.op_type == "Relu"}
    early_prefixes = (
        "/cnn/cnn.0/",
        "/cnn/cnn.2/",
        "/cnn/cnn.3/",
        "/cnn/cnn.4/",
        "/cnn/cnn.5/",
        "/cnn/cnn.6/",
        "/cnn/cnn.7/",
        "/cnn/cnn.8/",
        "/emb/",
        "/gate/",
    )
    excl_convs = [convs[0], convs[-3], convs[-2], convs[-1]]
    excl_set_names = {
        n.name
        for n in mp.graph.node
        if n.op_type in ("Conv", "Relu") and (n.name.startswith(early_prefixes) or n.name in {nm for nm, _ in excl_convs})
    }
    excl_set_names.update(relus[o] for _, o in excl_convs if o in relus)
    nodes_to_exclude = sorted(excl_set_names)

    class _DummyReader(CalibrationDataReader):
        def __init__(self):
            self._it = iter([{"image": np.ones((2, 1, 32, 320), dtype=np.float32)}])

        def get_next(self):
            return next(self._it, None)

    dry_onnx = pre_onnx + ".dry.onnx"
    quantize_static(
        pre_onnx,
        dry_onnx,
        _DummyReader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "Relu"],
        nodes_to_exclude=nodes_to_exclude,
        calibrate_method=CalibrationMethod.MinMax,
    )
    md = onnx.load(dry_onnx)
    q_act_tensors = sorted({n.input[0] for n in md.graph.node if n.op_type == "QuantizeLinear"})
    if os.path.exists(dry_onnx):
        os.remove(dry_onnx)

    excl_set = set(nodes_to_exclude)
    q_weight_tensors = {n.input[1] for n in mp.graph.node if n.op_type == "Conv" and n.name not in excl_set}
    return nodes_to_exclude, q_act_tensors, q_weight_tensors


class QATBodyNet(nn.Module):
    """Trainable QAT body parsed 1-to-1 from quant_pre_process'd pre_onnx."""

    def __init__(self, pre_onnx: str, q_act_tensors, q_weight_tensors):
        super().__init__()
        m = onnx.load(pre_onnx)
        self.outs = [o.name for o in m.graph.output]
        self.inp = m.graph.input[0].name
        emb_out = self.outs[0]
        raw_nodes = [
            (
                n.op_type,
                list(n.input),
                list(n.output),
                {a.name: (list(a.ints) if a.ints else nh.to_array(a.t) if a.HasField("t") else a.i) for a in n.attribute},
            )
            for n in m.graph.node
        ]
        init_map = {i.name: nh.to_array(i).copy() for i in m.graph.initializer}
        const_map = {}
        for op, i, o, at in raw_nodes:
            if op == "Constant":
                const_map[o[0]] = np.array(at["value"]).copy()

        need = {emb_out}
        kept = []
        for op, i, o, at in reversed(raw_nodes):
            if op == "Constant":
                continue
            if any(x in need for x in o):
                kept.append((op, i, o, at))
                need.update(k for k in i if k not in init_map and k not in const_map)
        kept = kept[::-1]

        self.P = nn.ParameterDict()
        self.B = set()
        self.names = {}
        self.init_to_param = {}
        for k, arr in {**init_map, **const_map}.items():
            if any(k in nd[1] for nd in kept):
                pk = f"p{len(self.names)}"
                self.names[k] = pk
                if np.issubdtype(arr.dtype, np.floating):
                    self.P[pk] = nn.Parameter(torch.from_numpy(arr.copy()), requires_grad=True)
                    if k in init_map:
                        self.init_to_param[k] = pk
                else:
                    self.register_buffer(pk, torch.from_numpy(arr.copy()))
                    self.B.add(pk)

        self.nodes = kept
        self.q_weight_set = set(q_weight_tensors)
        self.q_act_map = {t: _sanitize_key(t) for t in q_act_tensors}
        self.act_fq = nn.ModuleDict({sk: ActFakeQuant() for sk in self.q_act_map.values()})
        self.qat_enabled = True

        # Preserve original gate initializers and structure for fine-tuning
        all_convs = [nd for nd in raw_nodes if nd[0] == "Conv"]
        self.gate_convs = all_convs[-2:]
        self.E = int(init_map[self.gate_convs[0][1][1]].shape[1])
        self.gate = nn.Sequential(nn.Conv1d(self.E, 64, 1), nn.ReLU(inplace=True), nn.Conv1d(64, 1, 1))
        with torch.no_grad():
            self.gate[0].weight.copy_(torch.from_numpy(init_map[self.gate_convs[0][1][1]]))
            self.gate[0].bias.copy_(torch.from_numpy(init_map[self.gate_convs[0][1][2]]))
            self.gate[2].weight.copy_(torch.from_numpy(init_map[self.gate_convs[1][1][1]]))
            self.gate[2].bias.copy_(torch.from_numpy(init_map[self.gate_convs[1][1][2]]))

    def start_calib(self):
        for m in self.act_fq.values():
            m.start_calib()

    def end_calib(self):
        for m in self.act_fq.values():
            m.end_calib()

    def freeze_observers(self):
        for m in self.act_fq.values():
            m.freeze()

    def get_act_ranges(self):
        ranges = {}
        for tname, sk in self.q_act_map.items():
            fq = self.act_fq[sk]
            ranges[tname] = (float(fq.min_val.item()), float(fq.max_val.item()))
        return ranges

    def _get(self, k, v):
        if k in self.names:
            pk = self.names[k]
            return self.P[pk] if pk in self.P else getattr(self, pk)
        return v[k]

    def feat(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled and self.inp in self.q_act_map:
            x = self.act_fq[self.q_act_map[self.inp]](x)
        v = {self.inp: x}
        for op, i, o, at in self.nodes:
            if op == "Conv":
                inp = self._get(i[0], v)
                w = self._get(i[1], v)
                b = self._get(i[2], v) if len(i) > 2 else None
                if self.qat_enabled and i[1] in self.q_weight_set:
                    w = fake_quant_weight_per_channel(w)
                p = at.get("pads", [0] * (2 * (w.dim() - 2)))
                nd = w.dim() - 2
                r = (F.conv2d if nd == 2 else F.conv1d)(
                    inp, w, b, at.get("strides", [1] * nd), p[:nd], at.get("dilations", [1] * nd), at.get("group", 1)
                )
            elif op == "Relu":
                r = F.relu(self._get(i[0], v))
            elif op == "Add":
                r = self._get(i[0], v) + self._get(i[1], v)
            elif op == "Squeeze":
                ax = int(self._get(i[1], v).reshape(-1)[0]) if len(i) > 1 else at["axes"][0]
                r = self._get(i[0], v).squeeze(ax)
            elif op == "Gather":
                r = self._get(i[0], v).select(at.get("axis", 0), int(self._get(i[1], v)))
            else:
                raise NotImplementedError(op)
            if self.qat_enabled and o[0] in self.q_act_map:
                r = self.act_fq[self.q_act_map[o[0]]](r)
            v[o[0]] = r
        return v[self.outs[0]]

    def forward(self, x: torch.Tensor):
        f = self.feat(x)
        return f, self.gate(f.detach() if self.training else f)[:, 0]


def _write_updated_pre_onnx(pre_onnx: str, net: QATBodyNet, out_onnx: str):
    mp = onnx.load(pre_onnx)
    repl = {}
    for init_name, pk in net.init_to_param.items():
        repl[init_name] = net.P[pk].detach().cpu().numpy().astype(np.float32)
    # Write re-tuned gate weights as well
    repl[net.gate_convs[0][1][1]] = net.gate[0].weight.detach().cpu().numpy().astype(np.float32)
    repl[net.gate_convs[0][1][2]] = net.gate[0].bias.detach().cpu().numpy().astype(np.float32)
    repl[net.gate_convs[1][1][1]] = net.gate[2].weight.detach().cpu().numpy().astype(np.float32)
    repl[net.gate_convs[1][1][2]] = net.gate[2].bias.detach().cpu().numpy().astype(np.float32)

    for init in mp.graph.initializer:
        if init.name in repl:
            init.CopyFrom(nh.from_array(repl[init.name], name=init.name))
    onnx.save(mp, out_onnx)


def _attach_meta(onnx_path: str, tau: float):
    mq = onnx.load(onnx_path)
    while len(mq.metadata_props):
        mq.metadata_props.pop()
    for k, val in {
        "tau": f"{tau:.6f}",
        "head": "line_head.npz",
        "qat": "per_channel_qdq_int8",
        "lineage": "commercial_clean",
    }.items():
        e = mq.metadata_props.add()
        e.key = k
        e.value = str(val)
    onnx.save(mq, onnx_path)


def train_qat(
    data_root: str,
    prep_pkl: str,
    out_dir: str,
    teacher_dir: str = "models/g4_clean",
    steps: int = 3000,
    bs: int = 64,
    lr: float = 2.5e-5,
    workers: int = 4,
    replay: int = 2,
    freeze_frac: float = 0.70,
):
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.calibrate import TensorData, TensorsData
    from onnxruntime.quantization.qdq_quantizer import QDQQuantizer

    CS.verify_clean_lineage()
    os.makedirs(out_dir, exist_ok=True)
    stale_pt = os.path.join(out_dir, "qat.pt")
    if steps > 0 and os.path.exists(stale_pt):
        os.remove(stale_pt)
        print(f"Removed stale {stale_pt} for fresh teacher-preserving QAT run", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = (dev == "cuda")
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    teacher_body = os.path.join(teacher_dir, "line_body.onnx")
    h_orig = np.load(os.path.join(teacher_dir, "line_head.npz"))
    tau = float(h_orig["tau"])
    chars_path = os.path.join(teacher_dir, "chars.txt")
    chars = open(chars_path, encoding="utf-8").read().rstrip("\n")
    mode = "clean_v2" if len(chars) > 3620 else "clean"
    CS.set_clean_charset(mode)

    pre_onnx = os.path.join(out_dir, "_pre.onnx")
    nodes_to_exclude, q_act_tensors, q_weight_tensors = discover_qdq_targets(teacher_body, pre_onnx)
    print(f"Discovered QDQ targets: act_tensors={len(q_act_tensors)} q_weights={len(q_weight_tensors)} excluded={len(nodes_to_exclude)}", flush=True)

    T = D.Teacher(teacher_body).to(dev).eval()
    for p in T.parameters():
        p.requires_grad_(False)

    net = QATBodyNet(pre_onnx, q_act_tensors, q_weight_tensors).to(dev)
    head_W = T.W.detach().clone()
    head_b = T.b.detach().clone()

    teach, keys = CL.load_teach_clean(prep_pkl)
    val_keys = [k for i, k in enumerate(keys) if i % 40 == 0]
    rng = np.random.default_rng(2026)
    val_s = sorted([CS.line_sample_clean(rng, p_code=0.50) for _ in range(300)], key=lambda x: x[0].shape[1])
    val_o0 = sorted([CS.line_sample_clean(rng, text=CS.ident_o0(rng), p_code=1.0, p_lowres=0.25, p_o0_font=0.8) for _ in range(200)], key=lambda x: x[0].shape[1])
    val_r = sorted([x for k in val_keys[:80] for x in CL.real_lines_clean(rng, teach, k, data_root, stride=2, n=12, aug=False, max_w=960)][:600], key=lambda x: x[0].shape[1])

    # Dense concatenated multi-crop calibration strips (zero padding waste)
    cal_pool = [a for a, _ in val_r[:250]] + [a for a, _ in val_s[:150]]
    cal_strips = []
    pi = 0
    rng_cal = np.random.default_rng(7)
    for _ in range(32):
        batch = np.ones((16, 1, 32, 512), dtype=np.float32)
        for bi in range(16):
            pos = 0
            while pos < 496:
                c = cal_pool[int(rng_cal.integers(len(cal_pool)))]
                w = min(c.shape[1], 512 - pos)
                batch[bi, 0, :, pos:pos + w] = c[:, :w].astype(np.float32) / 255.0
                pos += w + 8
                pi += 1
        cal_strips.append({"image": batch})

    @torch.no_grad()
    def teacher_preds(val):
        preds = []
        for i in range(0, len(val), 32):
            x, _, ws = CL.collate(val[i:i + 32])
            _, lg = T(x.to(dev))
            preds.extend(CL.decode(lg.transpose(1, 2), ws, chars, stride=2))
        return preds

    ref_r = teacher_preds(val_r)
    ref_s = teacher_preds(val_s)
    ref_o0 = teacher_preds(val_o0)

    # Calibrate initial activation min/max across 32 dense real+synthetic batches, then lock ranges
    net.eval()
    net.start_calib()
    with torch.no_grad():
        for st in cal_strips:
            net.feat(torch.from_numpy(st["image"]).to(dev))
    net.end_calib()
    net.freeze_observers()

    @torch.no_grad()
    def eval_teacher_agree(m, hW, hb, val, ref_preds):
        if not val:
            return 1.0
        m.eval()
        preds = []
        for i in range(0, len(val), 32):
            x, _, ws = CL.collate(val[i:i + 32])
            f = m.feat(x.to(dev)).float()
            lg = (f.transpose(1, 2) @ hW.T + hb).transpose(1, 2)
            preds.extend(CL.decode(lg, ws, chars, stride=2))
        m.train()
        return float(np.mean([p == r for p, r in zip(preds, ref_preds)]))

    a0_r = eval_teacher_agree(net, head_W, head_b, val_r, ref_r)
    a0_s = eval_teacher_agree(net, head_W, head_b, val_s, ref_s)
    a0_o0 = eval_teacher_agree(net, head_W, head_b, val_o0, ref_o0)
    best_score = a0_r + 0.35 * a0_s + 0.35 * a0_o0
    print(
        f"qat step-0 calibrated ({teacher_dir} -> {out_dir}): params={sum(p.numel() for p in net.parameters())/1e6:.2f}M "
        f"| agree real={a0_r:.4f} syn={a0_s:.4f} o0={a0_o0:.4f}",
        flush=True,
    )
    torch.save({"net": net.state_dict(), "W": head_W.detach().cpu(), "b": head_b.detach().cpu()}, os.path.join(out_dir, "qat.pt"))

    if steps > 0:
        if a0_r < 0.960:
            raise RuntimeError(f"Step-0 QAT teacher agreement too low ({a0_r:.4f} < 0.960); check QDQ tensor mapping.")

        body_dec = [p for n_, p in net.named_parameters() if p.dim() > 1 and not n_.startswith("gate")]
        body_nod = [p for n_, p in net.named_parameters() if p.dim() <= 1 and not n_.startswith("gate")]
        opt = torch.optim.AdamW(
            [
                {"params": body_dec, "lr": lr, "weight_decay": 1e-5},
                {"params": body_nod, "lr": lr, "weight_decay": 0.0},
            ],
            lr=lr,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=1e-6)

        dl = torch.utils.data.DataLoader(
            CL.CleanLineStream(21, bs, data_root, prep_pkl, mode=mode, real_frac=0.45, hard_frac=0.16, stride=2, max_w=768, max_chars=48),
            batch_size=None,
            num_workers=workers,
            persistent_workers=workers > 0,
            prefetch_factor=4 if workers > 0 else None,
            multiprocessing_context="spawn" if workers > 0 else None,
        )
        it = iter(dl)
        ema = copy.deepcopy(net).eval()
        ema_W = head_W
        ema_b = head_b

        t0 = time.time()
        pool = []
        rngp = np.random.default_rng(17)
        freeze_at = int(steps * freeze_frac)
        eval_every = min(500, max(100, steps // 4))
        tl = np.zeros(2)

        for step in range(1, steps + 1):
            if step == freeze_at:
                net.freeze_observers()
                print(f"step {step}: froze QAT activation observers", flush=True)
            if step % replay == 1 or replay <= 1 or not pool:
                x_, _, ws_ = next(it)
                b = (x_.clone(), ws_.clone())
                pool.append(b)
                pool[:] = pool[-48:]
            else:
                b = pool[int(rngp.integers(len(pool)))]
            x, ws = b
            x = x.to(dev, non_blocking=True)
            ws = ws.to(dev)

            # Pure IEEE float32 forward/backward (avoid bfloat16/TF32 truncation against 8-bit FakeQuant)
            with torch.no_grad():
                fT, lgT = T(x)
            fT = fT.float()
            lgT = lgT.float()

            fS = net.feat(x).float()
            lgS = fS.transpose(1, 2) @ head_W.T + head_b

            Tn = fS.shape[2]
            n_valid = torch.clamp((ws * Tn + x.shape[3] - 1) // x.shape[3] + 1, max=Tn)
            m = torch.arange(Tn, device=dev)[None] < n_valid[:, None]

            pT = F.softmax(lgT[m], dim=-1)
            lS = F.log_softmax(lgS[m], dim=-1)
            tok_kl = F.kl_div(lS, pT, reduction="none").sum(-1)
            w_tok = torch.where(lgT[m].argmax(-1) > 0, 2.0, 1.0)
            kl = (tok_kl * w_tok).mean()

            denom = (fT ** 2).mean(1)[m].mean().clamp(min=1e-6)
            mse = ((fS - fT) ** 2).mean(1)[m].mean() / denom

            loss = kl + 1.0 * mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(body_dec + body_nod, 2.0)
            opt.step()
            sched.step()

            d_ema = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for a, b_p in zip(ema.parameters(), net.parameters()):
                    if a.is_floating_point():
                        a.lerp_(b_p, 1.0 - d_ema)
                for a, b_buf in zip(ema.buffers(), net.buffers()):
                    a.copy_(b_buf)

            tl += [float(kl.item()), float(mse.item())]
            if step % 250 == 0 or step == steps:
                n_ = 250 if step % 250 == 0 else (step % 250)
                print(f"step {step}/{steps} kl={tl[0]/n_:.4f} mse={tl[1]/n_:.4f} {step/(time.time()-t0):.1f} it/s", flush=True)
                tl[:] = 0
                if dev == "cuda":
                    torch.cuda.empty_cache()

            if step % eval_every == 0 or step == steps:
                er = eval_teacher_agree(ema, ema_W, ema_b, val_r, ref_r)
                es = eval_teacher_agree(ema, ema_W, ema_b, val_s, ref_s)
                eo = eval_teacher_agree(ema, ema_W, ema_b, val_o0, ref_o0)
                rr = eval_teacher_agree(net, head_W, head_b, val_r, ref_r)
                rs = eval_teacher_agree(net, head_W, head_b, val_s, ref_s)
                ro = eval_teacher_agree(net, head_W, head_b, val_o0, ref_o0)
                print(f"  val ema agree real={er:.4f} syn={es:.4f} o0={eo:.4f} | raw real={rr:.4f} syn={rs:.4f} o0={ro:.4f}", flush=True)
                sc_ema = er + 0.35 * es + 0.35 * eo
                sc_raw = rr + 0.35 * rs + 0.35 * ro
                use_ema = sc_ema >= sc_raw
                cur = max(sc_ema, sc_raw)
                if cur >= best_score:
                    best_score = cur
                    src_net = ema if use_ema else net
                    src_W = ema_W if use_ema else head_W
                    src_b = ema_b if use_ema else head_b
                    torch.save({"net": src_net.state_dict(), "W": src_W.detach().cpu(), "b": src_b.detach().cpu()}, os.path.join(out_dir, "qat.pt"))
                    print(f"  -> saved best checkpoint ({'ema' if use_ema else 'raw'}, score={best_score:.4f})", flush=True)

    ckpt = torch.load(os.path.join(out_dir, "qat.pt"), map_location=dev)
    net.load_state_dict(ckpt["net"])
    net.eval()
    print(f"Preserving frozen teacher head + gate (tau={tau:.4f})", flush=True)

    # Write QAT-trained FP32 weights back into pre_onnx in-place (preserving original g4_clean gate)
    updated_pre = os.path.join(out_dir, "_updated_pre.onnx")
    _write_updated_pre_onnx(pre_onnx, net, updated_pre)

    # Save exact teacher head + chars BEFORE testing candidates with LineReader
    shutil.copy2(os.path.join(teacher_dir, "line_head.npz"), os.path.join(out_dir, "line_head.npz"))
    open(os.path.join(out_dir, "chars.txt"), "w", encoding="utf-8").write(chars)

    class CalReader(CalibrationDataReader):
        def __init__(self, items):
            self.items = iter(items)

        def get_next(self):
            return next(self.items, None)

    out_onnx = os.path.join(out_dir, "line_body.onnx")
    cand_0 = os.path.join(out_dir, "_cand_0.onnx")
    cand_a = os.path.join(out_dir, "_cand_a.onnx")
    cand_b = os.path.join(out_dir, "_cand_b.onnx")

    # Candidate 0: Step-0 PTQ MinMax on untouched pre_onnx (anchor baseline)
    quantize_static(
        pre_onnx,
        cand_0,
        CalReader(cal_strips),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "Relu"],
        nodes_to_exclude=nodes_to_exclude,
        calibrate_method=CalibrationMethod.MinMax,
    )
    _attach_meta(cand_0, tau)

    # Candidate A: Exact QAT-learned observer ranges via QDQQuantizer (empty nodes_to_quantize + all_t)
    have_a = False
    try:
        mp_u = onnx.load(updated_pre)
        all_t = {mp_u.graph.input[0].name} | {o for n in mp_u.graph.node for o in n.output if o}
        range_map = {k: TensorData(lowest=np.float32(0.0), highest=np.float32(10.0)) for k in all_t}
        for k, (lo, hi) in net.get_act_ranges().items():
            range_map[k] = TensorData(lowest=np.float32(lo), highest=np.float32(hi))
        tdata = TensorsData(CalibrationMethod.MinMax, range_map)
        quantizer = QDQQuantizer(
            mp_u,
            per_channel=True,
            reduce_range=False,
            weight_qType=QuantType.QInt8,
            activation_qType=QuantType.QUInt8,
            tensors_range=tdata,
            nodes_to_quantize=[],
            nodes_to_exclude=nodes_to_exclude,
            op_types_to_quantize=["Conv", "Relu"],
            extra_options={},
        )
        quantizer.quantize_model()
        quantizer.model.save_model_to_file(cand_a)
        _attach_meta(cand_a, tau)
        have_a = True
    except Exception as exc:
        print(f"Candidate A (QDQQuantizer) skipped: {exc}", flush=True)

    # Candidate B: ORT quantize_static MinMax on updated_pre using 32 dense concatenated strips
    quantize_static(
        updated_pre,
        cand_b,
        CalReader(cal_strips),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "Relu"],
        nodes_to_exclude=nodes_to_exclude,
        calibrate_method=CalibrationMethod.MinMax,
    )
    _attach_meta(cand_b, tau)

    # Compare real + synthetic teacher agreement in ORT CPU across all candidates
    r_tea = LineReader(teacher_body, threads=4)
    val_cs = [a for a, _ in val_r]
    syn_cs = [a for a, _ in val_s]
    tt_r, _ = r_tea(val_cs)
    tt_s, _ = r_tea(syn_cs)

    best_cand, best_sc, best_agree, best_syn_ag, best_frac = None, -1.0, -1.0, -1.0, 1.0
    cands = [("0_ptq_minmax", cand_0)] + ([("A_qat_exact", cand_a)] if have_a else []) + [("B_qat_minmax", cand_b)]
    for tag, p_cand in cands:
        shutil.copy2(p_cand, out_onnx)
        rq = LineReader(out_onnx, threads=4)
        tq_r, _ = rq(val_cs)
        tq_s, _ = rq(syn_cs)
        ag_r = float(np.mean([a == b for a, b in zip(tt_r, tq_r)]))
        ag_s = float(np.mean([a == b for a, b in zip(tt_s, tq_s)]))
        sc = ag_r + 0.25 * ag_s
        print(f"  Export {tag:14s}: real_agree={ag_r:.4f} syn_agree={ag_s:.4f} head_frac={rq.frac:.3f} size={os.path.getsize(out_onnx)/1048576:.2f}MB", flush=True)
        if sc > best_sc:
            best_sc, best_agree, best_syn_ag, best_frac, best_cand = sc, ag_r, ag_s, rq.frac, tag
            best_bytes = open(out_onnx, "rb").read()

    open(out_onnx, "wb").write(best_bytes)
    for tmp in (pre_onnx, updated_pre, cand_0, cand_a, cand_b, stale_pt):
        if os.path.exists(tmp):
            os.remove(tmp)

    sz_mb = os.path.getsize(out_onnx) / (1024 * 1024)
    print(f"QAT_DONE winner={best_cand} out={out_onnx} ({sz_mb:.2f} MB) teacher_agree={best_agree:.4f} syn_agree={best_syn_ag:.4f} head_frac={best_frac:.3f}", flush=True)
    return out_onnx


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("prep_pkl")
    ap.add_argument("out_dir")
    ap.add_argument("--teacher", default="models/g4_clean")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--replay", type=int, default=2)
    ap.add_argument("--freeze-frac", type=float, default=0.70)
    args = ap.parse_args()
    train_qat(args.data_root, args.prep_pkl, args.out_dir, args.teacher, args.steps, args.batch, args.lr, args.workers, args.replay, args.freeze_frac)
