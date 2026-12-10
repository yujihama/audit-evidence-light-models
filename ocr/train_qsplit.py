"""クエリを分けるモデル(qsplit)を学習する。自由な文を 1 字ずつ見て、「照合に使う語」の始まり・続き・それ以外 と、語の種類(id / date / amt / name / doc)を当てる。
  作り: 字の埋め込み + 字の種類の埋め込み → 広がりのある 1 次元の畳み込み 6 層 → 字ごとに 11 通り。学習データは qsynth.py の合成(検証データなし)。ONNX に書き出す。
usage: python train_qsplit.py OUT_DIR [STEPS=12000] [--init EXISTING_QSPLIT.onnx]"""
import os, sys, time, unicodedata
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import qsynth as Q
NB = 8192; NCLS = 1 + 2 * len(Q.TYPES); MAXLEN = 256


def kind(c):
    if c.isdigit(): return 1
    if c.isascii() and c.isalpha(): return 2
    o = ord(c)
    if 0x3040 <= o <= 0x309F: return 3
    if 0x30A0 <= o <= 0x30FF: return 4
    if 0x4E00 <= o <= 0x9FFF: return 5
    if c.isspace(): return 6
    return 7


def encode(text):
    """→ (字の番号 [n], 字の種類 [n])。全角・半角などは NFKC でそろえる(字数が変わらないよう 1 字ずつ)。"""
    cs = [(unicodedata.normalize("NFKC", c) or c)[:1] for c in text]; return np.array([(ord(c) * 2654435761) % (NB - 1) + 1 for c in cs], np.int64), np.array([kind(c) for c in cs], np.int64)


def labels(n, spans):
    y = np.zeros(n, np.int64)
    for a, b, t in spans: k = Q.TYPES.index(t); y[a] = 1 + 2 * k; y[a + 1:b] = 2 + 2 * k
    return y


class Net(nn.Module):
    def __init__(self, d=160, use_bn=True):
        super().__init__(); self.e1 = nn.Embedding(NB, 96, padding_idx=0); self.e2 = nn.Embedding(8, 16, padding_idx=0); self.inp = nn.Conv1d(112, d, 1)
        if use_bn:
            self.cv = nn.ModuleList([nn.Sequential(nn.Conv1d(d, d, 5, padding=2 * r, dilation=r), nn.BatchNorm1d(d), nn.ReLU(inplace=True)) for r in (1, 2, 4, 8, 2, 1)])
        else:
            self.cv = nn.ModuleList([nn.Sequential(nn.Conv1d(d, d, 5, padding=2 * r, dilation=r), nn.ReLU(inplace=True)) for r in (1, 2, 4, 8, 2, 1)])
        self.out = nn.Conv1d(d, NCLS, 1)

    def forward(self, ch, kd):   # [B, T] ×2 → [B, T, NCLS]
        h = self.inp(torch.cat([self.e1(ch), self.e2(kd)], 2).transpose(1, 2))
        for c in self.cv: h = h + c(h)
        return self.out(h).transpose(1, 2)


def load_from_onnx(onnx_path, d=160):
    """既存 ONNX(BatchNorm 畳み込み統合済み)から重みを復元し、既存の漢字ハッシュ埋め込み知識を保ったまま短時間継続学習できるようにする。"""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(onnx_path)
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    net = Net(d=d, use_bn=False)
    with torch.no_grad():
        net.e1.weight.copy_(torch.from_numpy(inits["e1.weight"]))
        net.e2.weight.copy_(torch.from_numpy(inits["e2.weight"]))
        net.inp.weight.copy_(torch.from_numpy(inits["inp.weight"]))
        net.inp.bias.copy_(torch.from_numpy(inits["inp.bias"]))
        net.out.weight.copy_(torch.from_numpy(inits["out.weight"]))
        net.out.bias.copy_(torch.from_numpy(inits["out.bias"]))
        conv_ws = [n.input[1] for n in m.graph.node if n.op_type == "Conv" and n.input[1] not in ("inp.weight", "out.weight")]
        conv_bs = [n.input[2] for n in m.graph.node if n.op_type == "Conv" and n.input[1] not in ("inp.weight", "out.weight")]
        for k, (wn, bn) in enumerate(zip(conv_ws, conv_bs)):
            net.cv[k][0].weight.copy_(torch.from_numpy(inits[wn]))
            net.cv[k][0].bias.copy_(torch.from_numpy(inits[bn]))
    return net


def batch(rng, bs):
    S_ = [Q.sample(rng) for _ in range(bs)]; T = min(max(len(t) for t, _ in S_), MAXLEN); ch = np.zeros((bs, T), np.int64); kd = np.zeros((bs, T), np.int64); y = np.full((bs, T), -100, np.int64)
    for i, (t, sp) in enumerate(S_): a, b = encode(t[:T]); n = len(a); ch[i, :n] = a; kd[i, :n] = b; y[i, :n] = labels(len(t), sp)[:n]
    return torch.from_numpy(ch), torch.from_numpy(kd), torch.from_numpy(y), S_


def decode(y):
    """字ごとの番号 → [(開始, 終了, 種類)]。続きの印だけが現れたときは、そこを始まりとみなす。"""
    out = []; cur = None
    for i, v in enumerate(list(y) + [0]):
        k = (v - 1) // 2 if v > 0 else -1; beg = v > 0 and v % 2 == 1
        if cur is not None and (k != cur[1] or beg): out.append((cur[0], i, Q.TYPES[cur[1]])); cur = None
        if k >= 0 and cur is None: cur = (i, k)
    return out


if __name__ == "__main__":
    args = list(sys.argv[1:])
    init_onnx = None
    if "--init" in args:
        k_i = args.index("--init"); args.pop(k_i); init_onnx = args.pop(k_i)
    out = args[0]
    steps = int(args[1]) if len(args) > 1 else (900 if init_onnx else 12000)
    os.makedirs(out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = (load_from_onnx(init_onnx) if init_onnx else Net()).to(dev)
    print("params", sum(p.numel() for p in net.parameters()), "init", init_onnx, flush=True)
    lr = 8e-4 if init_onnx else 2e-3
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.08)
    rng = np.random.default_rng(1); vr = np.random.default_rng(999); val = [batch(vr, 256) for _ in range(4)]; t0 = time.time(); tl = 0.0; n_acc = 0
    for step in range(1, steps + 1):
        ch, kd, y, _ = batch(rng, 96); lg = net(ch.to(dev), kd.to(dev)); loss = F.cross_entropy(lg.reshape(-1, NCLS), y.to(dev).reshape(-1), ignore_index=-100, label_smoothing=0.02); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step(); tl += loss.item(); n_acc += 1
        if step % max(1, min(1000, steps // 4)) == 0 or step == steps:
            net.eval(); tp = fp = fn = 0; ok = 0; nq = 0
            with torch.no_grad():
                for ch, kd, y, S_ in val:
                    p = net(ch.to(dev), kd.to(dev)).argmax(2).cpu().numpy()
                    for i, (t, sp) in enumerate(S_): g = {s for s in sp if s[1] <= MAXLEN}; d = set(decode(p[i, :min(len(t), MAXLEN)])); tp += len(g & d); fp += len(d - g); fn += len(g - d); ok += g == d; nq += 1
            net.train(); print(f"step {step} loss {tl / max(n_acc, 1):.4f} | 取り置き: 語の適合率 {tp / max(tp + fp, 1):.4f} 再現率 {tp / max(tp + fn, 1):.4f} 文まるごと正解 {ok / nq:.4f} | {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0; n_acc = 0
    net.eval().cpu(); torch.save(net.state_dict(), f"{out}/qsplit.pt")
    tmp_onnx = f"{out}/qsplit.onnx.tmp"
    torch.onnx.export(net, (torch.ones(1, 32, dtype=torch.long), torch.ones(1, 32, dtype=torch.long)), tmp_onnx, input_names=["ch", "kd"], output_names=["logits"], dynamic_axes={"ch": {0: "b", 1: "t"}, "kd": {0: "b", 1: "t"}, "logits": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
    os.replace(tmp_onnx, f"{out}/qsplit.onnx")
    if os.path.exists(f"{out}/qsplit.pt"):
        os.remove(f"{out}/qsplit.pt")
    print("QSPLIT DONE", flush=True)
