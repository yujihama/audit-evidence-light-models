"""行検出の作り直し(GPU)。 usage: python train_det2.py DATA_DIR OUT_DIR [STEPS=15000] [BATCH=16] [WIDTH=1.0]
  ねらい: general の 2 回目の検出(2 倍の大きさでもう 1 度探す。1 スレッドの計算の約 4 割)を無くす。今の d4 が 2 回かけて見つける枠を、1 回で出せるようにする。
  学習データ(半々。環境変数 REAL = 実ページの割合):
    実ページ: 公開の実ページ(DATA_DIR/u_*。distill_prep.py)に、今の検出を 2 回かけてまとめた枠(det_teach.py の boxes2.pkl)を手本として付けたもの
    合成ページ: detsynth2.py(今までの合成に、縦組みの段と、小さい字のページを足したもの。正確な正解つき)
  WIDTH=1.0 のときは今の d4(models/d4/det.onnx)の重みから始める(INIT=0 で一から)。それ以外の幅は一から学習する。
  出力 = OUT_DIR/det.onnx(入力の縦横は可変、32 の倍数。d4 と同じ使い方)。検証データは使わない。"""
import os, pickle, sys, time
os.environ["AFFINITY"] = "0"
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
cv2.setNumThreads(1)   # データを作る子プロセスを分ける前に OpenCV がスレッドを立てると、子プロセスが止まることがある
import ocrsynth as S, detsynth as D, detsynth2 as D2
from detnet import DetNet, Export, boxes_from_map
from train_det import iou_match, evaluate
data, out = sys.argv[1:3]; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 15000; BS = int(sys.argv[4]) if len(sys.argv) > 4 else 16; WIDTH = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0; SZ = 640; REAL = float(os.environ.get("REAL", 0.5)); INIT = WIDTH == 1.0 and os.environ.get("INIT", "1") == "1"
def unpad(Q, px=0.2, py=0.08):
    """行検出が出す枠(読み取り用の余白つき。ocr_pipe.LineDet: 長さに 2 × px × 高さ、高さに 2 × py の割合を足している)から余白を取り、頂点を「長い辺が行の向き」の順に並べ直す。
    正解の地図(detsynth.rasterize)は、余白なしの枠(インクの外接四角形)と、q0 → q1 が行の向き、を前提にしている。余白つきのまま手本にすると、覚えた高さと長さが毎回ふくらむ(d5a の失敗の原因)。
    地図から枠を取り出す側(boxes_from_map)は、升目を画素に戻すときに中心が +1 画素、長さが +2 画素になる。手本はその出力なので、その分も引く(dchk/rt.py の往復で確認: 中心のずれ 0.2 画素以内、長さ・高さの差 0)。"""
    if len(Q) == 0: return Q.astype(np.float32).reshape(0, 4, 2)
    Q = Q.astype(np.float64); c = Q.mean(1) - 1.0; e1 = (Q[:, 1] - Q[:, 0] + Q[:, 2] - Q[:, 3]) / 2; e2 = (Q[:, 3] - Q[:, 0] + Q[:, 2] - Q[:, 1]) / 2; sw = np.linalg.norm(e2, axis=1) > np.linalg.norm(e1, axis=1); e1[sw], e2[sw] = e2[sw], -e1[sw]
    L = np.maximum(np.linalg.norm(e1, axis=1), 1e-6); H = np.maximum(np.linalg.norm(e2, axis=1), 1e-6); u = e1 / L[:, None]; v = e2 / H[:, None]; H2 = H / (1 + 2 * py); L2 = np.maximum(L - 2 * px * H2 - 2.0, 1.0); a = (L2 / 2)[:, None] * u; b = (H2 / 2)[:, None] * v
    return np.stack([c - a - b, c + a - b, c + a + b, c - a + b], 1).astype(np.float32)


TEACH = {k: unpad(v) for k, v in pickle.load(open(f"{data}/boxes2.pkl", "rb")).items()}; KEYS = sorted(TEACH); VAL_KEYS = [k for i, k in enumerate(KEYS) if i % 40 == 0]; TR_KEYS = [k for i, k in enumerate(KEYS) if i % 40 != 0]


def rasterize_t(Q, I, H, W, s=2):
    """手本の枠(今の検出の出力から余白を取ったもの)から正解の地図を作る。
    今の検出(d4)は、採点しない帯まで核を広げて出すので(実ページで、核の太さ ≒ 字の高さ × 0.7 + 2 画素)、枠の高さは「核の太さ × 1.6」で決まっていて、予測した高さは使われていない。
    核の太さは 2 画素刻みなので、枠の高さは約 3.7 画素刻みになる。これを生徒にまねさせると、核が 1 升太るだけで枠が 3.7 画素高くなり、読みが落ちた(d5b の 3,000 歩。dchk/bias.py)。
    そこで生徒は、枠の高さを「予測した高さ」から取る作りにする(boxes_from_map の本来の決めごと: 高さは核の太さの 1.6〜2.8 倍の間なら予測した高さを使う):
      高さの地図 = 手本の枠の高さ(刻みのない値を覚える)、核の太さ = 高さ × 0.5 − 2 画素(測ると 2 画素太く出る分を引く。1.6〜2.8 倍のまん中に入る)、核の長さ = boxes_from_map の逆、採点しない帯なし。"""
    k = np.zeros((H // s, W // s), np.uint8); ig = np.zeros_like(k); hm = np.zeros(k.shape, np.float32); fx = lambda P: np.round(P / s * 16).astype(np.int32)
    for q in I: cv2.fillPoly(ig, [fx(q)], 1, shift=4)
    ks = []
    for q in Q:
        e1 = (q[1] - q[0] + q[2] - q[3]) / 2; e2 = (q[3] - q[0] + q[2] - q[1]) / 2; L = float(np.linalg.norm(e1)); h = float(np.linalg.norm(e2)); c = q.mean(0)
        if h < 4 or L < 4: cv2.fillPoly(ig, [fx(q)], 1, shift=4); continue
        u = e1 / L; v = e2 / h; T = max(0.5 * h - 2.0, 1.0); a = L - 0.5 * h if L >= 1.25 * h else 0.6 * L; ks.append((np.array([c - a / 2 * u - T / 2 * v, c + a / 2 * u - T / 2 * v, c + a / 2 * u + T / 2 * v, c - a / 2 * u + T / 2 * v], np.float32), h))
    for b, h in ks: cv2.fillPoly(k, [fx(b)], 1, shift=4); cv2.fillPoly(hm, [fx(b)], h / 32.0, shift=4)
    ig[k > 0] = 0; return k, ig, hm


def real_sample(rng, key=None, size=SZ, aug=True):
    """実ページから 1 片を切り出す → (画像, 行の四角形, 採点しない四角形)。大きさは 0.6〜1.5 倍に振る(縮めて 4 画素未満になった行は、正解の地図を作るときに「採点しない」になる)。"""
    key = key or TR_KEYS[int(rng.integers(len(TR_KEYS)))]; g = cv2.imread(f"{data}/{key}", cv2.IMREAD_GRAYSCALE); Q = TEACH[key].copy(); h, w = g.shape
    s = float(np.exp(rng.uniform(np.log(0.6), np.log(1.5)))) if aug else 1.0
    if s != 1.0: g = cv2.resize(g, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); Q = Q * s; h, w = g.shape
    if aug and len(Q) and rng.random() < 0.7: c = Q[int(rng.integers(len(Q)))].mean(0); x0 = int(np.clip(c[0] - rng.uniform(0.1, 0.9) * size, 0, max(0, w - size))); y0 = int(np.clip(c[1] - rng.uniform(0.1, 0.9) * size, 0, max(0, h - size)))
    elif aug: x0 = int(rng.integers(0, max(1, w - size + 1))); y0 = int(rng.integers(0, max(1, h - size + 1)))
    else: x0 = max(0, (w - size) // 2); y0 = max(0, (h - size) // 2)
    a = np.full((size, size), 255, np.uint8); c = g[y0:y0 + size, x0:x0 + size]; a[:c.shape[0], :c.shape[1]] = c
    if len(Q) == 0: return a, np.zeros((0, 4, 2), np.float32), np.zeros((0, 4, 2), np.float32)
    Q = Q - [x0, y0]; lo = Q.min(1); hi = Q.max(1); area = np.maximum((hi - lo).prod(1), 1e-6); inside = (np.clip(np.minimum(hi, [c.shape[1], c.shape[0]]) - np.maximum(lo, 0), 0, None)).prod(1) / area; keep = inside >= 0.92; cut = (inside > 0) & ~keep; I = Q[cut]; Q = Q[keep]
    if aug:
        if rng.random() < 0.4: a = S.degrade(rng, a, 0.6, th=20)
        if rng.random() < 0.02: a = 255 - a
        a, Q, I = D.rot90(rng, a, Q.astype(np.float32), I.astype(np.float32))
    return a, Q.astype(np.float32), I.astype(np.float32)


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed): self.seed = seed
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); cv2.setNumThreads(1)
        while True:
            real = rng.random() < REAL; a, Q, I = real_sample(rng) if real else D2.page_sample(rng, SZ, SZ); k, ig, hm = (rasterize_t if real else D.rasterize)(Q, I, SZ, SZ)
            if not real: hm = -hm   # こちらで描いたページの高さは「インクの高さ」で、手本の枠の高さとは決めごとが違う。高さは採点しない(負の値を印にする)。核だけ使う
            yield torch.from_numpy(a.astype(np.float32) / 255.0)[None], torch.from_numpy(k), torch.from_numpy(ig), torch.from_numpy(hm)


def init_from_onnx(net, path):
    """今の検出(ONNX。畳み込みに正規化が畳み込まれている)の重みを、同じ作りの網に入れる。正規化の層は「何もしない + 定数」にして固定する。→ 元の ONNX との出力の差の最大"""
    import onnx, onnxruntime as ort
    from onnx import numpy_helper as nh
    m = onnx.load(path); W = {i.name: nh.to_array(i) for i in m.graph.initializer}; src = [(W[n.input[1]], W[n.input[2]] if len(n.input) > 2 else None) for n in m.graph.node if n.op_type == "Conv"]; seq = []
    hs = [mod.register_forward_hook(lambda mod, i, o: seq.append(mod)) for mod in net.modules() if isinstance(mod, (nn.Conv2d, nn.BatchNorm2d))]; net.eval()
    with torch.no_grad(): net(torch.zeros(1, 1, 64, 64))
    for h in hs: h.remove()
    convs = [(k, mod) for k, mod in enumerate(seq) if isinstance(mod, nn.Conv2d)]; assert len(convs) == len(src), (len(convs), len(src))
    with torch.no_grad():
        for (k, c), (w, b) in zip(convs, src):
            assert tuple(c.weight.shape) == w.shape, (c.weight.shape, w.shape); c.weight.copy_(torch.from_numpy(w.copy()))
            if c.bias is not None: c.bias.copy_(torch.from_numpy(b.copy()))
            else: bn = seq[k + 1]; assert isinstance(bn, nn.BatchNorm2d); bn.running_mean.zero_(); bn.running_var.fill_(1.0); bn.weight.fill_(float(np.sqrt(1.0 + bn.eps))); bn.bias.copy_(torch.from_numpy(b.copy()))
        x = np.random.default_rng(0).random((1, 1, 320, 448), np.float32); a = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"image": x})[0]; b = Export(net)(torch.from_numpy(x)).numpy()
    return float(np.abs(a - b).max())


def bn_eval(net):
    for mod in net.modules():
        if isinstance(mod, nn.BatchNorm2d): mod.eval()


if __name__ == "__main__":
    os.makedirs(out, exist_ok=True); dev = "cuda"; rng = np.random.default_rng(777); val_s = [D2.page_sample(rng, SZ, SZ) for _ in range(120)]; val_r = [real_sample(rng, k, 960, aug=False) for k in VAL_KEYS[:120]]
    net = DetNet(WIDTH); LR = float(os.environ.get("LR", 5e-4 if INIT else 2e-3))
    if INIT: print("今の d4 の重みから始める。元の ONNX との出力の差の最大 %.2e" % init_from_onnx(net, "models/d4/det.onnx"), flush=True)
    net = net.to(dev).train(); INIT and bn_eval(net)
    print("params", sum(p.numel() for p in net.parameters()), "実ページ 学習", len(TR_KEYS), "確認", len(VAL_KEYS), "実ページの割合", REAL, "STEPS", STEPS, "BS", BS, "LR", LR, flush=True)
    ev = lambda: ("  合成の取り置き: 適合率 %.3f 再現率 %.3f F %.3f" % evaluate(net, val_s, dev)) + (" | 実ページ(2 回かけた手本との一致): 適合率 %.3f 再現率 %.3f F %.3f" % evaluate(net, val_r, dev))
    print("学習の前(拡大なしの 1 回の検出):\n" + ev(), flush=True); INIT and bn_eval(net)
    if os.environ.get("CHECK") == "1":   # 手本の地図と今の検出の出力が、同じ決めごとになっているかの確認(実ページだけで、学習前の損失を見る。高さの差がほぼ 0 なら合っている)
        rng2 = np.random.default_rng(1); hs = []; ds = []
        with torch.no_grad():
            for _ in range(60):
                a, Q, I = real_sample(rng2, aug=False); k, ig, hm = rasterize_t(Q, I, SZ, SZ); o = net(torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].to(dev))[0].float().cpu().numpy(); pos = (k > 0) & (ig == 0)
                if pos.sum() > 50: hs.append(float((o[1][pos] / np.maximum(hm[pos], 1e-6)).mean())); pr = 1 / (1 + np.exp(-o[0])); ds.append(float(pr[pos].mean()))
        print("確認: 手本の核の上での「今の検出が出す高さ ÷ 手本の高さ」の平均 %.3f、核の上での確率の平均 %.3f(%d 片)" % (np.mean(hs), np.mean(ds), len(hs)), flush=True); sys.exit()
    dl = torch.utils.data.DataLoader(Stream(3), batch_size=BS, num_workers=int(os.environ.get("WORKERS", 8)), persistent_workers=True, prefetch_factor=4, multiprocessing_context="spawn")   # 子プロセスは新しく起こす(親が GPU・ONNX を使った後に分けると止まることがあるため)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = np.zeros(3); ST = 0
    if os.environ.get("RESUME") == "1" and os.path.exists(f"{out}/state.pt"):   # 切れたときの再開: RESUME=1 を付けて同じコマンドをもう一度(500 歩ごとに state.pt を書いている)
        sd = torch.load(f"{out}/state.pt", map_location=dev); ST = int(sd["step"]); net.load_state_dict(sd["net"]); opt.load_state_dict(sd["opt"]); sched.load_state_dict(sd["sched"]); scaler.load_state_dict(sd["scaler"]); print("途中から再開:", ST, "歩目の続き", flush=True)
    for step, (x, k, ig, hm) in enumerate(dl, ST + 1):
        x, k, ig, hm = x.to(dev, non_blocking=True), k.to(dev, non_blocking=True).float(), ig.to(dev, non_blocking=True), hm.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16): o = net(x)
        lg = o[:, 0].float(); valid = ig == 0; pos = (k > 0) & valid; neg = (k == 0) & valid; bce = F.binary_cross_entropy_with_logits(lg, k, reduction="none"); npos = int(pos.sum()); nneg = min(int(neg.sum()), 3 * npos + 2000)
        l_b = (bce[pos].sum() + bce[neg].topk(nneg)[0].sum()) / (npos + nneg); pr = lg.sigmoid() * valid; l_d = 1 - (2 * (pr * k).sum() + 1) / (pr.sum() + (k * valid).sum() + 1); hp = pos & (hm > 0); l_h = F.l1_loss(o[:, 1].float()[hp], hm[hp]) if hp.any() else lg.sum() * 0   # 損失は train_det.py と同じ
        loss = l_b + l_d + 2 * l_h
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += [l_b.item(), l_d.item(), l_h.item()]
        if step % 500 == 0 or step == 100: n_ = 500 if step % 500 == 0 else 100; print(f"step {step} bce {tl[0] / n_:.4f} dice {tl[1] / n_:.4f} h {tl[2] / n_:.4f} {(step - ST) / (time.time() - t0):.1f} it/s {time.time() - t0:.0f} 秒(半精度の倍率 {scaler.get_scale():.0f})", flush=True); tl[:] = 0 if step % 500 == 0 else tl
        if step % 500 == 0: torch.save({"step": step, "net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()}, f"{out}/state.tmp"); os.replace(f"{out}/state.tmp", f"{out}/state.pt")
        if step % 3000 == 0 or step == STEPS: print(ev(), flush=True); INIT and bn_eval(net); torch.save(net.state_dict(), f"{out}/det.pt")
        if step >= STEPS: break
    net.eval().cpu(); torch.onnx.export(Export(net), torch.ones(1, 1, 640, 640), f"{out}/det.onnx", input_names=["image"], output_names=["map"], dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h2", 3: "w2"}}, opset_version=17, dynamo=False)
    print("DETDONE", round(time.time() - t0), "秒", flush=True)
