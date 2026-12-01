"""軽い読み手(生徒)を、今の読み手(先生。g3f と g1)から蒸留で学習する(GPU)。 usage: python distill_train.py DATA_DIR OUT_DIR [STEPS=60000] [BATCH=192]
  先生と生徒に同じ行の画像を見せ、生徒の各コマの特徴と字種の確率が、先生のものに近づくように学習する。正解の文字列は使わない(先生の出力がそのまま手本)。
  最後の層(約 3,600 字種の判定)は先生のものを固定して使うので、生徒は「最後の層の手前の特徴」をまねる。自信の出方も先生に近くなる(要確認・振り分けのしきい値をそのまま使える)。
  行の画像は 3 通り: (1) 合成の行(ocrsynth.line_sample_v3) (2) 公開の実ページを d4 で検出して切り抜いた行 (3) 合成ページを d4 で検出して切り抜いた行(罫線や隣の行の写り込みがある)。検証データは使わない。
  採点と書き出しには、重みの移動平均(学習の終盤に安定する)と、その時点の重みの両方を試し、先生との一致が高い方を使う。途中の重みは OUT_DIR/<名前>.pt(平均)と <名前>.raw.pt に保存する。LOAD=1 を付けるとそれを読み込んで始める(STEPS=0 なら、採点と書き出しだけ行う)。
  環境変数 STUDENTS で、同時に学習する生徒を選ぶ(「先生:形」の並び。形は distill_net.SHAPES)。同じ行の画像を使い回すので、まとめて学習する方が速い。
  学習の後、門番(そのコマに字がありそうか)を生徒ごとに合わせ直し、OUT_DIR/<先生>_lite_<形>/line_body.onnx を書き出す(models/ に置けば、今の読み手の代わりに OcrPlus に渡せる)。"""
import copy, os, pickle, sys, time
os.environ["AFFINITY"] = "0"
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
cv2.setNumThreads(1)   # 行を作る子プロセスを分ける前に、OpenCV を 1 スレッドにしておく(分けた後に固まるのを防ぐ)
import ocrsynth as S
import distill_net as D
from ocr_pipe import crop as pipe_crop
data, out = sys.argv[1:3]; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 60000; BS = int(sys.argv[4]) if len(sys.argv) > 4 else 192; os.makedirs(out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
S.set_charset("v3"); S.load_charset("models/g3f/chars.txt")
TEACH = {"g3f": "models/g3f_sp/line_body.onnx", "g1": "models/g1_sp/line_body.onnx"}; STUDENTS = [s.split(":") for s in os.environ.get("STUDENTS", "g3f:a,g3f:b,g3f:c,g1:a,g1:b,g1:c").split(",")]
BOX = pickle.load(open(f"{data}/boxes.pkl", "rb")) if os.path.exists(f"{data}/boxes.pkl") else {}; KEYS = sorted(BOX); VAL = [k for i, k in enumerate(KEYS) if i % 25 == 0]; TR_REAL = [k for i, k in enumerate(KEYS) if i % 25 != 0 and not k.startswith("synth")]; TR_SYN = [k for i, k in enumerate(KEYS) if i % 25 != 0 and k.startswith("synth")]
TR_REAL = TR_REAL + [k for k in TR_REAL if k.startswith(("u_pol", "u_invjp"))] * 2   # 日本語の実ページは 3 倍の出やすさにする(公開の実ページは英語が多いため)
P_REAL, P_PAGE = (0.35 if TR_REAL else 0.0), (0.2 if TR_SYN else 0.0); MAXW = 768


def page_lines(rng, key, n=24, aug=True):
    """ページ 1 枚から、d4 の箱で行をいくつか切り抜く(本番と同じ切り抜き方)。箱を少し揺らし、一部はスキャン風に劣化させる。"""
    g = cv2.imread(f"{data}/{key}", cv2.IMREAD_GRAYSCALE); Q = BOX[key]; outp = []
    for k in (rng.choice(len(Q), min(n, len(Q)), replace=False) if aug else range(min(n, len(Q)))):
        q = Q[k].copy(); h = np.linalg.norm(q[3] - q[0])
        if aug and rng.random() < 0.6: q = q + rng.normal(0, 0.025, (4, 2)).astype(np.float32) * h
        a = pipe_crop(g, q)
        if a is None or a.shape[1] > MAXW: continue
        if aug and rng.random() < 0.3: a = S.degrade(rng, a, 0.5)
        if aug and rng.random() < 0.02: a = np.ascontiguousarray(a[::-1, ::-1])   # 上下逆のまま読み手に渡る行も少し見せる
        outp.append(a)
    return outp


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed, bs): self.seed, self.bs = seed, bs
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); cv2.setNumThreads(1); buf = {0: [], 1: []}; bk = {}
        while True:
            r = rng.random()
            if r < P_REAL + P_PAGE:
                j = int(r < P_PAGE); keys = TR_SYN if j else TR_REAL
                while not buf[j]: buf[j] = page_lines(rng, keys[int(rng.integers(len(keys)))])
                a = buf[j].pop()
            else: a = S.line_sample_v3(rng, max_w=MAXW if rng.random() < 0.15 else 640)[0]
            k = (a.shape[1] + 31) // 32; bk.setdefault(k, []).append(a)
            if len(bk[k]) >= min(512, max(24, self.bs * 10 // k)): yield collate(bk.pop(k))


def collate(b):
    w = (max(a.shape[1] for a in b) + 15) // 16 * 16; x = torch.ones(len(b), 1, 32, w)
    for i, a in enumerate(b): x[i, 0, :, :a.shape[1]] = torch.from_numpy(a.astype(np.float32) / 255.0)
    return x, torch.tensor([a.shape[1] for a in b])


def valid(ws, W, T):
    """各行で、字が写っている範囲のコマ(本番の LineReader と同じ数え方)→ [B, T] の真偽"""
    n = torch.clamp((ws * T + W - 1) // W + 1, max=T); return torch.arange(T, device=ws.device)[None] < n[:, None]


def greedy(idx, m):
    """コマごとの字種の番号 [B, T] → 行ごとの番号の並び(同じ字種が続くコマは 1 つにまとめ、空白を除く)"""
    outp = []
    for r, k in zip(idx.cpu().numpy(), m.cpu().numpy()): r = r[k]; f = r > 0; f[1:] &= r[1:] != r[:-1]; outp.append(tuple(r[f].tolist()))
    return outp


class Pair:
    """生徒 1 つぶんの学習の状態"""
    def __init__(self, tname, shape):
        self.t, self.shape, self.name = tname, shape, f"{tname}_lite_{shape}"; self.net = D.LiteNet(**D.SHAPES[tname][shape]).to(dev).to(memory_format=torch.channels_last); self.ema = copy.deepcopy(self.net).eval()
        dec = [p for n, p in self.net.named_parameters() if p.dim() > 1 and not n.startswith("gate")]; nod = [p for n, p in self.net.named_parameters() if p.dim() <= 1 and not n.startswith("gate")]
        self.opt = torch.optim.AdamW([{"params": dec, "weight_decay": 1e-4}, {"params": nod, "weight_decay": 0.0}, {"params": list(self.net.gate.parameters()), "weight_decay": 0.0}], LR); self.sched = torch.optim.lr_scheduler.OneCycleLR(self.opt, LR, total_steps=max(STEPS, 2), pct_start=0.04, final_div_factor=200); self.log = [0.0, 0.0, 0.0]
        if os.environ.get("LOAD") == "1" and os.path.exists(f"{out}/{self.name}.pt"): sd = torch.load(f"{out}/{self.name}.pt", map_location=dev); self.net.load_state_dict(sd); self.ema.load_state_dict(sd); print(self.name, "途中の重みを読み込んだ")

    def step(self, x, fT, pT, sel, m, nbT, head):
        with torch.autocast(dev, enabled=dev == "cuda"): fS, zb = self.net(x)
        fS = fS.float(); lgS = head(fS.transpose(1, 2)[sel]); kl = F.kl_div(F.log_softmax(lgS, -1), pT[sel], reduction="none").sum(-1).mean()
        mse = ((fS - fT) ** 2).mean(1)[m].mean() / (fT ** 2).mean(1)[m].mean(); gl = F.binary_cross_entropy_with_logits(zb.float()[m], nbT[m], pos_weight=torch.tensor(8.0, device=dev))
        loss = kl + MSE_W * mse + 0.2 * gl; self.opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 5.0); self.opt.step(); self.sched.step()
        with torch.no_grad():
            for a, b in zip(self.ema.parameters(), self.net.parameters()): a.lerp_(b, 1 - EMA)
            for a, b in zip(self.ema.buffers(), self.net.buffers()): a.copy_(b)
        self.log[0] += kl.item(); self.log[1] += mse.item(); self.log[2] += 1


LR = float(os.environ.get("LR", 1.5e-3)); EMA = float(os.environ.get("EMA", 0.999)); MSE_W = float(os.environ.get("MSE_W", 1.0)); BLANK_KEEP = 0.15
if __name__ == "__main__":
    torch.backends.cudnn.benchmark = os.environ.get("CUDNN_BENCH") == "1"; T_ = {k: D.Teacher(v).to(dev).eval() for k, v in TEACH.items() if any(s[0] == k for s in STUDENTS)}; pairs = [Pair(*s) for s in STUDENTS]
    for p in pairs: print(p.name, "重み %.2fM" % (sum(v.numel() for v in p.net.parameters()) / 1e6))
    print("ページ: 実", len(TR_REAL), "合成", len(TR_SYN), "取り置き", len(VAL), "| STEPS", STEPS, "BS", BS, dev, flush=True)
    rng = np.random.default_rng(5); va = {"実ページの行": [], "合成ページの行": [], "合成の行": []}
    for k in VAL: va["合成ページの行" if k.startswith("synth") else "実ページの行"] += page_lines(rng, k, 16, aug=False)
    va = {k: v[:3000] for k, v in va.items()}; gt = [S.line_sample_v3(rng) for _ in range(1500)]; va["合成の行"] = [a for a, _ in gt]; gts = [l for _, l in gt]

    @torch.no_grad()
    def teach(tn, x, ws):
        with torch.autocast(dev, enabled=dev == "cuda"): fT = T_[tn].body(x)[0]
        fT = fT.float(); lg = T_[tn].logits(fT); m = valid(ws, x.shape[3], fT.shape[2]); return fT, lg, m

    @torch.no_grad()
    def evaluate(step):
        for name, cs in va.items():
            if not cs: continue
            o = np.argsort([c.shape[1] for c in cs], kind="stable"); res = {p.name: [] for p in pairs}; raw = {p.name: [] for p in pairs}; rt = {k: [] for k in T_}; cd = {p.name: [] for p in pairs}
            for s in range(0, len(o), 128):
                x, ws = collate([cs[i] for i in o[s:s + 128]]); x, ws = x.to(dev).to(memory_format=torch.channels_last), ws.to(dev); tt = {}
                for tn in T_: fT, lg, m = teach(tn, x, ws); pr, idx = lg.softmax(-1).max(-1); tt[tn] = (pr, idx, m); rt[tn] += greedy(idx, m)
                for p in pairs:
                    fS = p.ema(x)[0].float(); prS, idS = T_[p.t].logits(fS).softmax(-1).max(-1); pr, idx, m = tt[p.t]; res[p.name] += greedy(idS, m); nb = m & (idx > 0); cd[p.name].append(float((prS[nb] - pr[nb]).abs().mean()) if nb.any() else 0.0)
                    p.net.eval(); raw[p.name] += greedy(T_[p.t].logits(p.net(x)[0].float()).argmax(-1), m); p.net.train()   # 平均していない、その時点の重みでも読む
            inv = np.argsort(o); msg = f"  [{name} {len(cs)}]"
            for p in pairs:
                a = [res[p.name][i] for i in inv]; b = [rt[p.t][i] for i in inv]; r_ = float(np.mean([raw[p.name][i] == v for i, v in zip(inv, b)])); e_ = float(np.mean([u == v for u, v in zip(a, b)])); msg += f" {p.name}: 先生と同じ読み {e_:.4f}(平均しない重みでは {r_:.4f}。自信の差 {np.mean(cd[p.name]):.3f})"
                if name == "実ページの行" or not va["実ページの行"]: p.score = (e_, r_)
                if name == "合成の行":
                    ch = open(f"models/{p.t}/chars.txt", encoding="utf-8").read().rstrip("\n"); S.load_charset(f"models/{p.t}/chars.txt"); lab = [S.to_label(l) for l in gts]; S.load_charset("models/g3f/chars.txt")
                    msg += f" 正解と一致 生徒 {np.mean([''.join(ch[c - 1] for c in u) == l for u, l in zip(a, lab)]):.4f} / 先生 {np.mean([''.join(ch[c - 1] for c in v) == l for v, l in zip(b, lab)]):.4f}"
            print(msg, flush=True)

    dl = torch.utils.data.DataLoader(Stream(1, BS), batch_size=None, num_workers=int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) - 2))), prefetch_factor=6, persistent_workers=True); it = iter(dl); t0 = time.time(); gen = torch.Generator(device=dev).manual_seed(0); nl = 0
    EV = int(os.environ.get("EVAL_EVERY", 5000))
    REPLAY = int(os.environ.get("REPLAY", 2)); pool = []; rngp = np.random.default_rng(9)
    if STEPS == 0: evaluate(0)   # LOAD=1 で STEPS=0 なら、保存済みの重みを採点して書き出すだけ
    for step in range(1, STEPS + 1):
        if step % REPLAY == 1 or REPLAY == 1 or not pool: x, ws = next(it); pool.append((x, ws)); pool[:] = pool[-64:]   # 行を作る CPU が GPU に追いつかないので、作った束は REPLAY 回ずつ使う(2 回目以降は、直近 64 束から無作為に選ぶ)
        else: x, ws = pool[int(rngp.integers(len(pool)))]
        x, ws = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last), ws.to(dev); nl += len(ws)
        for tn in T_:
            fT, lg, m = teach(tn, x, ws); pT = lg.softmax(-1); nbT = (lg.argmax(-1) > 0).float(); sel = m & ((pT[..., 0] < 0.999) | (torch.rand(m.shape, device=dev, generator=gen) < BLANK_KEEP))   # 字種の確率を合わせるのは、空白でなさそうなコマ全部と、空白のコマの一部
            for p in pairs:
                if p.t == tn: p.step(x, fT, pT, sel, m, nbT, T_[tn].head)
        if step % 200 == 0:
            print(f"{step} " + " | ".join(f"{p.name} kl {p.log[0] / p.log[2]:.4f} mse {p.log[1] / p.log[2]:.4f}" for p in pairs) + f" | {nl / (time.time() - t0):.0f} 行/秒 {time.time() - t0:.0f} 秒", flush=True)
            for p in pairs: p.log = [0.0, 0.0, 0.0]
        if step % EV == 0 or step == STEPS:
            evaluate(step)
            for p in pairs: torch.save(p.ema.state_dict(), f"{out}/{p.name}.pt"); torch.save(p.net.state_dict(), f"{out}/{p.name}.raw.pt")
    # 門番を生徒ごとに合わせ直す(生徒自身が「空白でない」としたコマを通すように)。しきい値は、別に取った行で「空白でないコマの 99.99% を通す値」から 0.5 の余裕を取る
    for p in pairs:
        e_, r_ = getattr(p, "score", (1.0, 0.0)); net = p.ema if e_ >= r_ else p.net.eval(); print(p.name, "書き出す重み:", "平均した重み" if e_ >= r_ else "平均しない重み", f"(先生と同じ読み {max(e_, r_):.4f})"); X = []; Y = []   # 取り置きの実ページの行で、先生との一致が高い方を書き出す
        with torch.no_grad():
            for _ in range(int(os.environ.get("GATE_BATCHES", 500))):
                x, ws = next(it); x, ws = x.to(dev).to(memory_format=torch.channels_last), ws.to(dev); f = net.feat(x).float(); m = valid(ws, x.shape[3], f.shape[2]); nb = T_[p.t].logits(f).argmax(-1) > 0; X.append(f.transpose(1, 2)[m].half().cpu()); Y.append(nb[m].cpu())
        X = torch.cat(X); Y = torch.cat(Y).float(); nva = len(X) // 5; Xv, Yv, Xt, Yt = X[:nva].float().to(dev), Y[:nva], X[nva:].to(dev), Y[nva:].to(dev); gate = net.gate; opt = torch.optim.AdamW(gate.parameters(), 2e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=4000)
        for _ in range(4000):
            idx = torch.randint(0, len(Xt), (8192,), device=dev); l = F.binary_cross_entropy_with_logits(gate(Xt[idx].float().T[None])[0, 0], Yt[idx], pos_weight=torch.tensor(8.0, device=dev)); opt.zero_grad(); l.backward(); opt.step(); sched.step()
        with torch.no_grad(): zv = gate(Xv.T[None])[0, 0].cpu().numpy()
        yv = Yv.numpy() > 0; tau = float(np.quantile(zv[yv], 0.0001)) - 0.5 if yv.any() else 0.0; print(f"{p.name} 門番: しきい値 {tau:.2f}、通すコマの割合 {(zv > tau).mean():.3f}、通し損ねる空白でないコマ {((zv <= tau) & yv).sum()} / {yv.sum()}", flush=True)
        os.makedirs(f"{out}/{p.name}", exist_ok=True); torch.save(net.state_dict(), f"{out}/{p.name}.pt"); D.export_body(copy.deepcopy(net).cpu().float(), f"{out}/{p.name}/line_body.onnx", {"tau": tau, "head": f"../{p.t}_sp/line_head.npz", "teacher": p.t, "shape": str(D.SHAPES[p.t][p.shape])})
        open(f"{out}/{p.name}/chars.txt", "w", encoding="utf-8").write(open(f"models/{p.t}/chars.txt", encoding="utf-8").read())
    print("終了", round(time.time() - t0), "秒")
