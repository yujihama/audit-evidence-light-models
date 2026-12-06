"""読み手の「文脈つきの追加学習」(GPU)。 usage: python ctx_train.py DATA_DIR OUT_DIR [STEPS=12000] [BATCH=192]
  ねらい: 形が同じ字(一 / ー、口 / ロ、力 / カ など)を、規則(fix_kana・fix_kana2・fix_words)ではなく、読み手が前後の字から見分けられるようにする。
  今の読み手の合成の行は、語や漢字をでたらめに並べた文字列なので、前後の字が手がかりにならなかった。ここでは自然な日本語の文(DATA_DIR/sent.txt。法令の文をもとに手元の LLM が作った、統合報告書の調子の文。law_text.py → law_gen.py → law_filter.py)の一部を行として描き、正解つきで見せる。
  P_HARD(既定 0): HARD_PKL(law_hard.py。同じ文でページを描き、FLUX.2 klein の画像編集で見た目を変えて正解を付けた行。汚さないページの行も入っている)から取る行の割合。
  学習は 2 つを混ぜる:
    (1) 正解つきの行(文の行、今までの合成の行): 正解の文字列に合わせる(CTC)。
    (2) 今の読み手(先生)をまねる(蒸留。distill_train.py と同じ): 正解の無い行(公開の実ページ・合成ページを d4 で切り抜いた行)の全部と、正解つきの行のうち先生が正しく読めた行。
        先生が読み違えた行では先生をまねない。これで、ほかの字の読みと自信の出方は今のまま保ち、読み違えていた所だけを直す。
  P_LOW(既定 0): 正解つきの行のうち、小さい字の粗さにして見せる割合(lowres)。
  生徒は先生と同じ大きさ(p100 = 間引かない)。最後の層は先生のものを固定して使う。STUDENTS で選ぶ(「先生:形」。形 p100 = 先生そのものから、p60+ = models/<先生>_lite_p60 から)。
  切れたときの再開: LOAD=1 を付けて同じコマンドをもう一度(OUT_DIR に SAVE_EVERY=500 歩ごとに重みと state.pt を書いている。その続きから進む)。
  途中の重みを書き出すだけのとき: LOAD=1 python ctx_train.py DATA_DIR OUT_DIR 0(OUT_DIR/<名前>.pt を読み、門番を合わせ直して書き出す)。
  学習の後、門番を合わせ直して OUT_DIR/<先生>_ctx_<形>/line_body.onnx を書き出す。検証データは使わない。"""
import copy, json, os, pickle, sys, time, unicodedata
os.environ["AFFINITY"] = "0"
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
cv2.setNumThreads(1)
import ocrsynth as S
import distill_net as D
from ocr_pipe import crop as pipe_crop, FIXES, word_table
data, out = sys.argv[1:3]; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 12000; BS = int(sys.argv[4]) if len(sys.argv) > 4 else 192; os.makedirs(out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
S.set_charset("v3"); S.load_charset("models/g3f/chars.txt")
TEACH = {"g3f": "models/g3f_sp/line_body.onnx", "h1": "models/h1_sp/line_body.onnx", "g1": "models/g1_sp/line_body.onnx"}; STUDENTS = [s.split(":") for s in os.environ.get("STUDENTS", "g3f:p100,h1:p100,g1:p100,g1:p60+").split(",")]
CH = {k: open(f"models/{k}/chars.txt", encoding="utf-8").read().rstrip("\n") for k in TEACH}; C2I = {k: {c: i + 1 for i, c in enumerate(v)} for k, v in CH.items()}; V3 = {k: "a" in v for k, v in CH.items()}; OT = {k: len(v) for k, v in CH.items()}   # 字種の番号(0 = 空白、最後 = □)。g1 は大文字と小文字を区別しない
BOX = pickle.load(open(f"{data}/boxes.pkl", "rb")) if os.path.exists(f"{data}/boxes.pkl") else {}; KEYS = sorted(BOX); VAL = [k for i, k in enumerate(KEYS) if i % 25 == 0]; TR_REAL = [k for i, k in enumerate(KEYS) if i % 25 != 0 and not k.startswith("synth")]; TR_SYN = [k for i, k in enumerate(KEYS) if i % 25 != 0 and k.startswith("synth")]
TR_REAL = TR_REAL + [k for k in TR_REAL if k.startswith(("u_pol", "u_invjp"))] * 2
CTX = [s for s in open(f"{data}/sent.txt", encoding="utf-8").read().split("\n") if s]; CTX_VAL = CTX[::50]; CTX_TR = [s for i, s in enumerate(CTX) if i % 50]
P_CTX = float(os.environ.get("P_CTX", 0.40)); P_SYN = float(os.environ.get("P_SYN", 0.12)); P_LOW = float(os.environ.get("P_LOW", 0.0)); P_PAGE = 0.18 if TR_SYN else 0.0; MAXW = 768
HARD = [r for r in pickle.load(open(os.environ["HARD_PKL"], "rb")) if r[2].shape[1] <= MAXW] if os.environ.get("HARD_PKL") else []; HARD_TR = [r for r in HARD if r[0] % 10]; HARD_VAL = [r for r in HARD if r[0] % 10 == 0]   # (元ページ番号, 見た目, 行の画像, 正解)。元ページ 10 枚に 1 枚は採点用に取り置く
P_HARD = float(os.environ.get("P_HARD", 0.0)) if HARD_TR else 0.0; P_REAL = (1 - P_CTX - P_SYN - P_PAGE - P_HARD) if TR_REAL else 0.0
_nm = lambda s: unicodedata.normalize("NFKC", s.translate(S.TR)).translate(S.TR)


def ctx_text(rng, pool):
    """本物の文の一部(4〜38 字)。読み手の字種だけで書けるものに限る。"""
    for _ in range(30):
        s = pool[int(rng.integers(len(pool)))]; L = int(rng.integers(4, 39)); i = int(rng.integers(0, max(1, len(s) - L + 1))) if rng.random() < 0.8 else 0; t = s[i:i + L].strip()
        if len(t) >= 2 and all(c in S.KEEPSET or c.isspace() for c in _nm(t)): return t
    return None


P_SWAP = float(os.environ.get("P_SWAP", 0.0)); INIT = os.environ.get("INIT")
_SW = {}; _SWD = {}
for _a, _b in ["一ー", "口ロ", "力カ", "二ニ", "工エ", "夕タ", "卜ト", "八ハ", "べベ", "ぺペ", "へヘ", "O0", "lI"]: _SW[_a] = _b; _SW[_b] = _a   # 今の規則(fix_kana・fix_o0・fix_kana2)が扱っている「形がそっくりな字の組」
for _a, _b in ["パバ", "ピビ", "プブ", "ペベ", "ポボ"]: _SWD[_a] = _b; _SWD[_b] = _a                                                    # fix_words が扱っている組(小さい字では濁点と半濁点が見分けられない)


def swap_text(rng, t, tab):
    """文のなかの「形がそっくりな字」を、相手の字に入れ替えた文を返す(描くのはこちら。正解は元の文のまま)。
    ねらい: 書体によっては タ と 夕、一 と ー、O と 0 が同じ形になる。字の形だけでは決まらない行を見せて、前後の字から正しい字を選ぶことを覚えさせる。
    半分の行は該当する字を全部、残りの半分は 1 字ごとに 5 割で入れ替える。入れ替える字が無ければ None。"""
    k = [i for i, c in enumerate(t) if c in tab]
    if not k: return None
    k = k if rng.random() < 0.5 else [i for i in k if rng.random() < 0.5]
    if not k: return None
    o = list(t)
    for i in k: o[i] = tab[o[i]]
    return "".join(o)


def lowres(rng, a, hi=20):
    """小さい字の行をまねる: 高さ 9〜19 画素に縮めてから、処理本体(ocr_pipe._finish)と同じやり方で高さ 32 に戻す。150dpi のページの 4〜9pt の字にあたる。
    今までの合成の行は、いちばん粗くても高さ 16 画素ぶんだったので、小さい字では形が同じ字(バ / パ など)を前後から見分ける練習になっていなかった。"""
    h2 = int(rng.integers(9, hi)); w2 = max(8, int(round(a.shape[1] * h2 / 32))); return cv2.resize(cv2.resize(a, (w2, h2), interpolation=cv2.INTER_AREA), (a.shape[1], 32), interpolation=cv2.INTER_AREA)


def page_lines(rng, key, n=24, aug=True):
    g = cv2.imread(f"{data}/{key}", cv2.IMREAD_GRAYSCALE); Q = BOX[key]; outp = []
    for k in (rng.choice(len(Q), min(n, len(Q)), replace=False) if aug else range(min(n, len(Q)))):
        q = Q[k].copy(); h = np.linalg.norm(q[3] - q[0])
        if aug and rng.random() < 0.6: q = q + rng.normal(0, 0.025, (4, 2)).astype(np.float32) * h
        a = pipe_crop(g, q)
        if a is None or a.shape[1] > MAXW: continue
        if aug and rng.random() < 0.3: a = S.degrade(rng, a, 0.5)
        if aug and rng.random() < 0.02: a = np.ascontiguousarray(a[::-1, ::-1])
        outp.append(a)
    return outp


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed, bs): self.seed, self.bs = seed, bs
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); cv2.setNumThreads(1); buf = {0: [], 1: []}; bk = {}
        while True:
            r = rng.random(); lab = None
            if r < P_REAL + P_PAGE:
                j = int(r < P_PAGE); keys = TR_SYN if j else TR_REAL
                while not buf[j]: buf[j] = page_lines(rng, keys[int(rng.integers(len(keys)))])
                a = buf[j].pop()
            elif r < P_REAL + P_PAGE + P_CTX:
                t = ctx_text(rng, CTX_TR)
                if t is None: continue
                low = rng.random() < P_LOW; ts = None; lowd = False
                if rng.random() < P_SWAP: ts = swap_text(rng, t, _SW)                       # 形がそっくりな字の入れ替え
                if low and rng.random() < P_SWAP: td = swap_text(rng, ts or t, _SWD); lowd = td is not None; ts = td or ts   # 濁点と半濁点の入れ替えは、小さい字の粗さにする行だけ
                a, lab = S.line_sample_v3(rng, max_w=MAXW if rng.random() < 0.3 else 640, text=ts or t)
                if lab == S.OTHER or a.shape[1] > MAXW: continue
                if ts is not None:
                    lab = S.to_label(t)
                    if len(lab) != len(S.to_label(ts)): continue
                if low: a = lowres(rng, a, 15 if lowd else 20)
                k = (a.shape[1] + 31) // 32; bk.setdefault(k, []).append((a, lab))
                if len(bk[k]) >= min(512, max(24, self.bs * 10 // k)): yield collate(bk.pop(k))
                continue
            elif r < P_REAL + P_PAGE + P_CTX + P_HARD: hr = HARD_TR[int(rng.integers(len(HARD_TR)))]; a, lab = hr[2], hr[3]
            else: a, lab = S.line_sample_v3(rng, max_w=MAXW if rng.random() < 0.15 else 640)
            if lab is not None and not (P_REAL + P_PAGE + P_CTX <= r < P_REAL + P_PAGE + P_CTX + P_HARD) and rng.random() < P_LOW: a = lowres(rng, a)   # 小さい字の粗さにするのは、こちらで描いた行だけ(ページから切り抜いた行はそのまま)
            k = (a.shape[1] + 31) // 32; bk.setdefault(k, []).append((a, lab))
            if len(bk[k]) >= min(512, max(24, self.bs * 10 // k)): yield collate(bk.pop(k))


def collate(b):
    w = (max(a.shape[1] for a, _ in b) + 15) // 16 * 16; x = torch.ones(len(b), 1, 32, w)
    for i, (a, _) in enumerate(b): x[i, 0, :, :a.shape[1]] = torch.from_numpy(a.astype(np.float32) / 255.0)
    return x, torch.tensor([a.shape[1] for a, _ in b]), [l for _, l in b]


def valid(ws, W, T):
    n = torch.clamp((ws * T + W - 1) // W + 1, max=T); return torch.arange(T, device=ws.device)[None] < n[:, None]


def greedy(idx, m):
    outp = []
    for r, k in zip(idx.cpu().numpy(), m.cpu().numpy()): r = r[k]; f = r > 0; f[1:] &= r[1:] != r[:-1]; outp.append(tuple(r[f].tolist()))
    return outp


def lab_ids(tn, lab):
    """正解の文字列(g3f の字種でそろえたもの)→ その先生の字種の番号の並び"""
    if not V3[tn]: lab = unicodedata.normalize("NFKC", lab).upper()
    outp = []; c2i = C2I[tn]; ot = OT[tn]
    for ch in lab:
        k = c2i.get(ch)
        if k is not None and k != ot: outp.append(k)
        elif not outp or outp[-1] != ot: outp.append(ot)
    return tuple(outp)


class Pair:
    """生徒 1 つぶんの学習の状態"""
    def __init__(self, tname, shape, T, stat):
        self.t, self.shape, self.name = tname, shape, f"{tname}_ctx_{shape.rstrip('+')}"; self.bad = 0; src, hW, k1 = TEACH[tname], (T.W if tname == "g1" else None), None
        if shape.endswith("+"):   # すでにある軽い版(models/<先生>_lite_<形>)から始める。手本は元の先生
            lite = f"models/{tname}_lite_{shape[:-1]}"; src = f"{lite}/line_body.onnx"
            if tname == "g1": hW = torch.from_numpy(np.load(f"{lite}/line_head.npz")["W"]).to(dev); k1 = torch.cdist(hW[:256].T, T.W[:256].T).argmin(1)
        self.net, self.ke = D.prune_teacher(src, 1.0, stat, head_W=hW, device=dev)
        if k1 is not None: self.ke = k1[self.ke]
        self.net = self.net.to(memory_format=torch.channels_last); self.W = T.W if self.ke is None else T.W[:, self.ke].contiguous(); self.b = T.b; self.ema = copy.deepcopy(self.net).eval()
        dec = [p for n, p in self.net.named_parameters() if p.dim() > 1 and not n.startswith("gate")]; nod = [p for n, p in self.net.named_parameters() if p.dim() <= 1 and not n.startswith("gate")]
        self.opt = torch.optim.AdamW([{"params": dec, "weight_decay": 1e-5}, {"params": nod, "weight_decay": 0.0}, {"params": list(self.net.gate.parameters()), "weight_decay": 0.0}], LR); self.sched = torch.optim.lr_scheduler.OneCycleLR(self.opt, LR, total_steps=max(STEPS, 2), pct_start=0.05, final_div_factor=100); self.log = np.zeros(5)
        if INIT and os.environ.get("LOAD") != "1": sd = torch.load(f"{INIT}/{self.name}.pt", map_location=dev); self.ema.load_state_dict(sd); rp = f"{INIT}/{self.name}.raw.pt"; self.net.load_state_dict(torch.load(rp, map_location=dev) if os.path.exists(rp) else sd); print(self.name, "前の学習の重みから始める:", INIT)
        if os.environ.get("LOAD") == "1" and os.path.exists(f"{out}/{self.name}.pt"): sd = torch.load(f"{out}/{self.name}.pt", map_location=dev); self.ema.load_state_dict(sd); rp = f"{out}/{self.name}.raw.pt"; self.net.load_state_dict(torch.load(rp, map_location=dev) if os.path.exists(rp) else sd); print(self.name, "途中の重みを読み込んだ")

    def head(self, v): return v @ self.W.T + self.b
    def logits(self, f): return self.head(f.transpose(1, 2))

    def step(self, x, fT, pT, sel, m, nbT, kd, has, tgt, tl):
        """kd [B]: 先生をまねる行。has [B]: 正解つきの行。tgt・tl: 正解の番号の並び(つなげたもの)と長さ"""
        with torch.autocast(dev, enabled=AMP): fS, zb = self.net(x)
        if self.ke is not None: fT = fT[:, self.ke]
        fS = fS.float(); Fs = fS.transpose(1, 2); sk = sel & kd[:, None]; mk = m & kd[:, None]; z = fS.sum() * 0
        kl = F.kl_div(F.log_softmax(self.head(Fs[sk]), -1), pT[sk], reduction="none").sum(-1).mean() if sk.any() else z
        mse = ((fS - fT) ** 2).mean(1)[mk].mean() / (fT ** 2).mean(1)[mk].mean() if mk.any() else z; gl = F.binary_cross_entropy_with_logits(zb.float()[mk], nbT[mk], pos_weight=torch.tensor(8.0, device=dev)) if mk.any() else z
        ctc = F.ctc_loss(F.log_softmax(self.head(Fs[has]), -1).transpose(0, 1), tgt, m[has].sum(1), tl, blank=0, zero_infinity=True) if has.any() else z
        loss = kl + MSE_W * mse + 0.2 * gl + CTC_W * ctc; self.opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss): self.bad += 1; self.sched.step(); return
        loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 5.0); self.opt.step(); self.sched.step()
        with torch.no_grad():
            for a, b in zip(self.ema.parameters(), self.net.parameters()):
                if a.is_floating_point(): a.lerp_(b, 1 - EMA)
        self.log += [kl.item(), mse.item(), ctc.item(), float(kd.float().mean()), 1]


LR = float(os.environ.get("LR", 1e-4)); AMP = os.environ.get("AMP", "1") == "1" and torch.cuda.is_available(); EMA = float(os.environ.get("EMA", 0.999)); MSE_W = float(os.environ.get("MSE_W", 1.0)); CTC_W = float(os.environ.get("CTC_W", 1.0)); BLANK_KEEP = 0.15
if __name__ == "__main__":
    torch.backends.cudnn.benchmark = os.environ.get("CUDNN_BENCH") == "1"; T_ = {k: D.Teacher(v).to(dev).eval() for k, v in TEACH.items() if any(s[0] == k for s in STUDENTS)}
    print("ページ: 実", len(TR_REAL), "合成", len(TR_SYN), "取り置き", len(VAL), "| 文", len(CTX_TR), "取り置きの文", len(CTX_VAL), "| STEPS", STEPS, "BS", BS, dev, "| 行の割合: 実ページ %.2f 合成ページ %.2f 文 %.2f 見た目を変えたページ %.2f(%d 行、うち汚した行 %d)合成 %.2f | 小さい字の粗さ %.2f | そっくりな字の入れ替え %.2f" % (P_REAL, P_PAGE, P_CTX, P_HARD, len(HARD_TR), sum(r[1] != "clean" for r in HARD_TR), 1 - P_REAL - P_PAGE - P_CTX - P_HARD, P_LOW, P_SWAP), flush=True)
    rng = np.random.default_rng(5); va = {"実ページの行": [], "合成ページの行": []}
    for k in VAL: va["合成ページの行" if k.startswith("synth") else "実ページの行"] += page_lines(rng, k, 16, aug=False)
    va = {k: (v[:3000], None) for k, v in va.items()}; gt = [S.line_sample_v3(rng) for _ in range(1500)]; va["合成の行"] = ([a for a, _ in gt], [l for _, l in gt]); gt = []
    while len(gt) < 3000:
        t = ctx_text(rng, CTX_VAL); a, l = S.line_sample_v3(rng, text=t) if t else (None, S.OTHER)
        if l != S.OTHER and a.shape[1] <= MAXW: gt.append((a, l))
    va["文の行"] = ([a for a, _ in gt], [l for _, l in gt]); va["文の行(小さい字の粗さ)"] = ([lowres(rng, a) for a, _ in gt], [l for _, l in gt]); gs = []
    while len(gs) < 2000:
        t = ctx_text(rng, CTX_VAL); ts = swap_text(rng, t, _SW) if t else None; a, l = S.line_sample_v3(rng, text=ts) if ts else (None, S.OTHER)
        if l != S.OTHER and a.shape[1] <= MAXW and len(S.to_label(t)) == len(l): gs.append((a, S.to_label(t)))
    va["文の行(そっくりな字を入れ替え)"] = ([a for a, _ in gs], [l for _, l in gs]); va["ページの行(汚さない)"] = ([r[2] for r in HARD_VAL if r[1] == "clean"][:3000], [r[3] for r in HARD_VAL if r[1] == "clean"][:3000]); va["ページの行(汚した)"] = ([r[2] for r in HARD_VAL if r[1] != "clean"][:4000], [r[3] for r in HARD_VAL if r[1] != "clean"][:4000]); P = json.load(open("profiles/general_prev.json", encoding="utf-8")); tb = word_table(P["read"]["kana_words"]); fixes = [FIXES["kana"], FIXES["o0"], FIXES["kana2"], lambda s: FIXES["words"](s, tb)]   # 規則ありで比べるときの語の一覧は、ひとつ前の決めごと(general_prev)にある
    def fixed(s):
        for f in fixes: s = f(s)
        return s

    @torch.no_grad()
    def teach(tn, x, ws):
        with torch.autocast(dev, enabled=AMP): fT = T_[tn].body(x)[0]
        fT = fT.float(); lg = T_[tn].logits(fT); m = valid(ws, x.shape[3], fT.shape[2]); return fT, lg, m

    def ema_feat(net, x):
        with torch.autocast(dev, enabled=AMP): f = net(x)[0]
        return f.float()

    @torch.no_grad()
    def evaluate(step):
        for name, (cs, labs) in va.items():
            if not cs: continue
            o = np.argsort([c.shape[1] for c in cs], kind="stable"); res = {p.name: [] for p in pairs}; raw = {p.name: [] for p in pairs}; rt = {k: [] for k in T_}; cd = {p.name: [] for p in pairs}
            for s in range(0, len(o), 128):
                x, ws, _ = collate([(cs[i], None) for i in o[s:s + 128]]); x, ws = x.to(dev).to(memory_format=torch.channels_last), ws.to(dev); tt = {}
                for tn in T_: fT, lg, m = teach(tn, x, ws); pr, idx = lg.softmax(-1).max(-1); tt[tn] = (pr, idx, m); rt[tn] += greedy(idx, m)
                for p in pairs:
                    fS = ema_feat(p.ema, x); prS, idS = p.logits(fS).softmax(-1).max(-1); pr, idx, m = tt[p.t]; res[p.name] += greedy(idS, m); nb = m & (idx > 0); cd[p.name].append(float((prS[nb] - pr[nb]).abs().mean()) if nb.any() else 0.0)
                    p.net.eval(); raw[p.name] += greedy(p.logits(ema_feat(p.net, x)).argmax(-1), m); p.net.train()
            inv = np.argsort(o); msg = f"  [{name} {len(cs)}]"
            for p in pairs:
                a = [res[p.name][i] for i in inv]; r0 = [raw[p.name][i] for i in inv]; b = [rt[p.t][i] for i in inv]; e_ = float(np.mean([u == v for u, v in zip(a, b)])); r_ = float(np.mean([u == v for u, v in zip(r0, b)])); msg += f"\n    {p.name}: 先生と同じ読み {e_:.4f}(平均しない重み {r_:.4f}。自信の差 {np.mean(cd[p.name]):.3f})"
                if name == "実ページの行" or not va["実ページの行"][0]: p.agree = (e_, r_)
                if labs is not None:
                    ch = CH[p.t]; L = [lab_ids(p.t, l) for l in labs]; txt = lambda u: "".join(ch[c - 1] for c in u); acc = lambda rd: float(np.mean([u == l for u, l in zip(rd, L)])); msg += f" | 正解と一致: 生徒 {acc(a):.4f}(平均しない重み {acc(r0):.4f})先生 {acc(b):.4f}"
                    if V3[p.t]: fx = lambda rd: float(np.mean([fixed(txt(u)) == txt(l) for u, l in zip(rd, L)])); msg += f" | 規則をかけた後: 生徒 {fx(a):.4f} 先生 {fx(b):.4f}"
                    if name == "文の行": p.ctx = (acc(a), acc(r0))
            print(msg, flush=True)

    dl = torch.utils.data.DataLoader(Stream(1, BS), batch_size=None, num_workers=int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) - 2))), prefetch_factor=6, persistent_workers=True); it = iter(dl); t0 = time.time(); gen = torch.Generator(device=dev).manual_seed(0); nl = 0
    EV = int(os.environ.get("EVAL_EVERY", 3000)); stat = [next(it)[0] for _ in range(int(os.environ.get("STAT_BATCHES", 8)))]; pairs = [Pair(s[0], s[1], T_[s[0]], stat) for s in STUDENTS]
    for p in pairs: print(p.name, "重み %.2fM" % (sum(v.numel() for v in p.net.parameters()) / 1e6), flush=True)
    REPLAY = int(os.environ.get("REPLAY", 2)); pool = []; rngp = np.random.default_rng(9)
    ST = 0; SV = int(os.environ.get("SAVE_EVERY", 500))
    if os.environ.get("LOAD") == "1" and STEPS > 0:   # 切れたときの再開: OUT_DIR/state.pt(何歩目か・学習の進め方の状態)があれば、その続きから。無ければ START=歩数 で歩数だけ合わせる
        if os.path.exists(f"{out}/state.pt"):
            sd = torch.load(f"{out}/state.pt", map_location=dev); ST = int(sd["step"])
            for p in pairs: p.opt.load_state_dict(sd[p.name][0]); p.sched.load_state_dict(sd[p.name][1])
        elif os.environ.get("START"):
            ST = int(os.environ["START"])
            for p in pairs:
                for _ in range(ST): p.sched.step()
        print("途中から再開:", ST, "歩目の続き", flush=True)
    def save(step):
        for p in pairs: torch.save(p.ema.state_dict(), f"{out}/{p.name}.pt"); torch.save(p.net.state_dict(), f"{out}/{p.name}.raw.pt")
        torch.save({"step": step, **{p.name: (p.opt.state_dict(), p.sched.state_dict()) for p in pairs}}, f"{out}/state.tmp"); os.replace(f"{out}/state.tmp", f"{out}/state.pt")
    if STEPS > 0 and ST == 0: evaluate(0)   # STEPS=0 と LOAD=1 で、途中の重み(OUT_DIR/<名前>.pt)を書き出すだけ、にも使える
    for step in range(ST + 1, STEPS + 1):
        if step % REPLAY == 1 or REPLAY == 1 or not pool: b = next(it); pool.append(b); pool[:] = pool[-64:]
        else: b = pool[int(rngp.integers(len(pool)))]
        x, ws, labs = b; x, ws = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last), ws.to(dev); nl += len(ws); has = torch.tensor([l is not None for l in labs], device=dev)
        for tn in T_:
            fT, lg, m = teach(tn, x, ws); pT = lg.softmax(-1); idx = lg.argmax(-1); nbT = (idx > 0).float(); sel = m & ((pT[..., 0] < 0.999) | (torch.rand(m.shape, device=dev, generator=gen) < BLANK_KEEP))
            rd = greedy(idx, m); L = [lab_ids(tn, l) if l is not None else None for l in labs]; kd = torch.tensor([l is None or r == l for r, l in zip(rd, L)], device=dev)   # 先生をまねる行: 正解の無い行と、先生が正しく読めた行
            tg = [l for l in L if l is not None]; tgt = torch.tensor([c for l in tg for c in l], dtype=torch.long, device=dev); tl = torch.tensor([len(l) for l in tg], dtype=torch.long, device=dev)
            for p in pairs:
                if p.t == tn: p.step(x, fT, pT, sel, m, nbT, kd, has, tgt, tl)
        if step % 100 == 0:
            print(f"{step} " + " | ".join(f"{p.name} kl {p.log[0] / max(p.log[4], 1):.4f} mse {p.log[1] / max(p.log[4], 1):.4f} ctc {p.log[2] / max(p.log[4], 1):.4f} まねる行 {p.log[3] / max(p.log[4], 1):.2f}" + (f" 飛ばした束 {p.bad}" if p.bad else "") for p in pairs) + f" | {nl / (time.time() - t0):.0f} 行/秒 {time.time() - t0:.0f} 秒", flush=True)
            for p in pairs: p.log[:] = 0
        if step % EV == 0 or step == STEPS:
            evaluate(step); save(step)
        elif step % SV == 0: save(step)
    # 門番を合わせ直して書き出す(distill_train.py と同じ)。書き出すのは平均した重み
    for p in pairs:
        net = p.ema; X = []; Y = []
        with torch.no_grad():
            for _ in range(int(os.environ.get("GATE_BATCHES", 300))):
                x, ws, _ = next(it); x, ws = x.to(dev).to(memory_format=torch.channels_last), ws.to(dev); f = ema_feat(net, x); m = valid(ws, x.shape[3], f.shape[2]); nb = p.logits(f).argmax(-1) > 0; X.append(f.transpose(1, 2)[m].half().cpu()); Y.append(nb[m].cpu())
        X = torch.cat(X); Y = torch.cat(Y).float(); nva = len(X) // 5; Xv, Yv, Xt, Yt = X[:nva].float().to(dev), Y[:nva], X[nva:].to(dev), Y[nva:].to(dev); gate = net.gate; opt = torch.optim.AdamW(gate.parameters(), 2e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=4000)
        for _ in range(4000):
            idx = torch.randint(0, len(Xt), (8192,), device=dev); l = F.binary_cross_entropy_with_logits(gate(Xt[idx].float().T[None])[0, 0], Yt[idx], pos_weight=torch.tensor(8.0, device=dev)); opt.zero_grad(); l.backward(); opt.step(); sched.step()
        with torch.no_grad(): zv = gate(Xv.T[None])[0, 0].cpu().numpy()
        yv = Yv.numpy() > 0; tau = float(np.quantile(zv[yv], 0.0001)) - 0.5 if yv.any() else 0.0; print(f"{p.name} 門番: しきい値 {tau:.2f}、通すコマの割合 {(zv > tau).mean():.3f}、通し損ねる空白でないコマ {((zv <= tau) & yv).sum()} / {yv.sum()}", flush=True)
        os.makedirs(f"{out}/{p.name}", exist_ok=True); torch.save(net.state_dict(), f"{out}/{p.name}.pt"); D.export_body(copy.deepcopy(net).cpu().float(), f"{out}/{p.name}/line_body.onnx", {"tau": tau, "head": f"../{p.t}_sp/line_head.npz" if p.ke is None else "line_head.npz", "teacher": p.t, "shape": p.shape})
        if p.ke is not None: np.savez(f"{out}/{p.name}/line_head.npz", W=p.W.cpu().numpy().astype(np.float32), b=p.b.cpu().numpy().astype(np.float32), tau=np.float32(tau))
        open(f"{out}/{p.name}/chars.txt", "w", encoding="utf-8").write(open(f"models/{p.t}/chars.txt", encoding="utf-8").read())
    print("終了", round(time.time() - t0), "秒")
