"""general の行検出を、ノイズを行として拾わないように学習し直す(GPU。管理簿 7-29 節)。 usage: python train_det3.py DATA_DIR OUT_DIR [STEPS=6000] [BATCH=16]
  ねらい: 今の general の行検出(d5c_8k。長辺 2560・1.5 倍で 1 回)は、点・紙の地模様・しわ・汚れを行として拾う。きれいなページでの枠は変えずに、ノイズだけ拾わないようにする。
  始まり = 今の d5c_8k の重み。学習データ(検証データは使わない):
    (1) 公開の実ページ(DATA_DIR/u_*)。手本 = 今の d5c_8k がそのページ(ノイズを重ねる前)に付けた枠(det_teach3.py の boxes3.pkl)。
        切り抜きの 6 割に、ノイズ(noisesynth.py の 19 種類。点・粒・地模様・すじ・網点・しわ・しみ・影・かすれ・水ぬれ・コピーの汚れ・紙の凹凸・不規則な汚れ など)を重ねる。枠は手本のまま = 「ノイズが乗っても同じ行を出し、ノイズの上には何も出さない」。
        ノイズはページの画素の大きさで重ねてから、切り抜きを拡大・縮小する(読むときは 1.5 倍に拡大してから探すので、同じ見え方にする)。
        ノイズ検知モデル n1 の見積もりが NOISY 本以上の実ページは使わない(手本そのものに余計な枠が混じっているため)。
    (2) 合成ページ(detsynth2.py。正確な正解つき)。6 割にノイズ(机の上で撮った写真のゆがみも)を重ねる。3 割 5 分は小さく作って 1.43 倍に拡大する。
        合成ページの 3 割は、記号や 1 字だけのます目が並ぶ表(tok_sample)。「-」「1」のような線 1 本の字を、短いすじのノイズと見分けられるようにするため。
    (1)(2) の 4 分の 1 は、字を薄くする(lighten)。ノイズだけを教えると「薄い線は字ではない」と覚えて、薄い字を落とすようになったため(1 回目の学習 d6a)。
    (3) 画像編集のモデルで見た目だけ変えたページ(imggen/editj。元ページの番号 300 未満。形が変わる photo・punch は除く)。
        手本 = 元のきれいなページに今の d5c_8k が付けた枠。枠の位置が少しずれることがあるので、枠のまわりは採点しない(核だけ「行」、枠から離れた所は「行ではない」)。
  出力 = OUT_DIR/det.onnx(d5c_8k と同じ使い方)。"""
import glob, os, pickle, sys, time
import pin
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
cv2.setNumThreads(1)
import ocrsynth as S, detsynth as D, detsynth2 as D2, noisesynth as NS
from detnet import DetNet, Export, boxes_from_map
from train_det import iou_match, evaluate
HERE = os.path.dirname(os.path.abspath(__file__)); data, out = sys.argv[1:3]; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000; BS = int(sys.argv[4]) if len(sys.argv) > 4 else 16; SZ = 640; LIMIT = 2560; UP = 1.5
P_REAL = float(os.environ.get("P_REAL", 0.5)); P_EDIT = float(os.environ.get("P_EDIT", 0.15)); P_NOISE = float(os.environ.get("P_NOISE", 0.6)); P_FAINT = float(os.environ.get("P_FAINT", 0.25)); P_TOK = float(os.environ.get("P_TOK", 0.3)); NOISY = float(os.environ.get("NOISY", 20)); BASE = os.environ.get("BASE", "models/d5c_8k/det.onnx"); EDIT = os.path.join(HERE, "..", "imggen", "editj")


def unpad(Q, px=0.2, py=0.08):
    """行検出が出す枠(読み取り用の余白つき)から余白を取り、頂点を「長い辺が行の向き」の順に並べ直す(train_det2.py と同じ)。"""
    if len(Q) == 0: return Q.astype(np.float32).reshape(0, 4, 2)
    Q = Q.astype(np.float64); c = Q.mean(1) - 1.0; e1 = (Q[:, 1] - Q[:, 0] + Q[:, 2] - Q[:, 3]) / 2; e2 = (Q[:, 3] - Q[:, 0] + Q[:, 2] - Q[:, 1]) / 2; sw = np.linalg.norm(e2, axis=1) > np.linalg.norm(e1, axis=1); e1[sw], e2[sw] = e2[sw], -e1[sw]
    L = np.maximum(np.linalg.norm(e1, axis=1), 1e-6); H = np.maximum(np.linalg.norm(e2, axis=1), 1e-6); u = e1 / L[:, None]; v = e2 / H[:, None]; H2 = H / (1 + 2 * py); L2 = np.maximum(L - 2 * px * H2 - 2.0, 1.0); a = (L2 / 2)[:, None] * u; b = (H2 / 2)[:, None] * v
    return np.stack([c - a - b, c + a - b, c + a + b, c - a + b], 1).astype(np.float32)


def grow(Q, gh=1.6, gl=0.6):
    """枠を広げる(高さを gh 倍、長さを 高さ × gl だけ両側に)。見た目を変えたページで、枠のまわりを採点しない帯にするため"""
    if len(Q) == 0: return Q
    c = Q.mean(1, keepdims=True); e1 = (Q[:, 1] - Q[:, 0] + Q[:, 2] - Q[:, 3]) / 2; e2 = (Q[:, 3] - Q[:, 0] + Q[:, 2] - Q[:, 1]) / 2; h = np.linalg.norm(e2, axis=1, keepdims=True); L = np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-6); a = e1 / 2 * (1 + 2 * gl * h / L); b = e2 / 2 * gh
    return np.stack([c[:, 0] - a - b, c[:, 0] + a - b, c[:, 0] + a + b, c[:, 0] - a + b], 1).astype(np.float32)


_T = pickle.load(open(f"{data}/boxes3.pkl", "rb")); TEACH = {k: unpad(v) for k, v in _T["box"].items()}; NZ = _T["noise"]
KEYS = sorted(k for k in TEACH if not k.startswith("src/") and NZ[k] < NOISY); VAL_KEYS = [k for i, k in enumerate(KEYS) if i % 40 == 0]; TR_KEYS = [k for i, k in enumerate(KEYS) if i % 40 != 0]
EKEYS = sorted(os.path.basename(f) for f in glob.glob(os.path.join(EDIT, "p*.jpg")) if int(os.path.basename(f)[1:5]) < 300 and os.path.basename(f)[:-4].split("_")[1] not in ("photo", "punch") and "src/" + os.path.basename(f)[:5] + ".png" in TEACH)
NKEYS = [k for k in NS.WEIGHT if k != "photo"]; NP = np.array([NS.WEIGHT[k] for k in NKEYS]); NP = NP / NP.sum()


def rasterize_t(Q, I, H, W, s=2):
    """手本の枠から正解の地図を作る(train_det2.py と同じ: 高さの地図 = 手本の枠の高さ、核の太さ = 高さ × 0.5 − 2 画素、採点しない帯は I だけ)。"""
    k = np.zeros((H // s, W // s), np.uint8); ig = np.zeros_like(k); hm = np.zeros(k.shape, np.float32); fx = lambda P: np.round(P / s * 16).astype(np.int32)
    for q in I: cv2.fillPoly(ig, [fx(q)], 1, shift=4)
    ks = []
    for q in Q:
        e1 = (q[1] - q[0] + q[2] - q[3]) / 2; e2 = (q[3] - q[0] + q[2] - q[1]) / 2; L = float(np.linalg.norm(e1)); h = float(np.linalg.norm(e2)); c = q.mean(0)
        if h < 4 or L < 4: cv2.fillPoly(ig, [fx(q)], 1, shift=4); continue
        u = e1 / L; v = e2 / h; T = max(0.5 * h - 2.0, 1.0); a = L - 0.5 * h if L >= 1.25 * h else 0.6 * L; ks.append((np.array([c - a / 2 * u - T / 2 * v, c + a / 2 * u - T / 2 * v, c + a / 2 * u + T / 2 * v, c - a / 2 * u + T / 2 * v], np.float32), h))
    for b, h in ks: cv2.fillPoly(k, [fx(b)], 1, shift=4); cv2.fillPoly(hm, [fx(b)], h / 32.0, shift=4)
    ig[k > 0] = 0; return k, ig, hm


def add_noise(rng, a, names=None):
    """切り抜き(uint8)に、noisesynth のノイズを 1〜3 種類重ねる(形を変えるもの = photo は除く)。→ (uint8, 重ねた名前)"""
    names = names or sorted(rng.choice(NKEYS, int(rng.choice([1, 1, 2, 2, 3])), replace=False, p=NP), key=NS.ORDER.index); a = a.astype(np.float32)
    for k in names: a = NS.OPS[k](rng, np.clip(a, 0, 255).astype(np.float32))
    return np.clip(a, 0, 255).astype(np.uint8), names


def page_crop(rng, g, Q, size, aug, noise, s=None, faint=False):
    """ページから 1 片を切り出す。ページの画素のまま切り出してノイズを重ね、そのあとで s 倍にする。→ (画像 [size, size], 行の四角形, 端で切れた四角形)"""
    h, w = g.shape; r0 = min(1.0, LIMIT / max(h, w)); s = s or (r0 * float(np.exp(rng.uniform(np.log(0.7), np.log(1.6)))) if aug else r0 * UP); R = max(16, int(np.ceil(size / s)))
    if aug and len(Q) and rng.random() < 0.7: c = Q[int(rng.integers(len(Q)))].mean(0); x0 = int(np.clip(c[0] - rng.uniform(0.1, 0.9) * R, 0, max(0, w - R))); y0 = int(np.clip(c[1] - rng.uniform(0.1, 0.9) * R, 0, max(0, h - R)))
    elif aug: x0 = int(rng.integers(0, max(1, w - R + 1))); y0 = int(rng.integers(0, max(1, h - R + 1)))
    else: x0 = max(0, (w - R) // 2); y0 = max(0, (h - R) // 2)
    c = g[y0:y0 + R, x0:x0 + R]; a = np.full((R, R), int(np.percentile(c[::4, ::4], 90)) if c.size else 255, np.uint8); a[:c.shape[0], :c.shape[1]] = c
    if faint: a = lighten(rng, a)
    if noise: a, _ = add_noise(rng, a, None if noise is True else noise)
    f = size / R; a = cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    if len(Q) == 0: return a, np.zeros((0, 4, 2), np.float32), np.zeros((0, 4, 2), np.float32)
    Q = (Q - [x0, y0]) * f; lo = Q.min(1); hi = Q.max(1); area = np.maximum((hi - lo).prod(1), 1e-6); inside = (np.clip(np.minimum(hi, [c.shape[1] * f, c.shape[0] * f]) - np.maximum(lo, 0), 0, None)).prod(1) / area; keep = inside >= 0.92; cut = (inside > 0) & ~keep
    return a, Q[keep].astype(np.float32), Q[cut].astype(np.float32)


def real_sample(rng, key=None, size=SZ, aug=True, noise=None):
    key = key or TR_KEYS[int(rng.integers(len(TR_KEYS)))]; g = cv2.imread(f"{data}/{key}", cv2.IMREAD_GRAYSCALE); noise = (rng.random() < P_NOISE) if noise is None else noise; a, Q, I = page_crop(rng, g, TEACH[key].copy(), size, aug, noise, faint=aug and rng.random() < P_FAINT)
    if aug:
        if not noise and rng.random() < 0.4: a = S.degrade(rng, a, 0.6, th=20)
        if rng.random() < 0.02: a = 255 - a
        a, Q, I = D.rot90(rng, a, Q, I)
    return a, Q, I


def edit_sample(rng, key=None, size=SZ, aug=True):
    """見た目だけ変えたページ。枠(元のきれいなページでの手本)のまわりは採点しない"""
    key = key or EKEYS[int(rng.integers(len(EKEYS)))]; g = cv2.imread(os.path.join(EDIT, key), cv2.IMREAD_GRAYSCALE); a, Q, I = page_crop(rng, g, TEACH["src/" + key[:5] + ".png"].copy(), size, aug, False)
    return a, Q, np.concatenate([I, grow(Q)]) if len(Q) else I


def lighten(rng, a):
    """字を薄くする(えんぴつ・薄い印字・かすれたコピー): 地の明るさとの差を 0.12〜0.55 倍にする。枠は手本のまま = 「薄くても行」"""
    bg = float(np.percentile(a[::4, ::4], 90)); return np.clip(bg - (bg - a.astype(np.float32)) * rng.uniform(0.12, 0.55), 0, 255).astype(np.uint8)


TOK = ["-"] * 8 + ["1"] * 4 + ["―", "ー", "0", "2", "3", "7", "/", "○", "×", "・", ".", ":", "*", "※", "■", "レ", "〃", "A", "B", "有", "無", "済", "否", "要", "10", "12", "100", "0.5", "--", "1,000", "OK"]


def tok_sample(rng, n=SZ):
    """記号や 1 字だけのます目が並ぶ表(「-」「1」など、線 1 本の字。短いすじ・引っかき傷のノイズと見分けられるように、「行」として教える)。字の濃さは、濃い〜薄い。→ (画像, 行の四角形, 採点しない四角形)"""
    from PIL import Image, ImageDraw
    k = 2 if rng.random() < 0.3 else 1; W_ = n * k; im = Image.new("L", (W_, W_), 255); d = ImageDraw.Draw(im); quads = []; st = D.St(rng, fs=int(rng.integers(7, 15) if k == 2 or rng.random() < 0.4 else rng.integers(15, 30)) * k, fill=int(rng.integers(0, 110) if rng.random() < 0.65 else rng.integers(110, 215))); fs = st.fs
    m = int(rng.integers(0, 40)) * k; pitch = int(fs * rng.uniform(1.25, 3.0)) + 1; xs = [m]
    while xs[-1] < W_ - m - fs * 2: xs.append(xs[-1] + int(fs * rng.uniform(1.6, 9)))
    xs[-1] = min(xs[-1], W_ - m); ncol = len(xs) - 1; kinds = rng.choice(4, ncol, p=[0.35, 0.25, 0.2, 0.2]); align = [str(rng.choice(["l", "c", "c", "r"])) for _ in range(ncol)]; grid = str(rng.choice(["full", "full", "h", "none", "v"])); lw = int(rng.choice([1, 1, 2])) * k; lc = int(rng.integers(0, 190)); pf = rng.uniform(0.35, 0.95); y = m; ys = [m]
    while y + pitch <= W_ - m:
        for c in range(ncol):
            if rng.random() > pf: continue
            cw = xs[c + 1] - xs[c] - 4 - 2 * lw; kd = int(kinds[c]); s = "-" if kd == 0 and rng.random() < 0.85 else str(rng.choice(TOK)) if kd <= 1 else str(int(rng.integers(0, 10 ** int(rng.integers(1, 4))))) if kd == 2 else D.cell_text(rng, int(rng.choice([1, 3, 3])))[:4]; s = st.fit(s, cw)
            if not s: continue
            tl = st.length(s); a_ = align[c]; D.put(d, xs[c] + lw + 2 + (0 if a_ == "l" else (cw - tl) / 2 if a_ == "c" else cw - tl), y + (pitch - fs * 1.18) / 2 + rng.uniform(-0.06, 0.06) * fs, s, st, quads)
        y += pitch; ys.append(y)
    if grid in ("full", "h"):
        for yy in ys: d.line([(xs[0], yy), (xs[-1], yy)], fill=lc, width=lw)
    if grid in ("full", "v"):
        for xx in xs: d.line([(xx, ys[0]), (xx, ys[-1])], fill=lc, width=lw)
    a = np.asarray(im); Q = np.array(quads, np.float32).reshape(-1, 4, 2)
    if k > 1: a = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA); Q = Q / k
    if rng.random() < 0.4: M = cv2.getRotationMatrix2D((n / 2, n / 2), rng.uniform(-2.5, 2.5), 1.0); a = cv2.warpAffine(a, M, (n, n), flags=cv2.INTER_LINEAR, borderValue=255); Q = Q @ M[:, :2].T + M[:, 2]
    if rng.random() < 0.6: a = S.degrade(rng, a, 0.4, th=20)
    return a, Q.astype(np.float32), np.zeros((0, 4, 2), np.float32)


def syn_sample(rng):
    up = rng.random() < 0.35; n = 448 if up else SZ; a, Q, I = tok_sample(rng, n) if rng.random() < P_TOK else D2.page_sample(rng, n, n)
    if rng.random() < P_FAINT: a = lighten(rng, a)
    if rng.random() < P_NOISE:
        if rng.random() < 0.12: b, Q, I = NS.photo(rng, a.astype(np.float32), Q, I); a = np.clip(b, 0, 255).astype(np.uint8)
        a, _ = add_noise(rng, a)
    if up: a = cv2.resize(a, (SZ, SZ), interpolation=cv2.INTER_CUBIC); Q = Q * (SZ / n); I = I * (SZ / n)
    return a, Q.astype(np.float32), I.astype(np.float32)


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed): self.seed = seed
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); cv2.setNumThreads(1)
        while True:
            u = rng.random()
            if u < P_REAL: a, Q, I = real_sample(rng); k, ig, hm = rasterize_t(Q, I, SZ, SZ)
            elif u < P_REAL + P_EDIT: a, Q, I = edit_sample(rng); k, ig, hm = rasterize_t(Q, I, SZ, SZ)
            else: a, Q, I = syn_sample(rng); k, ig, hm = D.rasterize(Q, I, SZ, SZ); hm = -hm   # 合成ページの高さは「インクの高さ」で、手本の枠の高さとは決めごとが違う。高さは採点しない(負の値を印にする)。核だけ使う
            yield torch.from_numpy(a.astype(np.float32) / 255.0)[None], torch.from_numpy(k), torch.from_numpy(ig), torch.from_numpy(hm)


def init_from_onnx(net, path):
    """今の検出(ONNX。畳み込みに正規化が畳み込まれている)の重みを、同じ作りの網に入れる(train_det2.py と同じ)。→ 元の ONNX との出力の差の最大"""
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


def extra(net, val, dev):
    """→ 手本にない枠(どの手本の枠とも重ならない予測)の数。ノイズを重ねた切り抜きで、ノイズを拾った数の目安"""
    net.eval(); ex = Export(net); n = 0
    with torch.no_grad():
        for a, Q, I in val:
            o = ex(torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].to(dev))[0].float().cpu().numpy(); P, _ = boxes_from_map(o[0], o[1], raw=True); G = list(Q) + list(I)
            n += sum(not NS.inside(p.mean(0), G, grow=4.0, gy=1.6) for p in P)
    net.train(); return n


if __name__ == "__main__":
    os.makedirs(out, exist_ok=True); dev = "cuda"; rng = np.random.default_rng(777); val_s = [D2.page_sample(rng, SZ, SZ) for _ in range(120)]; val_r = [real_sample(rng, k, 960, aug=False, noise=False) for k in VAL_KEYS[:120]]; val_n = [real_sample(rng, k, 960, aug=False, noise=True) for k in VAL_KEYS[:120]]
    vk = sorted(os.path.basename(f) for f in glob.glob(os.path.join(EDIT, "p*.jpg")) if 300 <= int(os.path.basename(f)[1:5]) < 340 and os.path.basename(f)[:-4].split("_")[1] not in ("photo", "punch")); val_e = [edit_sample(rng, k, 960, aug=False) for k in vk]   # 学習に使わない番号(300 以上)の、見た目を変えたページ
    net = DetNet(1.0); LR = float(os.environ.get("LR", 3e-4)); print("今の行検出 %s の重みから始める。元の ONNX との出力の差の最大 %.2e" % (BASE, init_from_onnx(net, BASE)), flush=True); net = net.to(dev).train(); bn_eval(net)
    print("実ページ 学習", len(TR_KEYS), "確認", len(VAL_KEYS), "(ノイズの見積もり", NOISY, "本以上で外した", sum(1 for k in TEACH if not k.startswith("src/") and NZ[k] >= NOISY), ") 見た目を変えたページ", len(EKEYS), "| 割合 実", P_REAL, "見た目", P_EDIT, "ノイズを重ねる", P_NOISE, "| STEPS", STEPS, "BS", BS, "LR", LR, flush=True)
    def ev():
        s = "  合成の取り置き: 適合率 %.3f 再現率 %.3f F %.3f" % evaluate(net, val_s, dev) + " | 実ページ(手本との一致): 適合率 %.3f 再現率 %.3f F %.3f" % evaluate(net, val_r, dev) + "\n  実ページにノイズ: 適合率 %.3f 再現率 %.3f F %.3f" % evaluate(net, val_n, dev) + "、手本にない枠 %d(ノイズなしでは %d)" % (extra(net, val_n, dev), extra(net, val_r, dev))
        s += " | 見た目を変えたページ %d 片: 適合率 %.3f 再現率 %.3f F %.3f" % ((len(val_e),) + evaluate(net, [(a, Q, I) for a, Q, I in val_e], dev)) + "、手本にない枠 %d" % extra(net, val_e, dev); bn_eval(net); return s
    print("学習の前(1.5 倍の大きさ):\n" + ev(), flush=True)
    if os.environ.get("CHECK") == "1":
        os.makedirs("peek", exist_ok=True); r2 = np.random.default_rng(5)
        for i in range(12):
            a, Q, I = (real_sample(r2, noise=True) if i < 4 else real_sample(r2) if i < 6 else edit_sample(r2) if i < 8 else tok_sample(r2) if i < 10 else syn_sample(r2)); k, ig, hm = (D.rasterize if i >= 8 else rasterize_t)(Q, I, SZ, SZ); vis = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR); K = cv2.resize(k, (SZ, SZ), interpolation=cv2.INTER_NEAREST); G = cv2.resize(ig, (SZ, SZ), interpolation=cv2.INTER_NEAREST)
            vis[G > 0] = vis[G > 0] * 0.6 + np.array([200, 120, 0]) * 0.4; vis[K > 0] = vis[K > 0] * 0.5 + np.array([0, 160, 0]) * 0.5; cv2.imwrite(f"peek/det3_{i:02d}.jpg", vis)
        print("peek/det3_*.jpg"); sys.exit()
    dl = torch.utils.data.DataLoader(Stream(3), batch_size=BS, num_workers=int(os.environ.get("WORKERS", 10)), persistent_workers=True, prefetch_factor=4, multiprocessing_context="spawn")
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = np.zeros(3)
    for step, (x, k, ig, hm) in enumerate(dl, 1):
        x, k, ig, hm = x.to(dev, non_blocking=True), k.to(dev, non_blocking=True).float(), ig.to(dev, non_blocking=True), hm.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16): o = net(x)
        lg = o[:, 0].float(); valid = ig == 0; pos = (k > 0) & valid; neg = (k == 0) & valid; bce = F.binary_cross_entropy_with_logits(lg, k, reduction="none"); npos = int(pos.sum()); nneg = min(int(neg.sum()), 3 * npos + 2000)
        l_b = (bce[pos].sum() + bce[neg].topk(nneg)[0].sum()) / (npos + nneg); pr = lg.sigmoid() * valid; l_d = 1 - (2 * (pr * k).sum() + 1) / (pr.sum() + (k * valid).sum() + 1); hp = pos & (hm > 0); l_h = F.l1_loss(o[:, 1].float()[hp], hm[hp]) if hp.any() else lg.sum() * 0   # 損失は train_det2.py と同じ
        loss = l_b + l_d + 2 * l_h
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += [l_b.item(), l_d.item(), l_h.item()]
        if step % 500 == 0: print(f"step {step} bce {tl[0] / 500:.4f} dice {tl[1] / 500:.4f} h {tl[2] / 500:.4f} {step / (time.time() - t0):.1f} it/s {time.time() - t0:.0f} 秒", flush=True); tl[:] = 0
        if step % 2000 == 0 or step == STEPS: print(ev(), flush=True); torch.save(net.state_dict(), f"{out}/det.pt")
        if step >= STEPS: break
    net.eval().cpu(); torch.onnx.export(Export(net), torch.ones(1, 1, 640, 640), f"{out}/det.onnx", input_names=["image"], output_names=["map"], dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h2", 3: "w2"}}, opset_version=17, dynamo=False)
    print("DETDONE", round(time.time() - t0), "秒", flush=True)
