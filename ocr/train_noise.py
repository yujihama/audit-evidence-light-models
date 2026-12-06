"""ノイズ検知モデルを学習する(GPU。管理簿 7-28 節)。学習に使うのは合成ページだけ(noisesynth.py)。
  入力: ページの画像(白黒、長辺を LIM = 1792 画素までに縮めたもの)。出力: 32 画素のます目ごとの「general が余計な行を出す数」(4 本で頭打ち、0〜1)。
  ページの点数 = ます目の合計 × 4 ≒ general で読んだときに、字のない場所に出る行の数(の見積もり)。
  usage: python train_noise.py DATA_DIR[,DATA_DIR…] OUT_DIR [STEPS=12000] [WIDTH=1.0]   → OUT_DIR/noise.pt、noise.onnx、log.txt(検証用ページでの当たり具合)
         python train_noise.py export OUT_DIR DATA_DIR[,…]                           → 学習済みの noise.pt から ONNX を書き直し、検証用ページの当たり具合を出す
  DATA_DIR: noisesynth.py gen + label で作った合成ページ(1 つ目のフォルダの最後の 600 ページを検証用に取り置く)。
            名前が pNNNN_見た目 のフォルダ(字を自分で描いて見た目だけ変えたページ。noisesynth.py label_edit)は、元ページの番号 300 未満を学習に(3 回ずつ)、300 以上を検証用にする。"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
LIM = 1792; CELL = 32; CAP = 4.0; CROP = 512; SMOOTH = 1.0; POSW = 1.0; LAMBDA = 0.3   # POSW: 余計な行のあるます目を重く教える倍率(1 = 使わない。使うと出力が大きめになるので、logit から log(POSW) を引いて戻す)。LAMBDA: 切り抜きごとの本数の合計(対数)を合わせる項の重み


class NoiseNet(nn.Module):
    def __init__(self, width=1.0):
        super().__init__(); c = [max(8, int(round(v * width / 4)) * 4) for v in (12, 24, 40, 64, 96)]
        def blk(i, o, k, s): return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.body = nn.Sequential(blk(1, c[0], 5, 2), blk(c[0], c[1], 3, 2), blk(c[1], c[2], 3, 2), blk(c[2], c[3], 3, 2), blk(c[3], c[4], 3, 2), blk(c[4], c[4], 3, 1)); self.head = nn.Conv2d(c[4], 1, 1)

    def forward(self, x): return self.head(self.body(x))   # [B, 1, H/32, W/32] の logit


class Export(nn.Module):
    """画像 [1, 1, H, W](0〜255 の float。H・W は 32 の倍数)→ ます目ごとの値 [H/32, W/32](0〜1)"""
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, image): return torch.sigmoid(self.net(image / 255.0) - float(np.log(POSW)))[0, 0]


def scale_of(h, w): return min(1.0, LIM / max(h, w))


def prep(g, s=None):
    """ページ画像(白黒 uint8)→ モデルに入れる大きさの画像(32 の倍数に、端の画素で埋める)と、縮めた倍率"""
    h, w = g.shape; s = scale_of(h, w) if s is None else s
    if s != 1.0: g = cv2.resize(g, (max(32, int(round(w * s))), max(32, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    h, w = g.shape; return cv2.copyMakeBorder(g, 0, (-h) % CELL, 0, (-w) % CELL, cv2.BORDER_REPLICATE), s


def target(junk, s, H, W, ox=0, oy=0):
    t = np.zeros((H // CELL, W // CELL), np.float32)
    for x, y in junk:
        i, j = int((y * s - oy) // CELL), int((x * s - ox) // CELL)
        if 0 <= i < t.shape[0] and 0 <= j < t.shape[1]: t[i, j] += 1
    return np.minimum(cv2.GaussianBlur(t, (0, 0), SMOOTH) if SMOOTH else t, CAP) / CAP   # 余計な行がどの点に付くかは偶然に近いので、まわりのます目にならして「密度」として教える


def load_sample(args):
    buf, junk, seed, k = args; rng = np.random.default_rng(seed); g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE); h, w = g.shape; s = scale_of(h, w) * rng.uniform(0.8, 1.0)
    g = cv2.resize(g, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA); h, w = g.shape; X = []; T = []; N = []
    if h < CROP or w < CROP: g = cv2.copyMakeBorder(g, 0, max(0, CROP - h), 0, max(0, CROP - w), cv2.BORDER_REPLICATE); h, w = g.shape
    for _ in range(k):
        oy, ox = int(rng.integers(0, h - CROP + 1)), int(rng.integers(0, w - CROP + 1)); c = g[oy:oy + CROP, ox:ox + CROP]
        if rng.random() < 0.3: c = np.clip(c.astype(np.float32) * rng.uniform(0.8, 1.1) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)   # 明るさの揺れ
        X.append(c); T.append(target(junk, s, CROP, CROP, ox, oy)); N.append(sum(1 for x, y in junk if ox <= x * s < ox + CROP and oy <= y * s < oy + CROP))
    return np.stack(X), np.stack(T), np.array(N, np.float32)


def auc(score, y):
    o = np.argsort(score); r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1); p = y.sum(); n = len(y) - p
    return float((r[y].sum() - p * (p + 1) / 2) / max(p * n, 1))


@torch.no_grad()
def page_scores(net, items, dev):
    net.eval(); out = []
    for buf, junk in items:
        g, s = prep(cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)); x = torch.from_numpy(g)[None, None].float().to(dev) / 255.0
        out.append(float(torch.sigmoid(net(x) - float(np.log(POSW))).sum()) * CAP)
    net.train(); return np.array(out)


def load_sets(dirs):
    """→ (学習 [(JPEG, 余計な行の位置)], {検証の組の名前: ([(JPEG, 位置)], 本数の配列, 名前の一覧)})"""
    TR = []; VA = {}
    for n, d in enumerate(dirs):
        L = json.load(open(os.path.join(d, "labels.general.json"))); names = sorted(k for k, v in L.items() if not v.get("err")); item = lambda k, d=d, L=L: (np.fromfile(os.path.join(d, k + ".jpg"), np.uint8), L[k]["junk"])
        if names[0].startswith("p") and "_" in names[0]: tr = [k for k in names if int(k[1:5]) < 300]; va = [k for k in names if int(k[1:5]) >= 300]; TR += [item(k) for k in tr] * 3; key = "見た目を変えたページ"
        else: nv = 600 if n == 0 else 0; tr = names[:len(names) - nv]; va = names[len(names) - nv:]; TR += [item(k) for k in tr]; key = "合成ページ"
        if va: VA[key] = ([item(k) for k in va], np.array([len(L[k]["junk"]) for k in va]), va)
    return TR, VA


def report(net, VA, dev, full=False):
    out = {}; lines = []
    for key, (items, jv, names) in VA.items():
        sc = page_scores(net, items, dev); out[key] = {"score": sc.tolist(), "junk": jv.tolist(), "names": names}; a40 = auc(sc, jv >= 40); rho = float(np.corrcoef(np.log1p(sc), np.log1p(jv))[0, 1]); out[key]["m"] = a40 + rho
        lines.append(f"{key} {len(jv)} ページ: AUC(40 本以上) {a40:.4f} AUC(10 本以上) {auc(sc, jv >= 10):.4f} 対数の相関 {rho:.3f} 点数の合計 / 本数の合計 {sc.sum() / max(jv.sum(), 1):.2f}")
        if full:
            for th in (10, 20, 30, 40, 60, 100): p = sc >= th; lines.append(f"    点数 {th:3d} 以上: 40 本以上 {(jv >= 40).sum()} ページのうち {(p & (jv >= 40)).sum()}、10 本未満 {(jv < 10).sum()} ページのうち {(p & (jv < 10)).sum()}、当たり {100 * (p == (jv >= 40)).mean():.1f}%")
    return out, lines


def export(net, out): torch.onnx.export(Export(net), torch.zeros(1, 1, 256, 320), os.path.join(out, "noise.onnx"), input_names=["image"], output_names=["junk"], dynamic_axes={"image": {2: "h", 3: "w"}, "junk": {0: "gh", 1: "gw"}}, opset_version=17, dynamo=False)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if sys.argv[1] == "export":
        out = sys.argv[2]; ck = torch.load(os.path.join(out, "noise.pt"), map_location="cpu"); net = NoiseNet(ck["width"]); net.load_state_dict(ck["sd"]); net.eval(); export(net, out)
        if len(sys.argv) > 3: r, lines = report(net.to(dev), load_sets(sys.argv[3].split(","))[1], dev, True); json.dump(r, open(os.path.join(out, "val.json"), "w")); print("\n".join(lines))
        sys.exit()
    data, out = sys.argv[1:3]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 12000; width = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; os.makedirs(out, exist_ok=True); t0 = time.time(); TR, VA = load_sets(data.split(",")); log = open(os.path.join(out, "log.txt"), "a", encoding="utf-8")
    def say(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
    say(f"学習 {len(TR)} ページ(重ねて数えたもの)、検証 " + "、".join(f"{k} {len(v[1])} ページ(40 本以上 {(v[1] >= 40).sum()})" for k, v in VA.items()) + f"、読み込み {time.time() - t0:.0f} 秒")
    net = NoiseNet(width).to(dev); say("重みの数", sum(p.numel() for p in net.parameters())); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
    PW = torch.tensor(POSW, device=dev); BIAS = float(np.log(POSW)); rng = np.random.default_rng(0); pool = ThreadPoolExecutor(12); NI, K = 16, 2; best = -1; run = 0.0
    def submit(): ids = rng.integers(0, len(TR), NI); return [pool.submit(load_sample, (TR[i][0], TR[i][1], int(rng.integers(1 << 31)), K)) for i in ids]
    pend = submit()
    for step in range(1, steps + 1):
        cur, pend = pend, submit(); R = [f.result() for f in cur]; x = torch.from_numpy(np.concatenate([r[0] for r in R]))[:, None].float().to(dev) / 255.0; t = torch.from_numpy(np.concatenate([r[1] for r in R]))[:, None].to(dev); cnt = torch.from_numpy(np.concatenate([r[2] for r in R])).to(dev); y = net(x)
        loss = F.binary_cross_entropy_with_logits(y, t, pos_weight=PW) + LAMBDA * F.smooth_l1_loss(torch.log1p(CAP * torch.sigmoid(y - BIAS).sum((1, 2, 3))), torch.log1p(cnt)); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sched.step(); run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()   # 混合精度は使わない(小さいモデルなので速さは足りる。使うと学習が進まなかった)
        if step % 1000 == 0 or step == steps:
            r, lines = report(net, VA, dev); m = sum(v["m"] for v in r.values()); say(f"step {step} loss {run:.4f} {time.time() - t0:.0f} 秒\n  " + "\n  ".join(lines))
            if m > best: best = m; torch.save({"sd": net.state_dict(), "width": width, "lim": LIM}, os.path.join(out, "noise.pt"))
    ck = torch.load(os.path.join(out, "noise.pt"), map_location="cpu"); net = NoiseNet(ck["width"]); net.load_state_dict(ck["sd"]); net.eval(); export(net, out)
    r, lines = report(net.to(dev), VA, dev, True); json.dump(r, open(os.path.join(out, "val.json"), "w")); say("\n".join(lines)); say("ONNX を書きました", os.path.join(out, "noise.onnx"))
