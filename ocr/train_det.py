"""自作の行検出モデルを学習する(GPU)。 usage: python train_det.py OUT_DIR [STEPS=40000] [BATCH=16] [WIDTH=1.0]
  学習データ = 合成ページ片(正確な正解)と、未ラベルの実物ページに教師(PP-OCRv5 server)が付けた箱(teach/prep.pkl。検証データのページは含まない)を半々。
  環境変数 REAL(既定 0.5)= 実物の割合。teach/prep.pkl が無ければ合成だけで学習する。ONNX(入力の縦横は可変、32 の倍数)に書き出す。"""
import os, pickle, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import ocrsynth as S, detsynth as D
from detnet import DetNet, Export, boxes_from_map
R = os.environ.get("DATA_ROOT", "../data"); SZ = 640; REAL = float(os.environ.get("REAL", 0.5))
TEACH = pickle.load(open("teach/prep.pkl", "rb")) if os.path.exists("teach/prep.pkl") else {}
KEYS = sorted(TEACH); VAL_KEYS = [k for i, k in enumerate(KEYS) if i % 40 == 0]; TR_KEYS = [k for i, k in enumerate(KEYS) if i % 40 != 0]


def real_sample(rng, key=None, size=SZ, aug=True):
    """実物ページから 1 片を切り出す → (画像, 行の四角形, 採点しない四角形)。"""
    key = key or TR_KEYS[int(rng.integers(len(TR_KEYS)))]; g = cv2.imdecode(np.fromfile(f"{R}/{key[0]}/{key[1]}", np.uint8), cv2.IMREAD_GRAYSCALE); Q = TEACH[key]["q"].copy(); h, w = g.shape
    s = 0.9 * float(np.exp(rng.uniform(np.log(0.55), np.log(1.4)))) if aug else 0.9; g = cv2.resize(g, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR); Q = Q * s; h, w = g.shape
    if aug and len(Q) and rng.random() < 0.7: c = Q[int(rng.integers(len(Q)))].mean(0); x0 = int(np.clip(c[0] - rng.uniform(0.1, 0.9) * size, 0, max(0, w - size))); y0 = int(np.clip(c[1] - rng.uniform(0.1, 0.9) * size, 0, max(0, h - size)))
    elif aug: x0 = int(rng.integers(0, max(1, w - size + 1))); y0 = int(rng.integers(0, max(1, h - size + 1)))
    else: x0 = max(0, (w - size) // 2); y0 = max(0, (h - size) // 2)
    a = np.full((size, size), 255, np.uint8); c = g[y0:y0 + size, x0:x0 + size]; a[:c.shape[0], :c.shape[1]] = c; Q = Q - [x0, y0]; lo = Q.min(1); hi = Q.max(1); area = np.maximum((hi - lo).prod(1), 1e-6); inside = (np.clip(np.minimum(hi, [c.shape[1], c.shape[0]]) - np.maximum(lo, 0), 0, None)).prod(1) / area
    keep = inside >= 0.92; cut = (inside > 0) & ~keep; I = Q[cut]; Q = Q[keep]
    if aug:
        if rng.random() < 0.4: a = S.degrade(rng, a, 0.6, th=20)
        if rng.random() < 0.02: a = 255 - a
        a, Q, I = D.rot90(rng, a, Q.astype(np.float32), I.astype(np.float32))
    return a, Q.astype(np.float32), I.astype(np.float32)


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed): self.seed = seed
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0))
        while True:
            a, Q, I = real_sample(rng) if (TR_KEYS and rng.random() < REAL) else D.page_sample(rng, SZ, SZ); k, ig, hm = D.rasterize(Q, I, SZ, SZ)
            yield torch.from_numpy(a.astype(np.float32) / 255.0)[None], torch.from_numpy(k), torch.from_numpy(ig), torch.from_numpy(hm)


def iou_match(P, G, th):
    """軸に平行な外接四角形どうしの重なり(IoU)で、予測と正解を1対1に対応づけた数。"""
    if len(P) == 0 or len(G) == 0: return 0
    p = np.concatenate([P.min(1), P.max(1)], 1); g = np.concatenate([G.min(1), G.max(1)], 1); iw = np.clip(np.minimum(p[:, None, 2], g[None, :, 2]) - np.maximum(p[:, None, 0], g[None, :, 0]), 0, None); ih = np.clip(np.minimum(p[:, None, 3], g[None, :, 3]) - np.maximum(p[:, None, 1], g[None, :, 1]), 0, None)
    inter = iw * ih; iou = inter / ((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]))[:, None].clip(1e-6) ; iou = inter / (((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]))[:, None] + ((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))[None] - inter).clip(1e-6)
    n = 0; used = set()
    for i in np.argsort(-iou.max(1)):
        j = int(np.argmax(iou[i]))
        if iou[i, j] >= th and j not in used: used.add(j); n += 1
    return n


def evaluate(net, val, dev):
    net.eval(); ex = Export(net); tp = npred = ngt = 0
    with torch.no_grad():
        for a, Q, _ in val:
            o = ex(torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].to(dev))[0].float().cpu().numpy(); P, _ = boxes_from_map(o[0], o[1], raw=True); Q = Q[(np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1) >= 4) & (np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1) >= 4)] if len(Q) else Q; tp += iou_match(P, Q, 0.5); npred += len(P); ngt += len(Q)
    net.train(); p = tp / max(npred, 1); r = tp / max(ngt, 1); return p, r, 2 * p * r / max(p + r, 1e-9)


if __name__ == "__main__":
    out = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40000; bs = int(sys.argv[3]) if len(sys.argv) > 3 else 16; width = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; os.makedirs(out, exist_ok=True); dev = "cuda"
    rng = np.random.default_rng(777); val_s = [D.page_sample(rng, SZ, SZ) for _ in range(80)]; val_r = [real_sample(rng, k, 960, aug=False) for k in VAL_KEYS[:120]]
    net = DetNet(width).to(dev); print("params", sum(p.numel() for p in net.parameters()), "実物ページ 学習", len(TR_KEYS), "確認", len(VAL_KEYS), "実物の割合", REAL if TR_KEYS else 0, flush=True)
    dl = torch.utils.data.DataLoader(Stream(3), batch_size=bs, num_workers=int(os.environ.get("WORKERS", 12)), persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = np.zeros(3)
    for step, (x, k, ig, hm) in enumerate(dl, 1):
        x, k, ig, hm = x.to(dev, non_blocking=True), k.to(dev, non_blocking=True).float(), ig.to(dev, non_blocking=True), hm.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16): o = net(x)
        lg = o[:, 0].float(); valid = ig == 0; pos = (k > 0) & valid; neg = (k == 0) & valid; bce = F.binary_cross_entropy_with_logits(lg, k, reduction="none"); npos = int(pos.sum()); nneg = min(int(neg.sum()), 3 * npos + 2000)
        l_b = (bce[pos].sum() + bce[neg].topk(nneg)[0].sum()) / (npos + nneg); pr = lg.sigmoid() * valid; l_d = 1 - (2 * (pr * k).sum() + 1) / (pr.sum() + (k * valid).sum() + 1); l_h = F.l1_loss(o[:, 1].float()[pos], hm[pos]) if npos else lg.sum() * 0   # 難しい背景だけを選んで平均する(背景が大多数なので)
        loss = l_b + l_d + 2 * l_h
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += [l_b.item(), l_d.item(), l_h.item()]
        if step % 500 == 0: print(f"step {step} bce {tl[0] / 500:.4f} dice {tl[1] / 500:.4f} h {tl[2] / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl[:] = 0
        if step % 4000 == 0 or step == steps:
            print("  合成の取り置き: 適合率 %.3f 再現率 %.3f F %.3f" % evaluate(net, val_s, dev), "| 実物(教師の箱との一致): 適合率 %.3f 再現率 %.3f F %.3f" % (evaluate(net, val_r, dev) if val_r else (0, 0, 0)), flush=True); torch.save(net.state_dict(), f"{out}/det.pt")
        if step >= steps: break
    net.eval().cpu(); torch.onnx.export(Export(net), torch.ones(1, 1, 640, 640), f"{out}/det.onnx", input_names=["image"], output_names=["map"], dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h2", 3: "w2"}}, opset_version=17, dynamo=False)
    print("DETDONE", flush=True)
