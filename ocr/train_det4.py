"""general の行検出を、ノイズを行として拾わないように学習し直す(GPU。管理簿 7-29 節。採用した教え方)。 usage: python train_det4.py DATA_DIR OUT_DIR [STEPS=6000] [BATCH=16]
  教え方: 「きれいな切り抜きを今の行検出(d5c_8k)に見せたときの出力」を正解にして、同じ切り抜きにノイズを重ねたもの・字を薄くしたものを生徒に見せる。
    きれいな切り抜き → 今と同じ出力(振る舞いを変えない)。ノイズが乗った切り抜き → ノイズがないときと同じ出力(ノイズの上には何も出さず、字は同じように出す)。
    生徒には、ノイズを重ねた側と、きれいな側の両方を毎回見せる(ANCHOR。きれいな側だけ 3 割混ぜる形の d6c では、統合報告書の縦書きが 92.15 → 89.85% に下がった)。
  枠を手本にして教え直すやり方(train_det3.py。1・2 回目の d6a・d6b)は、ノイズは拾わなくなったが、きれいなページでの出力まで動いた(統合報告書で読めた語 91.31 → 90.59%、縦書き 92.15 → 88.38%)。
  学習データ(検証データは使わない。部品は train_det3.py と同じ):
    (1) 公開の実ページ(DATA_DIR/u_*。ノイズ検知モデル n1 の見積もりが 20 本以上のページは除く)の切り抜き。手元の公開ページは長辺 1000 画素前後(約 85dpi)なので、
        150dpi のページを 1.5 倍にして読むときの字の大きさに合うように、1.2〜3.2 倍にする。ノイズは「1.5 倍に拡大する前」の大きさで重ねる。
    (2) 合成ページ(detsynth2.py)と、記号や 1 字だけのます目が並ぶ表(train_det3.tok_sample)。
        (1)(2) の 6 割に noisesynth.py のノイズ 1〜3 種類、4 分の 1 に「字を薄くする」を重ねる。正解は、重ねる前の切り抜きでの今の行検出の出力。
    (3) 画像編集のモデルで見た目だけ変えたページ(imggen/editj。番号 300 未満)。きれいな側と画素が合わないので、これだけは枠で教える(元のきれいなページでの枠の核 = 行、枠から離れた所 = 行ではない、枠のまわり = 採点しない)。
  出力 = OUT_DIR/det.onnx(d5c_8k と同じ使い方)。"""
import os, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import train_det3 as T3   # 学習データの部品(手本の読み込みも。引数は同じ並び)
from train_det3 import S, D, D2, NS, DetNet, Export, evaluate, extra, init_from_onnx, bn_eval, TEACH, TR_KEYS, VAL_KEYS, EKEYS, EDIT, SZ, LIMIT, UP, BASE, P_NOISE, P_FAINT, P_TOK, P_EDIT, P_REAL, data, out, STEPS, BS
LO, HI = float(os.environ.get("S_LO", 1.2)), float(os.environ.get("S_HI", 3.2)); ANCHOR = float(os.environ.get("ANCHOR", 1.0)); A_MSE = float(os.environ.get("A_MSE", 0.0)); HARD = os.environ.get("HARD", "1") == "1"; TH = 0.3; BAND = float(os.environ.get("BAND", 0.03)); T_HI = float(os.environ.get("T_HI", 0.6)); P_SRC = float(os.environ.get("P_SRC", 0.12))
SRC_KEYS = sorted(k for k in TEACH if k.startswith("src/") and int(k[5:9]) < 300)   # 自分で描いたきれいなページ(番号 300 以上は確かめ用に取っておく)   # ANCHOR: きれいな側を生徒にも見せて今の出力につなぎとめる項の重み(0 = 使わない。3 回目の d6c)


def turn(rng, xs):
    """まれに 90 度単位で回す・白黒を反転する(きれいな側とノイズの側を同じに)"""
    k = int(rng.choice([0, 1, 2, 3], p=[0.84, 0.06, 0.04, 0.06])); inv = rng.random() < 0.02
    return [np.ascontiguousarray(255 - np.rot90(x, -k) if inv else np.rot90(x, -k)) for x in xs]


def real_pair(rng, key=None, size=SZ, aug=True, noise=None):
    """実ページの切り抜き → (きれいな側, 生徒に見せる側)。ページの画素のまま切り出して、薄くする・ノイズを重ねる。そのあとで拡大する(読むときと同じ見え方)"""
    src = key is None and aug and len(SRC_KEYS) and rng.random() < P_SRC; key = key or (SRC_KEYS[int(rng.integers(len(SRC_KEYS)))] if src else TR_KEYS[int(rng.integers(len(TR_KEYS)))])
    g = cv2.imread(os.path.join(T3.HERE, "..", "imggen", key) if key.startswith("src/") else f"{data}/{key}", cv2.IMREAD_GRAYSCALE); Q = TEACH[key]; h, w = g.shape; r0 = min(1.0, LIMIT / max(h, w))
    s = r0 * (float(np.exp(rng.uniform(np.log(1.0), np.log(2.0)))) if src else float(np.exp(rng.uniform(np.log(LO), np.log(HI))))) if aug else r0 * UP; R = max(16, int(np.ceil(size / s)))   # 自分で描いたページは字が大きい(読むときの大きさに近い)ので、1〜2 倍
    if aug and len(Q) and rng.random() < 0.7: c = Q[int(rng.integers(len(Q)))].mean(0); x0 = int(np.clip(c[0] - rng.uniform(0.1, 0.9) * R, 0, max(0, w - R))); y0 = int(np.clip(c[1] - rng.uniform(0.1, 0.9) * R, 0, max(0, h - R)))
    elif aug: x0 = int(rng.integers(0, max(1, w - R + 1))); y0 = int(rng.integers(0, max(1, h - R + 1)))
    else: x0 = max(0, (w - R) // 2); y0 = max(0, (h - R) // 2)
    c = g[y0:y0 + R, x0:x0 + R]; a0 = np.full((R, R), int(np.percentile(c[::4, ::4], 90)) if c.size else 255, np.uint8); a0[:c.shape[0], :c.shape[1]] = c; a1 = a0; noise = (rng.random() < P_NOISE) if noise is None else noise
    u = (UP if rng.random() < 0.6 else float(rng.uniform(1.0, 1.6))) if aug else UP; m = max(16, int(round(size / u)))   # 読むときは、ページを u 倍(ふつう 1.5 倍)に拡大してから探す。ノイズは拡大する前の大きさ(m 画素)で重ねる
    if m != R: a0 = cv2.resize(a0, (m, m), interpolation=cv2.INTER_AREA if m < R else cv2.INTER_CUBIC)
    a1 = a0
    if aug and rng.random() < P_FAINT: a1 = T3.lighten(rng, a1)
    if noise: a1, _ = T3.add_noise(rng, a1)
    a0 = cv2.resize(a0, (size, size), interpolation=cv2.INTER_CUBIC); a1 = cv2.resize(a1, (size, size), interpolation=cv2.INTER_CUBIC)
    if aug and not noise and rng.random() < 0.3: a1 = S.degrade(rng, a1, 0.5, th=20)
    return turn(rng, [a0, a1]) if aug else [a0, a1]


def syn_pair(rng):
    up = rng.random() < 0.5; n = 448 if up else SZ; a0, Q, I = T3.tok_sample(rng, n) if rng.random() < P_TOK else D2.page_sample(rng, n, n); noise = rng.random() < P_NOISE
    if noise and rng.random() < 0.12: b, Q, I = NS.photo(rng, a0.astype(np.float32), Q, I); a0 = np.clip(b, 0, 255).astype(np.uint8)   # 机の上で撮った写真のゆがみは、きれいな側にもかける(形が同じでないと比べられない)
    a1 = T3.lighten(rng, a0) if rng.random() < P_FAINT else a0
    if noise: a1, _ = T3.add_noise(rng, a1)
    if up: a0 = cv2.resize(a0, (SZ, SZ), interpolation=cv2.INTER_CUBIC); a1 = cv2.resize(a1, (SZ, SZ), interpolation=cv2.INTER_CUBIC)
    return [a0, a1]


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed): self.seed = seed
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); cv2.setNumThreads(1); z = np.zeros((SZ // 2, SZ // 2), np.uint8); zf = np.zeros((SZ // 2, SZ // 2), np.float32); t = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0)[None]
        while True:
            u = rng.random()
            if u < P_EDIT: a, Q, I = T3.edit_sample(rng); k, ig, hm = T3.rasterize_t(Q, I, SZ, SZ); yield t(a), t(a), torch.from_numpy(k), torch.from_numpy(ig), torch.from_numpy(hm), torch.tensor(1.0)
            else: a0, a1 = real_pair(rng) if u < P_EDIT + P_REAL else syn_pair(rng); yield t(a1), t(a0), torch.from_numpy(z), torch.from_numpy(z), torch.from_numpy(zf), torch.tensor(0.0)


def parts(o, tgt, valid, hgt, dm):
    """損失の 3 つの部分(核の確率のずれ = 行と、はずれの大きい「行ではない」所の平均 / 重なり / 高さ)。tgt = 核の確率の正解(0〜1)。valid = 採点する所"""
    lg = o[:, 0].float(); pos = (tgt > 0.3) & valid; neg = (tgt <= 0.3) & valid
    bce = F.binary_cross_entropy_with_logits(lg, tgt, reduction="none") - F.binary_cross_entropy(tgt.clamp(1e-6, 1 - 1e-6), tgt, reduction="none")   # 正解(0〜1 の確率)とのずれ。正解どおりなら 0
    npos = int(pos.sum()); nneg = min(int(neg.sum()), 3 * npos + 2000); l_b = (bce[pos].sum() + bce[neg].topk(nneg)[0].sum()) / max(npos + nneg, 1); pr = lg.sigmoid() * valid * dm; l_d = 1 - (2 * (pr * tgt).sum() + 1) / (pr.sum() + (tgt * valid * dm).sum() + 1)   # 重なりの項は、枠で教える切り抜き(dm)だけ。確率が正解のとき(今の行検出の出力)に使うと、正解どおりでも 0 にならず、確率 0.3〜0.5 の所を 0 へ押して行を分断した(d6c・d6d)
    hp = pos & (hgt > 0) & (tgt > 0.5); l_h = F.l1_loss(o[:, 1].float()[hp], hgt[hp]) if hp.any() else lg.sum() * 0
    return l_b, l_d, l_h


if __name__ == "__main__":
    os.makedirs(out, exist_ok=True); dev = "cuda"; rng = np.random.default_rng(777); val_s = [D2.page_sample(rng, SZ, SZ) for _ in range(120)]; val_r = [T3.real_sample(rng, k, 960, aug=False, noise=False) for k in VAL_KEYS[:120]]; val_n = [T3.real_sample(rng, k, 960, aug=False, noise=True) for k in VAL_KEYS[:120]]
    import glob
    vk = sorted(os.path.basename(f) for f in glob.glob(os.path.join(EDIT, "p*.jpg")) if 300 <= int(os.path.basename(f)[1:5]) < 340 and os.path.basename(f)[:-4].split("_")[1] not in ("photo", "punch")); val_e = [T3.edit_sample(rng, k, 960, aug=False) for k in vk]
    net = DetNet(1.0); tea = DetNet(1.0); LR = float(os.environ.get("LR", 3e-4)); print("今の行検出 %s の重みから始める。元の ONNX との出力の差の最大 %.2e" % (BASE, init_from_onnx(net, BASE)), flush=True); init_from_onnx(tea, BASE); tea = tea.to(dev).eval(); net = net.to(dev).train(); bn_eval(net)
    for p in tea.parameters(): p.requires_grad_(False)
    print("実ページ 学習", len(TR_KEYS), "確認", len(VAL_KEYS), "見た目を変えたページ", len(EKEYS), "| 割合 実", P_REAL, "見た目", P_EDIT, "ノイズ", P_NOISE, "薄く", P_FAINT, "記号の表", P_TOK, "大きさ", LO, "〜", HI, "つなぎとめ", ANCHOR, A_MSE, "しきい値で分けた正解", HARD, T_HI, "自分で描いたページ", len(SRC_KEYS), P_SRC, "| STEPS", STEPS, "BS", BS, "LR", LR, flush=True)
    def ev():
        s = "  合成の取り置き: 適合率 %.3f 再現率 %.3f F %.3f" % evaluate(net, val_s, dev) + " | 実ページ(手本との一致): 適合率 %.3f 再現率 %.3f F %.3f" % evaluate(net, val_r, dev) + "\n  実ページにノイズ: 適合率 %.3f 再現率 %.3f F %.3f" % evaluate(net, val_n, dev) + "、手本にない枠 %d(ノイズなしでは %d)" % (extra(net, val_n, dev), extra(net, val_r, dev))
        s += " | 見た目を変えたページ %d 片: 適合率 %.3f 再現率 %.3f F %.3f" % ((len(val_e),) + evaluate(net, val_e, dev)) + "、手本にない枠 %d" % extra(net, val_e, dev); bn_eval(net); return s
    print("学習の前(1.5 倍の大きさ):\n" + ev(), flush=True)
    dl = torch.utils.data.DataLoader(Stream(3), batch_size=BS, num_workers=int(os.environ.get("WORKERS", 10)), persistent_workers=True, prefetch_factor=4, multiprocessing_context="spawn")
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = np.zeros(3)
    for step, (x, x0, k, ig, hm, fl) in enumerate(dl, 1):
        x, x0, k, ig, hm, fl = x.to(dev, non_blocking=True), x0.to(dev, non_blocking=True), k.to(dev).float(), ig.to(dev), hm.to(dev), fl.to(dev)[:, None, None] > 0.5
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): to = tea(x0)
        with torch.autocast("cuda", dtype=torch.float16): oo = net(torch.cat([x, x0]) if ANCHOR else x)
        o = oo[:len(x)]; pt = to[:, 0].float().sigmoid(); ht = to[:, 1].float(); weak = torch.zeros_like(pt, dtype=torch.bool)
        if HARD:   # 0.3 を超えるかたまりのうち、どこかで T_HI を超えるもの(今の行検出がはっきり行と見ているもの)だけを「行の核」(1)にする。弱いだけのかたまり(大きな字の内側のかけらなど)は、今の出力の確率のまま教える(8 回目の d6h は、これも 1 にして、大きな字のページで枠が乱れた)
            m = pt > TH; st = (pt > T_HI).float()
            for _ in range(48): st = F.max_pool2d(st[:, None], 3, 1, 1)[:, 0] * m
            weak = m & (st < 0.5); pt = torch.where(weak, pt, m.float())   # HARD: 今の行検出の出力を、読むときのしきい値(0.3)で「行の核 / 核でない」に分けたものを正解にする(境目をはっきり覚えさせる。確率のまま教えると、境目がぶれて行が切れたり、ノイズのあるページで核が太くなった)
        l_b, l_d, l_h = parts(o, torch.where(fl, k, pt), (ig == 0) | ~fl, torch.where(fl, hm, ht), (fl | HARD) & ~(weak & ~fl)); loss = l_b + l_d + 2 * l_h
        if ANCHOR:
            o0 = oo[len(x):]; a_b, a_d, a_h = parts(o0, pt, ~fl.expand_as(pt), ht, (~fl & HARD) & ~weak); keep = (~fl).expand_as(pt) & (pt > BAND) & (pt < 1 - BAND); a_m = ((o0[:, 0].float() - to[:, 0].float()) ** 2)[keep].mean() if A_MSE and keep.any() else loss * 0   # 今の行検出の確率が中間(BAND〜1−BAND)の画素で、核の出力(確率に直す前の値)を今の行検出に合わせる。0.3 のまわりの小さなずれで行がつながる・切れるので、そこを強くつなぎとめる。全部の画素でつなぎとめる(d6f)と、地の部分まで固定されて、ノイズを拾う枠が減らなかった
            loss = loss + ANCHOR * (a_b + a_d + 2 * a_h) + A_MSE * a_m; l_h = a_b + a_d   # きれいな側を生徒にも見せて、今の出力につなぎとめる(記録の 3 つ目の欄は、この項の値)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += [l_b.item(), l_d.item(), l_h.item()]
        if step % 500 == 0: print(f"step {step} bce {tl[0] / 500:.4f} dice {tl[1] / 500:.4f} h {tl[2] / 500:.4f} {step / (time.time() - t0):.1f} it/s {time.time() - t0:.0f} 秒", flush=True); tl[:] = 0
        if step % 2000 == 0 or step == STEPS: print(ev(), flush=True); torch.save(net.state_dict(), f"{out}/det.pt")
        if step >= STEPS: break
    net.eval().cpu(); torch.onnx.export(Export(net), torch.ones(1, 1, 640, 640), f"{out}/det.onnx", input_names=["image"], output_names=["map"], dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h2", 3: "w2"}}, opset_version=17, dynamo=False)
    print("DETDONE", round(time.time() - t0), "秒", flush=True)
