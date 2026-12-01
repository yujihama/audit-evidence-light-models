"""「読めたかどうかを当てるモデル」v3: 読みにくくしたページ(正解つき)の行を学習に加える。作りは v2 と同じ(行の画像 + g3f の読み + 2 人目 g1 の読み)。
  読みにくくしたページは、元ページの番号 0〜299 を学習、300〜399 を採点に使う(同じ元ページの見た目違いが両方に入らないようにする)。編集で字が書き換わった疑いのある行は外す。
usage: python train_ver3.py OLD_PREFIX GEN_ROWS.pkl OUT_DIR [EPOCHS=6]   (ONLY_GEN=1 で、読みにくくしたページだけで学習)"""
import collections, glob, os, pickle, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from train_ver import VerNet, Two, collate, batches, auc, catch, predict


def report(tag, y, dis, S):
    err = y == 0
    if err.sum() < 5 or y.sum() < 5: return
    r = float(dis.mean()); print(f"  {tag}: 行 {len(y)}、誤り {err.mean():.1%} | 食い違い: 要確認 {r:.1%} で拾える {(dis & err).sum() / err.sum():.1%}、残り {err[~dis].mean():.2%} | " + " | ".join(f"{nm}: AUC {auc(y, s):.3f}、同じ割合で拾える {catch(y, s, r)[0]:.1%}、残り {catch(y, s, r)[1]:.2%}" for nm, s in S), flush=True)


if __name__ == "__main__":
    pre, gen, out = sys.argv[1:4]; ep = int(sys.argv[4]) if len(sys.argv) > 4 else 6; os.makedirs(out, exist_ok=True); HERE = os.path.dirname(os.path.abspath(__file__)); rc = lambda m: open(os.path.join(HERE, "models", m, "chars.txt"), encoding="utf-8").read().rstrip("\n"); tw = Two(rc("g3f"), rc("g1")); nc = len(rc("g3f")) + 1
    G = pickle.load(open(gen, "rb"))["rows"]; nsus = sum(r["sus"] for r in G); G = [r for r in G if not r["sus"]]; mk = lambda r: (r["crop"], r["idx"], r["cf"], r["y"], 5) + tw(r["idx"], r["idx2"], r["cf2"]); gtr = [mk(r) for r in G if r["page"] < 300]; gte_meta = [r for r in G if r["page"] >= 300]; gte = [mk(r) for r in gte_meta]
    print("読みにくくしたページの行: 学習", len(gtr), "採点", len(gte), "書き換えの疑いで外した", nsus, "| 誤りの割合 学習", round(1 - np.mean([r[3] for r in gtr]), 3), "採点", round(1 - np.mean([r[3] for r in gte]), 3), flush=True)
    old = []
    if os.environ.get("ONLY_GEN") != "1":
        for f in sorted(glob.glob(pre + ".*.pkl"), key=lambda f: int(f.split(".")[-2])):
            part = pickle.load(open(f, "rb")); g = pickle.load(open(f.replace("tr.", "g1."), "rb")); old += [r + tw(r[1], i2, c2) for r, (i2, c2) in zip(part, g)]
    rep = int(os.environ.get("REP", 4)); tr = old + gtr * rep; dev = "cuda"; net = VerNet(nc, "full", True).to(dev); bs = 128; steps = ep * (len(tr) // bs); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps + 10, pct_start=0.05); rng = np.random.default_rng(1)
    y = np.array([r[3] for r in gte], np.float32); dis = np.array([r[7] == 0 for r in gte]); cmin = np.array([(r[2][r[1] > 0].min() / 255 if (r[1] > 0).any() else 0) for r in gte], np.float32); style = np.array([r["style"] for r in gte_meta]); hand = np.array([r["hand"] for r in gte_meta]); print("学習の行", len(tr), flush=True)
    for e in range(ep):
        net.train(); tot = 0; n = 0
        for b in batches(tr, bs, rng):
            if len(b) < 2: continue
            t = collate([tr[i] for i in b])
            with torch.autocast("cuda", dtype=torch.bfloat16): lg = net(*[v.to(dev) for v in t[:4] + t[6:]])
            loss = F.binary_cross_entropy_with_logits(lg.float(), t[4].to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sch.step(); tot += float(loss); n += 1
        p = predict(net, gte, dev); S = [("自信の最小", cmin), ("食い違い+自信", cmin - dis), ("v3", p)]; print(f"ep {e + 1} loss {tot / n:.4f}", flush=True); report("採点用の全体", y, dis, S); torch.save({"sd": net.state_dict(), "nc": nc, "mode": "full", "two": True}, f"{out}/ver.pt")
    m = style != "clean"; report("読みにくくしたページだけ", y[m], dis[m], [(a, s[m]) for a, s in S]); report("元のまま", y[~m], dis[~m], [(a, s[~m]) for a, s in S]); report("印字", y[~hand], dis[~hand], [(a, s[~hand]) for a, s in S]); report("手書き風", y[hand], dis[hand], [(a, s[hand]) for a, s in S])
    for st in sorted(set(style)): k = style == st; report(st, y[k], dis[k], [(a, s[k]) for a, s in S])
    np.save(f"{out}/gen_test.npy", np.stack([y, dis, cmin, p], 1)); print("VER3 DONE", flush=True)
