"""領域特化の読み手 h1(読みにくいページの専門)を学習する。汎用の読み手 g3f から始めて、読みにくくしたページの行(正解つき、元ページ 0〜299)を混ぜて鍛え直す。
  採点は、学習に使っていない元ページ(300〜399)の読みにくい行で、g3f と比べる。検証データは使わない。 usage: python train_hard.py HARD_ROWS.pkl OUT_DIR [STEPS=8000]"""
import collections, os, pickle, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import train_line3 as T
from rapidfuzz.distance import Levenshtein
S = T.S; HARD = None; MIX = float(os.environ.get("MIX", 0.45))


def hard():
    global HARD
    if HARD is None: HARD = [r for r in pickle.load(open(os.environ["HARD_PKL"], "rb")) if r[0] < 300 and S.ctc_len(r[4]) * 2 <= r[3].shape[1] - 2]
    return HARD


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed, bs): self.seed = seed; self.bs = bs
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0)); buf = []; bk = {}; H = hard()
        while True:
            k = rng.random()
            if k < MIX: r = H[int(rng.integers(len(H)))]; it = (r[3], r[4])
            elif T.TR_KEYS and k < MIX + (1 - MIX) * T.REAL:
                while not buf: buf = T.real_lines(rng, T.TR_KEYS[int(rng.integers(len(T.TR_KEYS)))])
                it = buf.pop()
            else: it = S.line_sample_v3(rng)
            k = (it[0].shape[1] + 63) // 64; bk.setdefault(k, []).append(it)
            if len(bk[k]) >= min(384, max(24, self.bs * 5 // k)): yield T.collate(bk.pop(k))


def by_style(net, rows, dev):
    """→ {見た目: (行の数, 完全一致)}、全体の完全一致"""
    net.eval(); ok = collections.defaultdict(lambda: [0, 0])
    with torch.no_grad():
        for i in range(0, len(rows), 150):
            b = rows[i:i + 150]; x, labs, ws = T.collate([(r[3], r[4]) for r in b])
            for p, r in zip(T.decode(net(x.to(dev)).float(), ws), b): s = ok[r[1]]; s[0] += 1; s[1] += p == r[4]; s = ok["全体/" + ("手書き風" if r[2] else "印字")]; s[0] += 1; s[1] += p == r[4]
    net.train(); return {k: (v[0], round(v[1] / v[0], 3)) for k, v in sorted(ok.items())}


if __name__ == "__main__":
    os.environ["HARD_PKL"] = os.path.abspath(sys.argv[1]); out = sys.argv[2]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 8000; bs = 160; os.makedirs(out, exist_ok=True); dev = "cuda"; rng = np.random.default_rng(12345)
    test = [r for r in pickle.load(open(sys.argv[1], "rb")) if r[0] >= 300]; val_r = [x for k in T.VAL_KEYS for x in T.real_lines(rng, k, 30, aug=False)][:4000]; open(f"{out}/chars.txt", "w", encoding="utf-8").write(S.CHARS); net = T.LineNet3(2.0, 192).to(dev); net.load_state_dict(torch.load("models/g3f/line.pt", map_location=dev))
    print("読みにくい行: 学習", len(hard()), "採点", len(test), flush=True); print("  汎用 g3f:", by_style(net, test, dev), "| 実物(教師との一致)", T.evaluate(net, val_r, dev), flush=True)
    dl = torch.utils.data.DataLoader(Stream(11, bs), batch_size=None, num_workers=10, persistent_workers=True, prefetch_factor=3); lr = float(os.environ.get("LR", 5e-4)); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05); scaler = torch.amp.GradScaler(); t0 = time.time(); tl = 0.0
    for step, (x, labs, ws) in enumerate(dl, 1):
        x = x.to(dev, non_blocking=True); tgt = torch.tensor([S.C2I[c] for l in labs for c in l]); tlen = torch.tensor([len(l) for l in labs])
        with torch.autocast("cuda", dtype=torch.float16): lg = net(x)
        lp = lg.float().log_softmax(1).permute(2, 0, 1); loss = F.ctc_loss(lp, tgt, torch.clamp((ws + 1) // 2, max=lp.shape[0]), tlen, zero_infinity=True)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        if step % 500 == 0: print(f"step {step} loss {tl / 500:.4f} {step / (time.time() - t0):.1f} it/s", flush=True); tl = 0.0
        if step % 2000 == 0 or step == steps: print("  専門 h1:", by_style(net, test, dev), "| 実物(教師との一致)", T.evaluate(net, val_r, dev), flush=True); torch.save(net.state_dict(), f"{out}/line.pt")
        if step >= steps: break
    net.eval().cpu(); dyn = {"image": {0: "b", 3: "w"}}
    torch.onnx.export(net, torch.ones(1, 1, 32, 320), f"{out}/line.onnx", input_names=["image"], output_names=["logits"], dynamic_axes={**dyn, "logits": {0: "b", 2: "t"}}, opset_version=17, dynamo=False)
    torch.onnx.export(T.Fast(net), torch.ones(1, 1, 32, 320), f"{out}/line_fast.onnx", input_names=["image"], output_names=["idx", "conf"], dynamic_axes={**dyn, "idx": {0: "b", 1: "t"}, "conf": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
    print("HARDTRAIN DONE", flush=True); os._exit(0)
