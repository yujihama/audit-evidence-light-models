"""領域特化モデル k1(前後の文脈で読み誤りを直す)の学習データを作る。行の画像を汎用の読み手 g3f に読ませ、字ごとに「候補の上位 4 つと確率」を取り出し、正解の字と並べる。
  規則(一/ー、O/0 の正規表現)や語の頻度表の代わりに、文脈から学習で直すためのデータ。字数が正解と同じ行だけを使う(字の入れ替わりだけを直す)。検証データは使わない。
usage: python build_fix.py OUT_PREFIX N   → OUT_PREFIX.K.pkl = [(候補 int16 [L, 4], 確率 uint8 [L, 4], 正解 int16 [L], 種類)]"""
import os, pickle, sys
import numpy as np, torch
import train_line3 as T
S = T.S; K = 4


def sample(rng, buf):
    k = rng.random()
    if T.TR_KEYS and k < 0.45:
        while not buf: buf.extend(T.real_lines(rng, T.TR_KEYS[int(rng.integers(len(T.TR_KEYS)))]))
        a, l = buf.pop(); src = 1
    else:
        a, l = S.line_sample_v3(rng); src = 0
        if rng.random() < 0.5: a = S.degrade(rng, a, float(rng.uniform(0.5, 1.0)))   # 読み誤りが出るよう、半分は強めに荒らす
    return a, l, src


class Stream(torch.utils.data.IterableDataset):
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(31000 + (wi.id if wi else 0)); buf = []; bk = {}
        while True:
            it = sample(rng, buf)
            if not it[1] or it[0].shape[0] != 32: continue
            k = (it[0].shape[1] + 63) // 64; bk.setdefault(k, []).append(it)
            if len(bk[k]) >= 96: b = bk.pop(k); x, labs, ws = T.collate([(a, l) for a, l, _ in b]); yield x, labs, ws, [s for _, _, s in b]


def lattice(p, w):
    """p: [NC, T] の確率、w: 行の幅 → (候補 [L, K], 確率 [L, K])。同じ字が続くコマを 1 字にまとめ、その中で一番自信のあるコマの上位 K 候補を取る。"""
    n = min(p.shape[1], (w + 1) // 2 + 1); am = p[:, :n].argmax(0); cand = []; prob = []; t = 0
    while t < n:
        c = am[t]; e = t
        while e + 1 < n and am[e + 1] == c: e += 1
        if c != 0:
            f = t + int(p[c, t:e + 1].argmax()); q = p[1:, f]; top = np.argpartition(-q, K)[:K]; top = top[np.argsort(-q[top])]; cand.append(top + 1); prob.append(q[top])
        t = e + 1
    return np.array(cand, np.int16).reshape(-1, K), np.round(np.array(prob).reshape(-1, K) * 255).astype(np.uint8)


if __name__ == "__main__":
    out, N = sys.argv[1], int(sys.argv[2]); dev = "cuda"; net = T.LineNet3(2.0, 192).to(dev); net.load_state_dict(torch.load("models/g3f/line.pt", map_location=dev)); net.eval(); dl = torch.utils.data.DataLoader(Stream(), batch_size=None, num_workers=10); rows = []; n = 0; shard = 0; st = np.zeros((2, 3))   # 種類ごとの(行、字数が合う行、そのうち誤りのある行)
    for x, labs, ws, srcs in dl:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): p = net(x.to(dev)).float().softmax(1).cpu().numpy()
        for i, (l, w, s) in enumerate(zip(labs, ws.tolist(), srcs)):
            c, q = lattice(p[i], w); st[s, 0] += 1
            if len(c) != len(l): continue
            y = np.array([S.C2I[ch] for ch in l], np.int16); st[s, 1] += 1; st[s, 2] += bool((c[:, 0] != y).any()); rows.append((c, q, y, s)); n += 1
        if len(rows) >= 50000 or n >= N: pickle.dump(rows, open(f"{out}.{shard}.pkl", "wb")); shard += 1; rows = []; print(n, "行 | 合成 / 実物の(行、字数が合う、うち誤りあり):", st.astype(int).tolist(), flush=True)
        if n >= N: break
    print("FIXDATA DONE", flush=True); os._exit(0)
