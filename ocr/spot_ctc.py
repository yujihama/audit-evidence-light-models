"""問いと画像を、文字起こしを介さずに直接照合する試作(検証データ C で採点)。
  行の画像を読み取りモデルに通すと、横 2 画素ごとに「各字である確率」が出る。ふつうの OCR はそこで一番確からしい字を1つに決めて文字列にするが、
  ここでは決めずに、問いの文字列(番号・日付・金額・名前)が「その行に書かれている確率」を直接計算する(CTC の部分一致。字 1 つあたりの確率の相乗平均を得点 0〜1 にする)。
  O と 0 のように決めきれない字でも、問いの側に合わせて当てられる。大文字と小文字は区別しない。
usage: python spot_ctc.py LINE.onnx(確率の元を返す版) DET.onnx OUT.pkl   → {ページ番号: {問いの表記: 得点}}"""
import pickle, sys, time
import pin
import numpy as np, cv2, onnxruntime as ort
sys.path.insert(0, "../rel")
import relcore as R
from ocr_pipe import LineDet, LineReader, crop, order
st = pickle.load(open("c_state_slim.pkl", "rb")); st["TXT"]["x"] = st["TXT"]["layer"]; T = R.tasks(st, "x"); chars = open(sys.argv[1].rsplit("/", 1)[0] + "/chars.txt", encoding="utf-8").read().rstrip("\n"); C2I = {c: i + 1 for i, c in enumerate(chars)}
so = ort.SessionOptions(); so.intra_op_num_threads = 8; sess = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"]); fast = LineReader(sys.argv[1].replace("line.onnx", "line_fast.onnx"), threads=8); det = LineDet(sys.argv[2], threads=8)


def classes(q):
    """問いの文字列 → 字ごとの「当ててよい字種の番号」の組(大文字・小文字、O と 0 のような同じ形の字は両方)。読めない字があれば None。"""
    out = []
    for ch in q:
        alt = {ch, ch.lower(), ch.upper()}; ids = [C2I[c] for c in alt if c in C2I]
        if not ids: return None
        out.append(ids)
    return out


def logprobs(cs, cols):
    """行の切り抜きの一覧 → 行ごとの log 確率 [T, 問いに出てくる字種だけ(cols の順)](幅の近い行をまとめて計算)。"""
    out = [None] * len(cs); o = np.argsort([c.shape[1] for c in cs], kind="stable")
    for s in range(0, len(o), 32):
        ids = o[s:s + 32]; w = (max(cs[i].shape[1] for i in ids) + 15) // 16 * 16; x = np.ones((len(ids), 1, 32, w), np.float32)
        for k, i in enumerate(ids): x[k, 0, :, :cs[i].shape[1]] = cs[i].astype(np.float32) / 255.0
        lg = sess.run(None, {"image": x})[0]; lg = lg - lg.max(1, keepdims=True); lp = lg - np.log(np.exp(lg).sum(1, keepdims=True)); Tn = lp.shape[2]
        for k, i in enumerate(ids): out[i] = np.ascontiguousarray(lp[k][cols, :min(Tn, (cs[i].shape[1] * Tn + w - 1) // w + 1)].T)
    return out


def spot(LP, lens, qc):
    """LP [行, T, 字種](短い行は -1e4 で埋めてある)、qc = 字ごとの字種番号の組 → 行ごとの得点(字 1 つあたりの確率の相乗平均)。部分一致: 行のどこから始まってどこで終わってもよい。"""
    L = len(qc); N, Tn, _ = LP.shape; E = np.stack([LP[:, :, ids].max(2) for ids in qc], 2); B = LP[:, :, 0]   # E [行, T, L]: その字の log 確率、B: 空白
    same = np.array([False] + [set(qc[l]) & set(qc[l - 1]) != set() for l in range(1, L)]); NEG = -1e4; ab = np.full((N, L + 1), NEG, np.float32); ac = np.full((N, L), NEG, np.float32); ab[:, 0] = 0.0; best = np.full(N, NEG, np.float32)   # ab[l] = l 字読み終えて空白にいる、ac[l] = l 番目の字の上にいる
    for t in range(Tn):
        prev_c = np.concatenate([np.full((N, 1), NEG, np.float32), ac[:, :-1]], 1); via_b = ab[:, :L]; skip = np.where(same[None], NEG, prev_c); nc = E[:, t] + np.maximum(np.maximum(ac, via_b), skip); nb = np.concatenate([ab[:, :1], np.maximum(ab[:, 1:], ac)], 1) + B[:, t:t + 1]; nb[:, 0] = 0.0   # 先頭はどこから始めてもよい
        ac, ab = nc, nb; best = np.maximum(best, ac[:, -1])
    return np.exp(best / L)


if __name__ == "__main__":
    out = {}; t0 = time.time()
    for tk in T:
        qs = {}
        for u in tk["units"]:
            for f in u["fields"]:
                for x in f[2]:
                    if len(x) >= 2 and x not in qs and classes(x): qs[x] = classes(x)
        cols = [0] + sorted({c for qc in qs.values() for ids in qc for c in ids}); pos = {c: k for k, c in enumerate(cols)}; qs = {x: [[pos[c] for c in ids] for ids in qc] for x, qc in qs.items()}   # 問いに出てくる字種の列だけを持つ(全字種だと 1 ページで数 GB になる)
        for p in tk["pages"]:
            i = p["i"]; g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); Q = det(g)
            if len(Q) == 0: out[i] = {}; continue
            bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); G = g
            if float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()): G = np.ascontiguousarray(np.rot90(g, 1)); Q = np.stack([order(np.stack([q[:, 1], g.shape[1] - 1 - q[:, 0]], 1)) for q in Q])
            cs = [c for c in (crop(G, q) for q in Q) if c is not None]
            if not cs: out[i] = {}; continue
            _, c1 = fast(cs); o = np.argsort([-c.shape[1] for c in cs], kind="stable"); pr = o[np.unique(np.linspace(0, len(o) - 1, min(24, len(o))).round().astype(int))].tolist(); _, c2 = fast([np.ascontiguousarray(cs[k][::-1, ::-1]) for k in pr])
            if (c2 - c1[pr]).mean() > 0.03 and (c2 > c1[pr]).mean() >= 0.6: cs = [np.ascontiguousarray(c[::-1, ::-1]) for c in cs]
            lps = logprobs(cs, cols); Tm = max(a.shape[0] for a in lps); LP = np.full((len(lps), Tm, lps[0].shape[1]), -1e4, np.float32)
            for k, a in enumerate(lps): LP[k, :a.shape[0]] = a
            LP[:, :, 0] = np.where(LP[:, :, 0] < -9e3, 0.0, LP[:, :, 0]); out[i] = {x: float(spot(LP, None, qc).max()) for x, qc in qs.items()}
        print(tk["area"], "ページ", len(tk["pages"]), "問いの表記", len(qs), round(time.time() - t0), "秒", flush=True)
    pickle.dump(out, open(sys.argv[3], "wb")); print("SPOTDONE")
