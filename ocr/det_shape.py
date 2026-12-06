"""行検出を学習し直したときの、枠の形の確かめ(管理簿 7-29 節)。読み取りは省く。検証データは採点にだけ使う。
  1) ふくらみ: python det_shape.py tall BASE=DET.onnx,NAME=DET.onnx[,…]
       検証データ C の、字のある枠(正解の語の中心が入る枠)で、BASE の枠に重なる NAME の枠の高さの比を出す(ノイズの見積もり 40 本以上 / 未満のページに分けて)。
       ノイズのあるページで行の核が太ると、枠が高くなって、読み違いが増える(3〜5 回目)。
  2) 乱れ:     python det_shape.py mess NAME [NAME …]      NAME = models/NAME/det.onnx
       自分で描いたページ(imggen/src。学習に使っていない番号 300 以上)と、それをしわ・水ぬれの見た目に変えたページで、枠の数・小さい枠(短い辺 10 画素未満)・傾いた枠(3 度より大きい)を数える。
       大きな字のページで、枠がかけらに分かれたり傾いたりしていないかを見る(8 回目)。"""
import glob, json, os, sys
import pin
import numpy as np, cv2
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))


def init(M):
    global DETS
    os.chdir(HERE); from ocr_pipe import LineDet
    DETS = {n: LineDet(p, threads=1, limit=2560) for n, p in M.items()}


def iou(P, G):
    p = np.concatenate([P.min(1), P.max(1)], 1); g = np.concatenate([G.min(1), G.max(1)], 1); iw = np.clip(np.minimum(p[:, None, 2], g[None, :, 2]) - np.maximum(p[:, None, 0], g[None, :, 0]), 0, None); ih = np.clip(np.minimum(p[:, None, 3], g[None, :, 3]) - np.maximum(p[:, None, 1], g[None, :, 1]), 0, None); it = iw * ih
    return it / (((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]))[:, None] + ((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))[None] - it)


def one(i):
    import wordeval as W
    g = cv2.imread(os.path.join(HERE, "cpages", "%04d.jpg" % i), 0); ws = [w for w in W.WORDS[i]["words"] if W.norm(w[4])]; C = np.array([[(w[0] + w[2]) / 2, (w[1] + w[3]) / 2] for w in ws], np.float32).reshape(-1, 2); Q = {n: d(g, up=1.5) for n, d in DETS.items()}; names = list(DETS); Q0 = Q[names[0]]; out = {}
    if not len(Q0) or not len(C): return i, out
    has = lambda q: bool(((C[:, 0] >= q[:, 0].min()) & (C[:, 0] <= q[:, 0].max()) & (C[:, 1] >= q[:, 1].min()) & (C[:, 1] <= q[:, 1].max())).any()); k0 = [j for j, q in enumerate(Q0) if has(q)]
    if not k0: return i, out
    A = Q0[k0]; h0 = np.minimum(np.linalg.norm(A[:, 1] - A[:, 0], axis=1), np.linalg.norm(A[:, 3] - A[:, 0], axis=1))
    for n in names[1:]:
        B = Q[n]
        if not len(B): out[n] = []; continue
        I = iou(A, B); j = I.argmax(1); ok = I.max(1) >= 0.4; h1 = np.minimum(np.linalg.norm(B[:, 1] - B[:, 0], axis=1), np.linalg.norm(B[:, 3] - B[:, 0], axis=1)); out[n] = (h1[j[ok]] / h0[ok]).tolist()
    return i, out


def mess(d, imgs, up):
    n = tiny = tilt = 0
    for g in imgs:
        Q = d(g, up=up); n += len(Q)
        if len(Q): a = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); b = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); tiny += int((np.minimum(a, b) < 10).sum()); v = Q[:, 1] - Q[:, 0]; ang = np.abs(np.degrees(np.arctan2(v[:, 1], v[:, 0]))); ang = np.minimum(ang, np.abs(90 - ang)); tilt += int(((ang > 3) & (np.maximum(a, b) > 30)).sum())
    return n, tiny, tilt


if __name__ == "__main__":
    if sys.argv[1] == "tall":
        M = dict(x.split("=") for x in sys.argv[2].split(",")); m = json.load(open(os.path.join(HERE, "results_w", "route", "call.mfeat.json"))); ids = [int(k[1:]) for k in m]; noisy = {int(k[1:]) for k in m if m[k] >= 40}
        with mp.Pool(12, initializer=init, initargs=(M,)) as p: R = dict(p.imap_unordered(one, ids, chunksize=2))
        for n in list(M)[1:]:
            for lab, sel in (("ノイズ 40 本以上", lambda i: i in noisy), ("40 本未満", lambda i: i not in noisy)):
                r = np.array([x for i in ids if sel(i) for x in R[i].get(n, [])]); print(f"{n} {lab}: 字のある枠 {len(r)} | 高さの比({list(M)[0]} = 1)中央 {np.median(r):.3f} 平均 {r.mean():.3f} 1.15 倍より高い枠 {100 * (r > 1.15).mean():.1f}% 1.3 倍より高い枠 {100 * (r > 1.3).mean():.1f}%")
    else:
        from ocr_pipe import LineDet
        rd = lambda f: cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE); num = lambda f: int(os.path.basename(f)[1:5]); G = [rd(f) for f in sorted(glob.glob(os.path.join(HERE, "..", "imggen", "src", "p*.png"))) if num(f) >= 300][::3]
        E = [rd(f) for f in sorted(glob.glob(os.path.join(HERE, "..", "imggen", "editj", "p*.jpg"))) if num(f) >= 300 and ("crumple" in f or "wet" in f)][::2]
        for m in sys.argv[2:]:
            d = LineDet(os.path.join(HERE, "models", m, "det.onnx"), threads=8, limit=2560, th=0.3); print(m, "きれい", len(G), "枚(枠, 小さい枠, 傾いた枠): 1.5 倍", mess(d, G, 1.5), "等倍", mess(d, G, 1.0), "| しわ・水ぬれ", len(E), "枚: 1.5 倍", mess(d, E, 1.5), flush=True)
