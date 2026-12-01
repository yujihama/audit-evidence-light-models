"""文脈で直すモデル k1 の効果を、検証データ C で測る。4 通りを比べる: 何もしない / 今の規則(fix_kana、fix_o0)/ k1 だけ / k1 + 規則。
usage: python eval_fix.py DET.onnx LINE.onnx(確率の元を返す方) FIX.pt OUT_PREFIX   (TH = 直すときの確信のしきい値、既定 0.7)"""
import json, os, sys
import pin
import numpy as np, cv2, torch, onnxruntime as ort
import wordeval as W
from ocr_pipe import LineDet, read_page, fix_kana, fix_o0
from train_fix import FixNet, K
det = LineDet(sys.argv[1]); so = ort.SessionOptions(); so.intra_op_num_threads = 4; sess = ort.InferenceSession(sys.argv[2], so, providers=["CPUExecutionProvider"]); chars = open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "chars.txt"), encoding="utf-8").read().rstrip("\n")
ck = torch.load(sys.argv[3], map_location="cpu"); net = FixNet(ck["nc"]); net.load_state_dict(ck["sd"]); net.eval(); out = sys.argv[4]; TH = float(os.environ.get("TH", 0.7)); torch.set_num_threads(4)


def lattice(p, w):
    n = min(p.shape[1], (w + 1) // 2 + 1); am = p[:, :n].argmax(0); cand = []; prob = []; t = 0
    while t < n:
        c = am[t]; e = t
        while e + 1 < n and am[e + 1] == c: e += 1
        if c != 0: f = t + int(p[c, t:e + 1].argmax()); q = p[1:, f]; top = np.argpartition(-q, K)[:K]; top = top[np.argsort(-q[top])]; cand.append(top + 1); prob.append(q[top])
        t = e + 1
    return np.array(cand, np.int64).reshape(-1, K), np.array(prob, np.float32).reshape(-1, K)


class Reader:
    def __init__(self): self.mode = "rule"; self.cache = None; self.n = [0, 0]   # 字、k1 が変えた字
    def raw(self, cs):
        """→ [(候補, 確率)]"""
        outp = [None] * len(cs); o = np.argsort([c.shape[1] for c in cs], kind="stable")
        for s in range(0, len(o), 32):
            ids = o[s:s + 32]; w = (max(cs[i].shape[1] for i in ids) + 15) // 16 * 16; x = np.ones((len(ids), 1, 32, w), np.float32)
            for k, i in enumerate(ids): x[k, 0, :, :cs[i].shape[1]] = cs[i].astype(np.float32) / 255.0
            lg = sess.run(None, {"image": x})[0]; e = np.exp(lg - lg.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
            for k, i in enumerate(ids): outp[i] = lattice(p[k], cs[i].shape[1])
        return outp

    def __call__(self, cs):
        key = (len(cs), sum(int(c[0, 0]) + c.shape[1] for c in cs))
        if key not in self.cache:
            lat = self.raw(cs); fixed = [l[0][:, 0].copy() for l in lat]; ks = [k for k, l in enumerate(lat) if len(l[0])]
            for s in range(0, len(ks), 128):
                b = ks[s:s + 128]; L = max(len(lat[k][0]) for k in b); c = np.zeros((len(b), L, K), np.int64); p = np.zeros((len(b), L, K), np.float32); m = np.zeros((len(b), L), bool)
                for j, k in enumerate(b): n = len(lat[k][0]); c[j, :n] = lat[k][0]; p[j, :n] = lat[k][1]; m[j, :n] = True
                with torch.no_grad(): pr = net(torch.from_numpy(c), torch.from_numpy(p), torch.from_numpy(m)).softmax(2); q, a = pr.max(2); q = q.numpy(); a = a.numpy()
                for j, k in enumerate(b): n = len(lat[k][0]); ch = (q[j, :n] > TH) & (a[j, :n] != fixed[k]) & (a[j, :n] > 0); self.n[0] += n; self.n[1] += int(ch.sum()); fixed[k] = np.where(ch, a[j, :n], fixed[k])
            self.cache[key] = (lat, fixed)
        lat, fixed = self.cache[key]; ids = fixed if self.mode.startswith("k1") else [l[0][:, 0] for l in lat]; t = ["".join(chars[i - 1] for i in r) for r in ids]
        if self.mode in ("rule", "k1+rule"): t = [fix_o0(fix_kana(s)) for s in t]
        return t, np.array([float(l[1][:, 0].mean()) if len(l[0]) else 0.0 for l in lat])


rd = Reader(); modes = ("none", "rule", "k1", "k1+rule"); res = {m: {} for m in modes}
for i in sorted(W.WORDS):
    im = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); Q = det(im); rd.cache = {}
    for m in modes: rd.mode = m; res[m][i] = read_page(im, Q, rd)
print("しきい値", TH)
for m in modes: json.dump(res[m], open(f"{out}.{m}.json", "w", encoding="utf-8"), ensure_ascii=False); print("==", m); W.evaluate(res[m])
