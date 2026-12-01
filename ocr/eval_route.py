"""専門モデルの組み合わせを測る: 汎用 g3f で読み、v3(読めたかを当てる)の点数が低い行だけ、読みにくいページ専門の h1 で読み直す。
  (1) 検証データ C の読めた語の割合、(2) 読みにくくしたページの行(学習に使っていない元ページ 300〜399)の完全一致、をしきい値ごとに出す。
usage: python eval_route.py DET.onnx G3F_FAST.onnx G1_FAST.onnx H1_FAST.onnx VER.pt HARD_ROWS.pkl"""
import collections, os, pickle, sys
import pin
import numpy as np, cv2, torch, onnxruntime as ort
import wordeval as W
import ocrsynth as S
from ocr_pipe import LineDet, read_page, fix_kana, fix_o0
from train_ver import VerNet, Two, collate
det = LineDet(sys.argv[1]); TAUS = (0.0, 0.3, 0.5, 0.7, 0.9, 1.01)   # 0 = g3f だけ、1.01 = 全部 h1


def load(f): so = ort.SessionOptions(); so.intra_op_num_threads = 4; return ort.InferenceSession(f, so, providers=["CPUExecutionProvider"]), open(os.path.join(os.path.dirname(os.path.abspath(f)), "chars.txt"), encoding="utf-8").read().rstrip("\n")


R1 = load(sys.argv[2]); R2 = load(sys.argv[3]); RH = load(sys.argv[4]); tw = Two(R1[1], R2[1]); ck = torch.load(sys.argv[5], map_location="cpu"); net = VerNet(ck["nc"], ck["mode"], ck.get("two", False)); net.load_state_dict(ck["sd"]); net.eval(); torch.set_num_threads(4)


def read_raw(cs, rd):
    sess, chars = rd; out = [None] * len(cs); o = np.argsort([c.shape[1] for c in cs], kind="stable")
    for s in range(0, len(o), 32):
        ids = o[s:s + 32]; w = (max(cs[i].shape[1] for i in ids) + 15) // 16 * 16; x = np.ones((len(ids), 1, 32, w), np.float32)
        for k, i in enumerate(ids): x[k, 0, :, :cs[i].shape[1]] = cs[i].astype(np.float32) / 255.0
        idx, conf = sess.run(None, {"image": x}); T = idx.shape[1]
        for k, i in enumerate(ids):
            m = min(T, (cs[i].shape[1] * T + w - 1) // w + 1); row = idx[k, :m]; t = []; p = 0
            for c in row:
                if c != p and c: t.append(chars[c - 1])
                p = c
            nb = row > 0; out[i] = ("".join(t), row.astype(np.int16), np.round(conf[k, :m] * 255).astype(np.uint8), float(conf[k, :m][nb].mean()) if nb.any() else 0.0)
    return out


def three(cs):
    """→ g3f の読み、h1 の読み、v3 の点数(行ごと)"""
    cs = [c[:, :640] for c in cs]; a = read_raw(cs, R1); b = read_raw(cs, R2); h = read_raw(cs, RH); p = np.zeros(len(cs), np.float32)
    for s in range(0, len(cs), 128):
        rows = [(cs[k], a[k][1], a[k][2], 0, 0) + tw(a[k][1], b[k][1], b[k][2]) for k in range(s, min(s + 128, len(cs)))]; t = collate(rows)
        with torch.no_grad(): p[s:s + len(rows)] = torch.sigmoid(net(*(t[:4] + t[6:]))).numpy()
    return a, h, p


class Reader:
    def __init__(self): self.tau = 0.0; self.cache = {}; self.n = collections.Counter()
    def __call__(self, cs):
        key = (len(cs), sum(int(c[0, 0]) + c.shape[1] for c in cs))
        if key not in self.cache: self.cache[key] = three(cs)
        a, h, p = self.cache[key]; use = p < self.tau; self.n[self.tau] += int(use.sum()); self.n["all", self.tau] += len(cs)
        return [fix_o0(fix_kana((h[k] if use[k] else a[k])[0])) for k in range(len(cs))], np.array([(h[k] if use[k] else a[k])[3] for k in range(len(cs))])


# (2) 読みにくくしたページの行
S.set_charset("v3"); hard = [r for r in pickle.load(open(sys.argv[6], "rb")) if r[0] >= 300]; a, h, p = three([r[3] for r in hard]); lab = [fix_o0(fix_kana(r[4])) for r in hard]; ga = np.array([fix_o0(fix_kana(x[0])) == l for x, l in zip(a, lab)]); gh = np.array([fix_o0(fix_kana(x[0])) == l for x, l in zip(h, lab)])
print(f"読みにくくしたページの行 {len(hard)}: " + " | ".join(f"しきい値 {t}: h1 に回す {np.mean(p < t):.1%}、完全一致 {np.where(p < t, gh, ga).mean():.2%}" for t in TAUS), flush=True)
# (1) 検証データ C
rd = Reader(); res = {t: {} for t in TAUS}
for i in sorted(W.WORDS):
    im = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); Q = det(im); rd.cache = {}
    for t in TAUS: rd.tau = t; res[t][i] = read_page(im, Q, rd)
for t in TAUS: print(f"== 検証データ C、しきい値 {t}(h1 に回した行 {rd.n[t] / max(rd.n['all', t], 1):.1%})"); W.evaluate(res[t])
