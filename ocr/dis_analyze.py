"""主の読み手(g3f)と 2 人目(g1)の読みが食い違う行を、原因ごとに分ける(開発用の半分)。 usage: python dis_analyze.py DET.onnx CHECK.onnx MAIN.onnx SECOND.onnx
  食い違いのうち「主は正しかった」もの(空振り)が何で起きているかを見て、比べ方(そろえ方)を直す材料にする。"""
import collections, sys, unicodedata
import pin
import numpy as np, cv2
import wordeval as W
from rapidfuzz.distance import Levenshtein
from ocr_pipe import LineDet, LineReader, crop, order
from checks import LineChecker
det = LineDet(sys.argv[1]); chk = LineChecker(sys.argv[2]); A = LineReader(sys.argv[3]); B = LineReader(sys.argv[4]); bset = set(B.chars); rows = []
nz = lambda s: "".join(c for c in unicodedata.normalize("NFKC", s).upper() if not c.isspace())
for i in sorted(W.WORDS):
    if not W.is_wdev(i): continue
    g = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); Q = det(g)
    if len(Q) == 0: continue
    bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); G = g; R = Q
    if float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()): G = np.ascontiguousarray(np.rot90(g, 1)); R = np.stack([order(np.stack([q[:, 1], g.shape[1] - 1 - q[:, 0]], 1)) for q in Q])
    cr = [crop(G, q) for q in R]; keep = [k for k, c in enumerate(cr) if c is not None]; cs = [cr[k] for k in keep]
    if not cs: continue
    P = chk(cs); wt = np.array([c.shape[1] for c in cs], np.float32)
    if float((P[:, 1] * wt).sum()) > float((P[:, 0] * wt).sum()): cs = [np.ascontiguousarray(c[::-1, ::-1]) for c in cs]
    ta, ca = A(cs); tb, cb = B(cs); T = [W.norm(t) for t in ta]; Lb = np.array([[Q[k][:, 0].min(), Q[k][:, 1].min(), Q[k][:, 0].max(), Q[k][:, 1].max()] for k in keep]); ok = np.ones(len(cs), bool); has = np.zeros(len(cs), bool)
    for x0, y0, x1, y1, t, _ in W.WORDS[i]["words"]:
        gt = W.norm(t)
        if not gt: continue
        iw = np.clip(np.minimum(Lb[:, 2], x1) - np.maximum(Lb[:, 0], x0), 0, None); ih = np.clip(np.minimum(Lb[:, 3], y1) - np.maximum(Lb[:, 1], y0), 0, None); k = np.where(iw * ih / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5)[0]
        if len(k) == 1: has[k[0]] = True; ok[k[0]] &= gt in T[k[0]]
    rows += [(nz(ta[k]), nz(tb[k]), bool(ok[k]), float(ca[k]), float(cb[k])) for k in np.where(has)[0]]
dis = [r for r in rows if r[0] != r[1]]; fa = [r for r in dis if r[2]]; hit = [r for r in dis if not r[2]]; print(f"行 {len(rows)} | 食い違い {len(dis)}(うち主が正しい = 空振り {len(fa)}、主が誤り = 当たり {len(hit)})| 主が誤りなのに一致 {sum(1 for r in rows if r[0] == r[1] and not r[2])}")


def cause(a, b):
    ops = Levenshtein.editops(a, b)
    if any(op == "replace" and a[i] not in bset for op, i, j in ops) or any(op == "delete" and a[i] not in bset for op, i, j in ops): return "2 人目が持っていない字(記号・小文字由来など)"
    if all((op == "delete" and not a[i].isalnum()) or (op == "insert" and not b[j].isalnum()) or (op == "replace" and not a[i].isalnum() and not b[j].isalnum()) for op, i, j in ops): return "記号・句読点だけの違い"
    if len(ops) == 1: return "1 字の取り違え" if ops[0][0] == "replace" else "1 字の過不足"
    return "2 字以上の違い"


for name, grp in (("空振り(主が正しい)", fa), ("当たり(主が誤り)", hit)):
    c = collections.Counter(cause(a, b) for a, b, *_ in grp); pairs = collections.Counter()
    for a, b, *_ in grp:
        for op, i, j in Levenshtein.editops(a, b): pairs[(a[i] if op != "insert" else "∅", b[j] if op != "delete" else "∅")] += 1
    print(f"== {name} {len(grp)}:", dict(c.most_common())); print("   字の組(主→2 人目)上位:", " ".join(f"{x}→{y}:{n}" for (x, y), n in pairs.most_common(45))); print("   例:", [(a[:18], b[:18]) for a, b, *_ in grp[::max(1, len(grp) // 14)][:14]])
# そろえ方を変えたら空振りがどう減るか
import re
def eq2(a, b, lvl):
    if lvl >= 1: a = "".join(c for c in a if c in bset or not c.strip()); b2 = b
    else: b2 = b
    if lvl == 3: tr = str.maketrans("O○×~□▲【】", "00X-口A[]"); return a.translate(tr) == b.translate(tr)
    if lvl == 4: tr = str.maketrans("O○×~□▲【】", "00X-口A[]"); a, b = a.translate(tr), b.translate(tr); return a == b or (abs(len(a) - len(b)) == 1 and len(a) > len(b) and Levenshtein.distance(a, b) == 1 and ca_cb[0] >= 0.95)
    if lvl >= 2 and lvl < 3: f = lambda s: re.sub(r"[^0-9A-Zぁ-んァ-ヶ一-龥]", "", s); a, b2 = f(a), f(b2)
    return a == b2
for lvl, nm in ((0, "そのまま比べる"), (1, "2 人目が持っていない字を主の側から除いて比べる"), (2, "さらに記号・句読点を除いて比べる"), (3, "O と 0 など、2 人目が区別できない字を同じとみなして比べる"), (4, "さらに、主の自信が 0.95 以上で 2 人目が 1 字少ないだけの行は一致とみなす")):
    d = []
    for a, b, _, ca_, cb_ in rows: ca_cb = (ca_, cb_); d.append(not eq2(a, b, lvl))
    d = np.array(d); err = np.array([not r[2] for r in rows]); print(f"{nm}: 要確認の行 {d.mean():.1%}、読み誤りのうち拾える割合 {(d & err).sum() / max(err.sum(), 1):.1%}、要確認でない行の誤り率 {err[~d].mean():.2%}")
