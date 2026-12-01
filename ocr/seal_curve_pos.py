"""押印の「見極め」をどこに置くかを決めるための表: 確かめるモデルの確率のしきい値を動かしたとき、拾える押印の割合と、押印でないのに残る候補の数がどう変わるか。
  押印: 検証データ C のカラーのページと白黒のページ(位置の正解つき、確認用の半分)。 押印でない候補: 同じページで押印でない場所 + 押印の無いはずの実ページ(確認用の半分 174 枚)。
usage: python seal_curve_pos.py S1.onnx S2.onnx S3.onnx   環境変数 LONG(既定 1100)"""
import hashlib, json, os, pickle, sys
import pin
import numpy as np, cv2
from seal_pipe import SealPipe
from checks import SealChecker
pipe = SealPipe(sys.argv[1], sys.argv[2], keep=0, long_side=int(os.environ.get("LONG", 1100))); CH = [SealChecker(f) for f in sys.argv[3:]]; TH = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)


def chk(items):   # 確かめるモデルを 2 つ以上渡したら、確率の平均を使う
    if not items: return items
    ps = [[o["p_seal"] for o in c(items)] for c in CH]
    for o, v in zip(items, np.mean(ps, 0)): o["p_seal"] = float(v)
    return items



def match(dets, boxes):
    used = set(); hit = {}
    for j, (x0, y0, x1, y1) in enumerate(boxes):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(x1 - x0, y1 - y0); best = None
        for k, d in enumerate(dets):
            a, b, c, e = d["box"]
            if k not in used and a <= cx <= c and b <= cy <= e and max(c - a, e - b) <= 3 * s and (best is None or d["p_seal"] > dets[best]["p_seal"]): best = k
        if best is not None: used.add(best); hit[j] = best
    return hit, used


R = {}
for name in ("gt", "gt_gray"):
    GT = {int(k): v for k, v in json.load(open(f"sealgt/{name}.json", encoding="utf-8")).items() if v["dev"] == (os.environ.get("PART") == "dev")}; ps = []; fp = []; n = 0
    for i, g in sorted(GT.items()):
        d = chk(pipe(cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_COLOR))); hit, used = match(d, g["seal"]); n += len(g["seal"]); ps += [d[k]["p_seal"] for k in hit.values()]; rest = [o for k, o in enumerate(d) if k not in used]; _, u2 = match(rest, g["ignore"]); fp += [o["p_seal"] for k, o in enumerate(rest) if k not in u2]
    R[name] = (n, np.array(ps), np.array(fp), len(GT))
D = "../data/hi"; neg = []; npage = 0
for s in ("cord", "sroie", "flow", "funsd"):
    L = json.load(open(f"{D}/r_{s}_test/labels.json", encoding="utf-8")); names = sorted(L); js = pickle.load(open(f"{D}/r_{s}_test/jpgcache_{len(names)}.pkl", "rb"))
    for nm, b in list(zip(names, js))[:150]:
        if (int(hashlib.md5(nm.encode()).hexdigest(), 16) % 2 == 0) != (os.environ.get("PART") == "dev"): continue
        npage += 1; neg.append([o["p_seal"] for o in chk(pipe(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)))])
print(f"押印: カラー {R['gt'][0]} 個({R['gt'][3]} ページ)、白黒 {R['gt_gray'][0]} 個({R['gt_gray'][3]} ページ)。押印の無いページ {npage} 枚。探すモデルが見つけた: カラー {len(R['gt'][1])}、白黒 {len(R['gt_gray'][1])}")
print("しきい値 | 拾える押印(カラー) | 拾える押印(白黒) | C のページで押印でない候補(1 ページあたり) | 押印の無いページで候補が出るページ | 同、候補の数(1 ページあたり)")
for t in (0.0,) + TH:
    a, b = R["gt"], R["gt_gray"]; print(f"{t} | {(a[1] >= t).sum()}/{a[0]}({(a[1] >= t).sum() / a[0]:.1%}) | {(b[1] >= t).sum()}/{b[0]}({(b[1] >= t).sum() / b[0]:.1%}) | {((a[2] >= t).sum() + (b[2] >= t).sum()) / (a[3] + b[3]):.2f} | {sum(any(p >= t for p in x) for x in neg)}/{npage} | {sum(sum(p >= t for p in x) for x in neg) / npage:.2f}")
