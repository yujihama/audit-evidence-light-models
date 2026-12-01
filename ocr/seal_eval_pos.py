"""押印の検出を、位置の正解つきで採点する(検証データ C のカラーのページ。seal_gt_make.py の正解)。段ごとに、拾えた押印の数と、押印でない場所を拾った数を出す。
  条件: カラーのまま / 白黒にした / 180 度回した。 段: 探すモデル S1 だけ(しきい値 th)→ 候補以上(印影だけにした結果が濃い)→ 確かめるモデル S3 の確率 0.3 以上。
  当たりの決め方: 正解の箱の中心が、見つけた箱の中にあり、見つけた箱の辺が正解の 3 倍以下。1 つの見つけた箱は 1 つの正解にしか当てない。
usage: python seal_eval_pos.py GT.json S1.onnx S2.onnx S3.onnx [OUT.json]   環境変数 TH(既定 0.5)、TH_LO(既定 0)、LONG(既定 880)"""
import collections, json, os, sys
import pin  # noqa
import numpy as np, cv2
from seal_pipe import SealPipe
from checks import SealChecker
GT = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}; th = float(os.environ.get("TH", 0.5)); lo = float(os.environ.get("TH_LO", 0)); pipe = SealPipe(sys.argv[2], sys.argv[3], keep=0, th=th, th_lo=lo, long_side=int(os.environ.get("LONG", 880))); chk = SealChecker(sys.argv[4])
STAGES = [("S1 だけ", lambda o: True), ("候補以上", lambda o: o["level"] >= 1), ("候補以上 + S3", lambda o: o["level"] >= 1 and o["p_seal"] >= 0.3), ("S3 0.3 だけ", lambda o: o["p_seal"] >= 0.3), ("S3 0.5 だけ", lambda o: o["p_seal"] >= 0.5), ("S3 0.8 だけ", lambda o: o["p_seal"] >= 0.8), ("濃さ 0.004 + S3 0.5", lambda o: o["strong"] >= 0.004 and o["p_seal"] >= 0.5)]; R = collections.defaultdict(collections.Counter); miss = []


def match(dets, boxes):
    """→ 当たった正解の番号の集合、当たった見つけた箱の番号の集合"""
    used = set(); hit = set()
    for j, (x0, y0, x1, y1) in enumerate(boxes):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(x1 - x0, y1 - y0)
        for k, d in enumerate(dets):
            if k in used: continue
            a, b, c, e = d["box"]
            if a <= cx <= c and b <= cy <= e and max(c - a, e - b) <= 3 * s: used.add(k); hit.add(j); break
    return hit, used


def rot(box, W, H): return [W - box[2], H - box[1], W - box[0], H - box[3]]


for i, g in sorted(GT.items()):
    im0 = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_COLOR); H, W = im0.shape[:2]
    for cond, im, tf in (("カラー", im0, lambda b: b), ("白黒", cv2.cvtColor(cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), lambda b: b), ("180 度", np.ascontiguousarray(im0[::-1, ::-1]), lambda b: rot(b, W, H))):
        dets = chk(pipe(im)); seal = [tf(b) for b in g["seal"]]; ign = [tf(b) for b in g["ignore"]]
        for st, f in STAGES:
            d = [o for o in dets if f(o)]; hit, used = match(d, seal); rest = [o for k, o in enumerate(d) if k not in used]; _, u2 = match(rest, ign); fp = len(rest) - len(u2)
            for key in ((cond, st, "全部"), (cond, st, "開発用" if g["dev"] else "確認用")): c = R[key]; c["押印"] += len(seal); c["拾えた"] += len(hit); c["誤検出"] += fp; c["ページ"] += 1; c["誤検出のあるページ"] += fp > 0
            if st == "S1 だけ" and cond == "カラー": miss += [{"page": i, "box": g["seal"][j]} for j in range(len(seal)) if j not in hit]
for (cond, st, part), c in sorted(R.items(), key=lambda kv: (["カラー", "白黒", "180 度"].index(kv[0][0]), [s for s, _ in STAGES].index(kv[0][1]), kv[0][2])):
    print(f"{cond} | {st} | {part}: 拾えた {c['拾えた']}/{c['押印']}({c['拾えた'] / max(c['押印'], 1):.1%})、押印でない場所 {c['誤検出']} 個({c['誤検出のあるページ']}/{c['ページ']} ページ)")
print("探すモデルの時間", round(1000 * pipe.t[0] / (3 * len(GT)), 1), "ms/ページ")
if len(sys.argv) > 5: json.dump({"miss_color_s1": miss, "stats": {"|".join(k): dict(v) for k, v in R.items()}}, open(sys.argv[5], "w", encoding="utf-8"), ensure_ascii=False)
