"""押印の検出の設定を変えたときの副作用を、別の実ページで確かめる。(1) 印影つきの実ページ 100 枚(海外の請求書のスタンプ。個数の正解つき)で拾えた数 (2) 印影がほぼ無いはずの実ページ(レシート・フローチャート・フォーム、各 150 枚まで)で誤って拾ったページ数。
  開発用 / 確認用 は seal_eval3.py と同じ分け方。 usage: python seal_eval_neg.py S1.onnx S2.onnx S3.onnx   環境変数 LONG(既定 880)、TH、TH_LO"""
import hashlib, json, os, pickle, sys
import pin
import numpy as np, cv2
from seal_pipe import SealPipe
from checks import SealChecker
pipe = SealPipe(sys.argv[1], sys.argv[2], keep=0, th=float(os.environ.get("TH", 0.5)), th_lo=float(os.environ.get("TH_LO", 0)), long_side=int(os.environ.get("LONG", 880))); chk = SealChecker(sys.argv[3]); D = "../data/hi"; rows = []
for s in ("stamp", "cord", "sroie", "flow", "funsd"):
    L = json.load(open(f"{D}/r_{s}_test/labels.json", encoding="utf-8")); names = sorted(L); js = pickle.load(open(f"{D}/r_{s}_test/jpgcache_{len(names)}.pkl", "rb"))
    for n, b in list(zip(names, js))[:150]:
        r = chk(pipe(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR))); rows.append({"set": s, "dev": int(hashlib.md5(n.encode()).hexdigest(), 16) % 2 == 0, "true": L[n]["_meta"].get("n_stamps") if s == "stamp" else 0, "det": [{"s1": o["score"], "strong": o["strong"], "p": o["p_seal"]} for o in r]})
rules = {"候補以上 + S3 0.3(今まで)": lambda x: x["strong"] >= 0.01 and x["p"] >= 0.3, "S3 0.3 だけ": lambda x: x["p"] >= 0.3, "S3 0.5 だけ": lambda x: x["p"] >= 0.5, "S3 0.8 だけ": lambda x: x["p"] >= 0.8, "濃さ 0.004 + S3 0.5": lambda x: x["strong"] >= 0.004 and x["p"] >= 0.5}
for name, f in rules.items():
    o = []
    for part in (True, False):
        q = [r for r in rows if r["dev"] == part]; st = [r for r in q if r["set"] == "stamp"]; ng = [r for r in q if r["set"] != "stamp"]; k = [sum(f(x) for x in r["det"]) for r in st]; kn = [sum(f(x) for x in r["det"]) for r in ng]
        o.append(f"{'開発用' if part else '確認用'}: スタンプ {sum(min(a, r['true']) for a, r in zip(k, st))}/{sum(r['true'] for r in st)}(余分 {sum(max(a - r['true'], 0) for a, r in zip(k, st))})、押印の無いページでの誤検出 {sum(a > 0 for a in kn)}/{len(ng)} ページ")
    print(f"{name} | " + " | ".join(o))
print("探すモデルの時間", round(1000 * pipe.t[0] / len(rows), 1), "ms/ページ")
