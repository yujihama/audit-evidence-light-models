"""押印の真偽を見るモデル(S3)を足した効果を、実物ページで測る。 usage: python seal_eval3.py S1.onnx S2.onnx S3.onnx OUT.json
  印影つきの実ページ(個数の正解つき)と、印影がほぼ無いはずの実ページで、探すモデルの候補すべてに S3 の確率を付ける。
  条件(従来の「濃さ」の条件と S3 の確率の組み合わせ)は各データの dev 半分で選び、test 半分で確かめる。"""
import hashlib, json, pickle, sys
import pin
import numpy as np, cv2
from seal_pipe import SealPipe
from checks import SealChecker
pipe = SealPipe(sys.argv[1], sys.argv[2], keep=0); chk = SealChecker(sys.argv[3]); D = "../data/hi"; rows = []
for s in ("stamp", "cord", "sroie", "flow", "funsd"):
    L = json.load(open(f"{D}/r_{s}_test/labels.json", encoding="utf-8")); names = sorted(L); js = pickle.load(open(f"{D}/r_{s}_test/jpgcache_{len(names)}.pkl", "rb"))
    for n, b in list(zip(names, js))[:150]:
        r = chk(pipe(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR))); rows.append({"set": s, "dev": int(hashlib.md5(n.encode()).hexdigest(), 16) % 2 == 0, "true": L[n]["_meta"].get("n_stamps") if s == "stamp" else 0, "det": [{"s1": o["score"], "strong": o["strong"], "p": o["p_seal"]} for o in r]})
json.dump(rows, open(sys.argv[4], "w", encoding="utf-8"), ensure_ascii=False)


def score(f, part):
    q = [r for r in rows if r["dev"] == part]; st = [r for r in q if r["set"] == "stamp"]; ng = [r for r in q if r["set"] != "stamp"]; k = [sum(f(x) for x in r["det"]) for r in st]; kn = [sum(f(x) for x in r["det"]) for r in ng]
    return sum(min(a, r["true"]) for a, r in zip(k, st)), sum(r["true"] for r in st), sum(max(a - r["true"], 0) for a, r in zip(k, st)), sum(a > 0 for a in kn), len(ng)


rules = {"従来: 候補以上(濃さ 0.01 以上)": lambda x: x["strong"] >= 0.01, "従来: 確実(濃さ 0.015 以上 かつ 探すモデルの自信 0.7 以上)": lambda x: x["strong"] >= 0.015 and x["s1"] >= 0.7}
for t in (0.2, 0.3, 0.5, 0.7, 0.9):
    rules[f"S3 だけ(確率 {t} 以上)"] = (lambda t: lambda x: x["p"] >= t)(t); rules[f"候補以上 かつ S3 {t} 以上"] = (lambda t: lambda x: x["strong"] >= 0.01 and x["p"] >= t)(t); rules[f"濃さ 0.004 以上 かつ S3 {t} 以上"] = (lambda t: lambda x: x["strong"] >= 0.004 and x["p"] >= t)(t)
for name, f in rules.items():
    d = score(f, True); t = score(f, False); print(f"{name}: dev 拾えた {d[0]}/{d[1]} 余分 {d[2]} 誤検出ページ {d[3]}/{d[4]} | test 拾えた {t[0]}/{t[1]} 余分 {t[2]} 誤検出ページ {t[3]}/{t[4]}")
