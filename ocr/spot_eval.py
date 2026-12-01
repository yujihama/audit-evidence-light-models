"""直接照合(spot_ctc.py の得点)を、文字起こししてから照合する方法と比べる。 usage: python spot_eval.py results_w/spot.pkl FINAL_RESULT.json
  「問いの項目がそのページに本当に書かれているか」の正解は、対照版 D の正しい文字(oracle)で決める。
  (1) 項目が書かれているページを当てる力: 文字起こし + 完全一致 / 文字起こし + あいまい一致 / 直接照合
  (2) 学習なしの規則の採点(AP)に直接照合を足した場合。関連判定 r2 は手元で動かないので、規則での比較だけ。"""
import hashlib, json, pickle, sys
import pin
import numpy as np
sys.path.insert(0, "../rel")
import relcore as R
spot = pickle.load(open(sys.argv[1], "rb")); st = pickle.load(open("c_state_slim.pkl", "rb")); is_dev = lambda a: int(hashlib.md5(a.encode()).hexdigest(), 16) % 2 == 0
for tag, f in (("final", sys.argv[2]), ("oracle", "results_w/oracle.json")):
    res = {int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()}; st["TXT"][tag] = {i: "\n".join(o["text"] for o in res.get(i, [])) for i in st["TXT"]["layer"]}
TF = R.tasks(st, "final"); TO = R.tasks(st, "oracle"); rows = []   # (dev か, 種類, 正解, 完全一致, あいまい一致の値, 直接照合の得点, 表記の長さ)
for tf, to in zip(TF, TO):
    for u in tf["units"]:
        for f in u["fields"]:
            if not f[2]: continue
            for pf, po in zip(tf["pages"], to["pages"]):
                truth = any(x in po["text"] for x in f[2]); ex = any(x in pf["text"] for x in f[2]); fz = R.match(f, pf["text"]); sp = max((spot.get(pf["i"], {}).get(x, 0.0) for x in f[2]), default=0.0); rows.append((is_dev(tf["area"]), f[0], truth, ex, fz, sp, max(len(x) for x in f[2])))
A = np.array([(r[0], r[2], r[3], r[4], r[5], r[6]) for r in rows], np.float32); K = np.array([r[1] for r in rows]); print("項目×ページの組", len(A), "うち本当に書かれている", int(A[:, 1].sum()))


def pr(pred, y): tp = float((pred & y).sum()); return tp / max(float(y.sum()), 1), tp / max(float(pred.sum()), 1)


for kind in ("id", "name", "date", "amt", "all"):
    m = (K == kind) if kind != "all" else np.ones(len(K), bool); dv = m & (A[:, 0] > 0); te = m & (A[:, 0] == 0); y = A[:, 1] > 0
    r1, p1 = pr((A[:, 2] > 0)[te], y[te]); r2_, p2 = pr((A[:, 3] > 0)[te], y[te])
    # 直接照合のしきい値は、開発用の領域で F 値が最大になる値
    best = max(np.arange(0.3, 0.99, 0.02), key=lambda t: (lambda r, p: 2 * r * p / max(r + p, 1e-9))(*pr((A[:, 4] >= t)[dv], y[dv]))); r3, p3 = pr((A[:, 4] >= best)[te], y[te]); r4, p4 = pr(((A[:, 4] >= best) | (A[:, 2] > 0))[te], y[te])
    print(f"{kind}: 確認用の領域 正解 {int(y[te].sum())} | 文字起こし+完全一致 再現 {r1:.3f} 適合 {p1:.3f} | +あいまい一致 再現 {r2_:.3f} 適合 {p2:.3f} | 直接照合(しきい値 {best:.2f}) 再現 {r3:.3f} 適合 {p3:.3f} | 完全一致 または 直接照合 再現 {r4:.3f} 適合 {p4:.3f}")
print("-- 学習なしの規則での採点(文字は完成版 OCR、文字層なし)")
base = lambda tk: np.array([[R.rule_score(u["fields"], p["text"]) for p in tk["pages"]] for u in tk["units"]])
for name, sc in [("文字起こしだけ", base)] + [(f"+ 直接照合(確定 {hi} / 候補 {lo})", (lambda hi, lo: (lambda tk: (setattr(R, "SOFT", (lambda x: x, lambda q, lp: lp.get(q, 0.0), hi, lo)), np.array([[R.rule_score(u["fields"], p["text"], True, spot.get(p["i"], {})) for p in tk["pages"]] for u in tk["units"]]))[1]))(hi, lo)) for hi, lo in ((0.9, 0.75), (0.8, 0.6), (0.7, 0.5))]:
    r = {part: R.report(name, [t for t in TF if sel(t["area"])], sc, quiet=True) for part, sel in (("dev", is_dev), ("test", lambda a: not is_dev(a)), ("all", lambda a: True))}; print(f"{name}: AP 全体 {r['all']['AP']:.3f}(開発用の領域 {r['dev']['AP']:.3f} / 確認用の領域 {r['test']['AP']:.3f}) ページ→サンプル {r['all']['page_ok']}/{r['all']['page_n']}")
