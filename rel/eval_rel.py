"""学習済みの関連判定器を、検証データ C で採点する(CPU)。 usage: python eval_rel.py MODEL.pkl c_state.pkl OUT.json SRC [SRC ...]
  あわせて、判定の内訳(どの種類のページで外すか、関連ページを上位何件で拾えるか、しきい値を決めたときの適合率・再現率)を出す。"""
import collections, hashlib, json, pickle, re, sys
import numpy as np
import relcore as R
from train_rel import make_scorers

models = pickle.load(open(sys.argv[1], "rb")); st = R.load_state(sys.argv[2]); out = {}; is_dev = lambda a: int(hashlib.md5(a.encode()).hexdigest(), 16) % 2 == 0
if st.get("LP"): R.set_soft()
scorers = make_scorers(models)
for src in sys.argv[4:]:
    T = R.tasks(st, src); out[src] = {}
    for part, sel in (("dev", [t for t in T if is_dev(t["area"])]), ("test", [t for t in T if not is_dev(t["area"])]), ("all", T)):
        print(f"== C / {src} / {part}"); out[src][part] = {k: R.report(k, sel, s) for k, s in scorers.items()}
    # 内訳(学習した木のモデル): しきい値ごとの適合率・再現率、上位 k 件で拾える関連ページ、外したページの種類
    S = [scorers["学習: 木(全部)"](tk) for tk in T]; y = np.concatenate([tk["rel"].ravel() for tk in T]); s = np.concatenate([x.ravel() for x in S]); pr = {}
    dv = np.concatenate([np.full(tk["rel"].size, is_dev(tk["area"])) for tk in T])
    for th in (0.3, 0.5, 0.7, 0.9, 0.97):
        pr[th] = {}
        for part, q in (("dev", dv), ("test", ~dv), ("all", dv | True)):
            f = (s >= th) & q; pr[th][part] = {"印の数": int(f.sum()), "適合率": round(float(y[f].mean()), 3) if f.any() else None, "再現率": round(float(y[f].sum() / y[q].sum()), 3)}
    topk = {k: round(float(np.mean([tk["rel"][ui][np.argsort(-S[ti][ui], kind="stable")[:k]].sum() / tk["rel"][ui].sum() for ti, tk in enumerate(T) for ui in range(len(tk["units"])) if tk["rel"][ui].any()])), 3) for k in (1, 3, 5, 10, 20)}
    miss = collections.Counter(); tot = collections.Counter()
    for ti, tk in enumerate(T):
        for ui in range(len(tk["units"])):
            n = int(tk["rel"][ui].sum())
            if not n: continue
            top = set(np.argsort(-S[ti][ui], kind="stable")[:max(5, n)].tolist())
            for j in np.where(tk["rel"][ui])[0]: d = re.sub(r"[((].*", "", tk["pages"][j]["doc"])[:12]; tot[d] += 1; miss[d] += j not in top
    out[src]["hgb_detail"] = {"しきい値ごと": pr, "上位k件での再現率(サンプル平均)": topk, "上位5件に入らなかった関連ページ(種類別 外した数/全数)": {d: [miss[d], tot[d]] for d, _ in miss.most_common(15) if miss[d]}}
    print("   threshold:", json.dumps(pr, ensure_ascii=False)); print("   recall@k:", topk); print("   missed by kind:", out[src]["hgb_detail"]["上位5件に入らなかった関連ページ(種類別 外した数/全数)"], flush=True)
json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str); print("EVALDONE")
