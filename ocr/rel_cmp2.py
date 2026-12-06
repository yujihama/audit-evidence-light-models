"""関連判定 r2 の成績を、書き方の決めごと(プロファイルの match)ごとに比べる(検証データ C)。rel_cmp.py に、決めごとの切り替えと、型ごとの内訳を足したもの。
usage: python rel_cmp2.py PROFILE[,PROFILE…] RESULT.json [RESULT.json ...]   例: python rel_cmp2.py audit_prev,audit results_w/plus_latest.json"""
import collections, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rel"))
import relcore as R, r2_np, domain

_ev = os.environ.get("EV_DIR", r"C:\Users\nyham\evidence_gpu")
_st_path = "c_state_slim.pkl" if os.path.exists("c_state_slim.pkl") else os.path.join(_ev, "ocr", "c_state_slim.pkl")
ST = pickle.load(open(_st_path, "rb"))
for prof in sys.argv[1].split(","):
    R.set_conventions(domain.load(prof)["match"])
    for f in sys.argv[2:]:
        fp = f if os.path.exists(f) else os.path.join(_ev, "ocr", f)
        res = {int(k): v for k, v in json.load(open(fp, encoding="utf-8")).items()}; ST["TXT"]["demo"] = {i: "\n".join(o["text"] for o in res.get(i, [])) for i in ST["TXT"]["layer"]}; aps = []; top1 = []; hit = collections.Counter(); tot = collections.Counter()
        for tk in R.tasks(ST, "demo"):
            X = R.pair_features(tk); S = r2_np.predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2]); rel = tk["rel"]; texts = [p["text"] for p in tk["pages"]]
            for ui, u in enumerate(tk["units"]):
                if not rel[ui].any(): continue
                o = np.argsort(-S[ui], kind="stable"); h = rel[ui][o]; aps.append(float((np.cumsum(h) / (np.arange(len(h)) + 1) * h).sum() / rel[ui].sum())); top1.append(bool(h[0]))
                for fl in u["fields"]:   # 項目が、正解のページのどれかにそのまま現れるか(型ごと)
                    if not fl[2]: continue
                    tot[fl[0]] += 1; hit[fl[0]] += any(R.match(fl, texts[j]) == 1.0 for j in np.flatnonzero(rel[ui]))
        print(f"{prof} | {os.path.basename(f)}: 単位 {len(aps)}、関連判定 AP {np.mean(aps):.4f}、1 位が正解 {np.mean(top1):.1%} | 正解のページにそのまま現れた項目: " + "、".join(f"{k} {hit[k]}/{tot[k]}" for k in ("id", "name", "date", "amt")), flush=True)
