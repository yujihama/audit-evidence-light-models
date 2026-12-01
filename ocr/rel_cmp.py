"""関連判定 r2 の成績を、ページの文字の出どころごとに比べる(検証データ C)。 usage: python rel_cmp.py RESULT.json [RESULT.json ...]"""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rel"))
import relcore as R, r2_np
ST = pickle.load(open("c_state_slim.pkl", "rb"))
for f in sys.argv[1:]:
    res = {int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()}; ST["TXT"]["demo"] = {i: "\n".join(o["text"] for o in res.get(i, [])) for i in ST["TXT"]["layer"]}; aps = []; top1 = []
    for tk in R.tasks(ST, "demo"):
        X = R.pair_features(tk); S = r2_np.predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2]); rel = tk["rel"]
        for ui in range(len(tk["units"])):
            if not rel[ui].any(): continue
            o = np.argsort(-S[ui], kind="stable"); h = rel[ui][o]; aps.append(float((np.cumsum(h) / (np.arange(len(h)) + 1) * h).sum() / rel[ui].sum())); top1.append(bool(h[0]))
    print(f"{f}: 単位 {len(aps)}、関連判定 AP {np.mean(aps):.4f}、1 位が正解 {np.mean(top1):.1%}")
