"""関連判定器を合成データで学習し、検証データ C(学習には使わない)で、学習なしの規則と比べる(CPU)。
usage: python train_rel.py N_BATCH c_state.pkl OUT_PREFIX SRC [SRC ...]
  モデル: 勾配ブースティング木(HGB)、ロジスティック回帰、文脈の特徴を外した HGB(前後ページ・同じ手続の他サンプルとの比較を使わない)。
  C は領域で2つに分ける(dev = 作り方の調整に見てよい側、test = 最後に1回だけ見る側)。"""
import hashlib, json, pickle, sys, time
from multiprocessing import Pool
import numpy as np
import relcore as R, synth_rel as G
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NOCTX = [i for i, f in enumerate(R.FEATS) if i <= 20 or f == "text_len"]   # ページ単独で決まる特徴
NOPROC = list(range(R.N_SAMPLE_FEATS))   # 手続の証跡名との照合を使わない
HP = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, min_samples_leaf=40, early_stopping=True, validation_fraction=0.1, random_state=0)


def make_scorers(models):
    return {"規則(学習なし)": rule, "規則 + 前後2ページ": lambda tk: R.neighbor(tk, rule(tk)), "珍しさで重みづけ(学習なし)": lambda tk: R.pair_features(tk)[:, :, 20], "学習: 木(全部)": model_scorer(models["hgb"]),
            "学習: 木(手続名なし)": model_scorer(models["hgb_noproc"], NOPROC), "学習: 木(ページ単独)": model_scorer(models["hgb_noctx"], NOCTX)}


def make(seed):
    b = G.gen_batch(seed); X = R.pair_features(b); return X.reshape(-1, X.shape[-1]), b["rel"].reshape(-1), seed


def rule(tk): return np.array([[R.rule_score(u["fields"], p["text"], True, p.get("lp")) for p in tk["pages"]] for u in tk["units"]])


def model_scorer(m, cols=None):
    def f(tk):
        X = R.pair_features(tk); x = X.reshape(-1, X.shape[-1]); return m.predict_proba(x if cols is None else x[:, cols])[:, 1].reshape(X.shape[:2])
    return f


if __name__ == "__main__":
    n, state, out, srcs = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]; t0 = time.time()
    with Pool(8) as pool: parts = pool.map(make, range(1000, 1000 + n), chunksize=4)
    val = [p for p in parts if p[2] % 7 == 0]; tr = [p for p in parts if p[2] % 7]; X = np.concatenate([p[0] for p in tr]); y = np.concatenate([p[1] for p in tr]); print("train batches", len(tr), "pairs", len(y), "positives", int(y.sum()), "| gen+feat", round(time.time() - t0), "s", flush=True)
    t0 = time.time(); models = {}
    for k, cols in (("hgb", None), ("hgb_noproc", NOPROC), ("hgb_noctx", NOCTX)): models[k] = HistGradientBoostingClassifier(**HP).fit(X if cols is None else X[:, cols], y)
    print("fit", round(time.time() - t0), "s", flush=True); scorers = make_scorers(models)
    res = {"train_pairs": int(len(y)), "train_pos": int(y.sum()), "feats": R.FEATS}
    # 合成データの取り置き分での採点(合成の中で学習が効いているかの確認)
    vb = [G.gen_batch(p[2]) for p in val[:40]]; res["synth_val"] = {}
    print("== 合成データ(取り置き)", len(vb), "一式")
    for k, s in scorers.items(): res["synth_val"][k] = {kk: v for kk, v in R.report(k, vb, s).items() if kk != "per_area"}
    st = R.load_state(state); is_dev = lambda a: int(hashlib.md5(a.encode()).hexdigest(), 16) % 2 == 0
    for src in srcs:
        T = R.tasks(st, src); res[src] = {}
        for part, sel in (("dev", [t for t in T if is_dev(t["area"])]), ("test", [t for t in T if not is_dev(t["area"])]), ("all", T)):
            print(f"== C / {src} / {part}: 領域", [t["area"] for t in sel] if part != "all" else len(sel)); res[src][part] = {}
            for k, s in scorers.items(): res[src][part][k] = R.report(k, sel, s)
    t0 = time.time(); T = R.tasks(st, srcs[0]); n_pair = sum(t["rel"].size for t in T)
    for t in T: model_scorer(models["hgb"])(t)
    res["ms_per_pair"] = round(1000 * (time.time() - t0) / n_pair, 4); res["ms_per_page_all_units"] = round(1000 * (time.time() - t0) / sum(len(t["pages"]) for t in T), 2)
    # 特徴の効き(合成の取り置きで、1つずつかき混ぜたときの平均適合率の落ち方)
    from sklearn.metrics import average_precision_score
    Xv = np.concatenate([p[0] for p in val]); yv = np.concatenate([p[1] for p in val]); base = average_precision_score(yv, models["hgb"].predict_proba(Xv)[:, 1]); rng = np.random.default_rng(0); imp = {}
    for i, f in enumerate(R.FEATS): Xp = Xv.copy(); Xp[:, i] = rng.permutation(Xp[:, i]); imp[f] = round(float(base - average_precision_score(yv, models["hgb"].predict_proba(Xp)[:, 1])), 4)
    res["synth_pair_AP"] = round(float(base), 4); res["importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1])); print("pair AP on synth val", res["synth_pair_AP"], "| top features", list(res["importance"].items())[:12])
    pickle.dump(models, open(out + ".pkl", "wb")); json.dump(res, open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str); print("RELDONE", res["ms_per_pair"], "ms/pair", flush=True)
