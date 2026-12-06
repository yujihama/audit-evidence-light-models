"""関連判定器を 100% 合成データで学習し、検証データ C(学習には使わない)で比べる。
usage: python train_rel.py N_BATCH c_state.pkl OUT_PREFIX SRC [SRC ...]
  モデル: PyTorch CUDA ヒストグラム勾配ブースティング木(scikit-learn なしで動作し、r2_np.py 互換の .npz を直接書き出す)。
  C は領域で2つに分ける(dev = 作り方の調整に見てよい側、test = 最後に1回だけ見る側)。"""
import hashlib, json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
import torch
import relcore as R, synth_rel as G, r2_np

NOCTX = [i for i, f in enumerate(R.FEATS) if i <= 20 or f == "text_len"]   # ページ単独で決まる特徴
NOPROC = [i for i, f in enumerate(R.FEATS) if not f.startswith("pq")]     # 手続の証跡名との照合を使わない
HP = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=2.0, min_samples_leaf=50, max_bins=254, early_stopping=True, n_iter_no_change=20)


class _Tree:
    __slots__ = ("value", "feat", "thr", "left", "right", "leaf", "miss_left")

    def __init__(self):
        self.value = []
        self.feat = []
        self.thr = []
        self.left = []
        self.right = []
        self.leaf = []
        self.miss_left = []

    def add_node(self, val=0.0, feat=0, thr=0.0, left=-1, right=-1, leaf=True, miss_left=True):
        idx = len(self.value)
        self.value.append(float(val))
        self.feat.append(int(feat))
        self.thr.append(float(thr))
        self.left.append(int(left))
        self.right.append(int(right))
        self.leaf.append(bool(leaf))
        self.miss_left.append(bool(miss_left))
        return idx


class TorchHistGBDT:
    """PyTorch (CUDA/CPU) で動く HistGradientBoostingClassifier 互換学習器。r2_trees.npz 形式で保存可能。"""

    def __init__(self, max_iter=500, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=2.0, min_samples_leaf=50, max_bins=254, early_stopping=True, n_iter_no_change=20, device=None):
        self.max_iter = max_iter
        self.lr = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.l2 = l2_regularization
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.early_stopping = early_stopping
        self.n_iter_no_change = n_iter_no_change
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.trees = []
        self.base = 0.0
        self.n_features = 0

    def _compute_bins(self, X):
        F = X.shape[1]
        sub_n = min(len(X), 200000)
        rng = np.random.default_rng(0)
        sub = X[rng.choice(len(X), sub_n, replace=False)] if len(X) > sub_n else X
        qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        edges_list = []
        max_len = 0
        for f in range(F):
            col = sub[:, f]
            col = col[~np.isnan(col)]
            if len(col) == 0:
                ed = np.array([0.0], dtype=np.float64)
            else:
                ed = np.unique(np.quantile(col, qs))
                if len(ed) == 0:
                    ed = np.array([float(col[0])], dtype=np.float64)
            edges_list.append(ed)
            max_len = max(max_len, len(ed))
        return edges_list

    def _quantize(self, X, edges_list):
        N, F = X.shape
        Xb = np.empty((N, F), dtype=np.uint8)
        for f in range(F):
            ed = edges_list[f]
            col = X[:, f]
            nan_m = np.isnan(col)
            b = np.searchsorted(ed, col, side="left").astype(np.uint8)
            if nan_m.any():
                b[nan_m] = 255
            Xb[:, f] = b
        return Xb

    def _hist(self, Xb_idx, g_idx, h_idx, F, feat_off, n_bins_tot):
        flat = (Xb_idx.to(torch.int32) + feat_off).reshape(-1)
        G_tot = torch.zeros(n_bins_tot, device=self.device, dtype=torch.float64)
        H_tot = torch.zeros(n_bins_tot, device=self.device, dtype=torch.float64)
        G_tot.index_add_(0, flat, g_idx.to(torch.float64).unsqueeze(1).expand(-1, F).reshape(-1))
        H_tot.index_add_(0, flat, h_idx.to(torch.float64).unsqueeze(1).expand(-1, F).reshape(-1))
        return G_tot.view(F, 256), H_tot.view(F, 256)

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, np.float32)
        y = np.asarray(y, np.float32)
        N, F = X.shape
        self.n_features = F
        dev = self.device
        edges = self._compute_bins(X)
        Xb = torch.from_numpy(self._quantize(X, edges)).to(dev, non_blocking=True)
        yt = torch.from_numpy(y).to(dev, non_blocking=True)

        p0 = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        self.base = float(np.log(p0 / (1.0 - p0)))
        raw = torch.full((N,), self.base, device=dev, dtype=torch.float32)

        has_val = X_val is not None and y_val is not None and len(y_val) > 0
        if has_val:
            Xb_v = torch.from_numpy(self._quantize(np.asarray(X_val, np.float32), edges)).to(dev)
            yt_v = torch.from_numpy(np.asarray(y_val, np.float32)).to(dev)
            raw_v = torch.full((len(yt_v),), self.base, device=dev, dtype=torch.float32)
            best_loss = float("inf")
            best_n = 0
            bad = 0

        feat_off = (torch.arange(F, device=dev, dtype=torch.int32) * 256).unsqueeze(0)
        n_bins_tot = F * 256
        n_edges = np.array([len(e) for e in edges], dtype=np.int32)
        # 各特徴の有効ビン数マスク(bin >= n_edges[f] は split 対象外; 最後のビンは右子用)
        valid_split = torch.zeros((F, 256), device=dev, dtype=torch.bool)
        for f in range(F):
            if n_edges[f] > 0:
                valid_split[f, :n_edges[f]] = True

        self.trees = []
        l2 = float(self.l2)
        min_leaf = int(self.min_samples_leaf)

        for it in range(self.max_iter):
            prob = torch.sigmoid(raw)
            g = prob - yt
            h = torch.clamp(prob * (1.0 - prob), min=1e-6)

            tree = _Tree()
            root_idx = torch.arange(N, device=dev, dtype=torch.int64)
            G0, H0 = self._hist(Xb, g, h, F, feat_off, n_bins_tot)
            # 根ノードの登録
            g_sum0 = float(g.sum().item())
            h_sum0 = float(h.sum().item())
            v0 = float(np.clip(-self.lr * g_sum0 / (h_sum0 + l2), -1.5, 1.5))
            nid0 = tree.add_node(val=v0, leaf=True)

            def best_split_for_node(G_mat, H_mat, g_tot, h_tot, n_samp):
                if n_samp < 2 * min_leaf:
                    return None
                G_L = torch.cumsum(G_mat, dim=1)
                H_L = torch.cumsum(H_mat, dim=1)
                G_R = g_tot - G_L
                H_R = h_tot - H_L
                parent_score = (g_tot * g_tot) / (h_tot + l2)
                gain = (G_L * G_L) / (H_L + l2) + (G_R * G_R) / (H_R + l2) - parent_score
                ok = valid_split & (H_L >= 1e-2) & (H_R >= 1e-2)
                gain = torch.where(ok, gain, torch.tensor(-1.0, device=dev, dtype=torch.float64))
                flat_pos = int(torch.argmax(gain).item())
                best_g = float(gain.view(-1)[flat_pos].item())
                if best_g <= 1e-7:
                    return None
                bf = flat_pos // 256
                bb = flat_pos % 256
                return best_g, bf, bb, float(G_L[bf, bb].item()), float(H_L[bf, bb].item()), float(G_R[bf, bb].item()), float(H_R[bf, bb].item())

            # サンプル数管理のため count もヒストグラムに含められるように、最良葉分割ループを回す
            # ノード情報: [nid, sample_indices, G_mat, H_mat, g_tot, h_tot, split_candidate]
            sp0 = best_split_for_node(G0, H0, g_sum0, h_sum0, N)
            active = {}
            if sp0 is not None:
                active[nid0] = (root_idx, G0, H0, g_sum0, h_sum0, sp0)
            leaf_samples = {nid0: root_idx}

            while len(tree.value) + 2 <= 2 * self.max_leaf_nodes - 1 and active and (len(leaf_samples) < self.max_leaf_nodes):
                # 最も gain が大きい葉を選ぶ
                best_nid = max(active, key=lambda k: active[k][5][0])
                idx_p, Gp, Hp, g_p, h_p, (bgain, bf, bb, gl, hl, gr, hr) = active.pop(best_nid)
                go_l = Xb[idx_p, bf] <= bb
                n_l = int(go_l.sum().item())
                n_r = len(idx_p) - n_l
                if n_l < min_leaf or n_r < min_leaf:
                    continue

                del leaf_samples[best_nid]
                idx_l = idx_p[go_l]
                idx_r = idx_p[~go_l]

                # 小さい側だけヒストグラム計算し、大きい側は引き算で求める
                if n_l <= n_r:
                    Gl, Hl = self._hist(Xb[idx_l], g[idx_l], h[idx_l], F, feat_off, n_bins_tot)
                    Gr, Hr = Gp - Gl, Hp - Hl
                else:
                    Gr, Hr = self._hist(Xb[idx_r], g[idx_r], h[idx_r], F, feat_off, n_bins_tot)
                    Gl, Hl = Gp - Gr, Hp - Hr

                gl_t = float(g[idx_l].sum().item())
                hl_t = float(h[idx_l].sum().item())
                gr_t = float(g[idx_r].sum().item())
                hr_t = float(h[idx_r].sum().item())

                val_l = float(np.clip(-self.lr * gl_t / (hl_t + l2), -1.5, 1.5))
                val_r = float(np.clip(-self.lr * gr_t / (hr_t + l2), -1.5, 1.5))
                lid = tree.add_node(val=val_l, leaf=True)
                rid = tree.add_node(val=val_r, leaf=True)

                tree.leaf[best_nid] = False
                tree.feat[best_nid] = bf
                tree.thr[best_nid] = float(edges[bf][bb])
                tree.left[best_nid] = lid
                tree.right[best_nid] = rid
                tree.miss_left[best_nid] = False

                leaf_samples[lid] = idx_l
                leaf_samples[rid] = idx_r

                spl = best_split_for_node(Gl, Hl, gl_t, hl_t, n_l)
                if spl is not None:
                    active[lid] = (idx_l, Gl, Hl, gl_t, hl_t, spl)
                spr = best_split_for_node(Gr, Hr, gr_t, hr_t, n_r)
                if spr is not None:
                    active[rid] = (idx_r, Gr, Hr, gr_t, hr_t, spr)

            # 学習セットへの更新(GPU 上の葉インデックスに直接加算)
            for nid, idxs in leaf_samples.items():
                raw[idxs] += tree.value[nid]
            self.trees.append(tree)

            if has_val:
                # 検証セットへこの1木を適用
                nd = np.zeros(len(yt_v), dtype=np.int32)
                act = np.ones(len(yt_v), dtype=bool)
                t_lf = np.array(tree.leaf, dtype=bool)
                t_ft = np.array(tree.feat, dtype=np.int32)
                t_th = np.array(tree.thr, dtype=np.float64)
                t_l = np.array(tree.left, dtype=np.int32)
                t_r = np.array(tree.right, dtype=np.int32)
                t_v = np.array(tree.value, dtype=np.float32)
                while act.any():
                    k = nd[act]
                    lf = t_lf[k]
                    x_col = X_val[act, t_ft[k]]
                    nxt = np.where(lf, k, np.where(x_col <= t_th[k], t_l[k], t_r[k]))
                    nd[act] = nxt
                    a2 = act.copy()
                    a2[act] = ~lf
                    act = a2
                raw_v += torch.from_numpy(t_v[nd]).to(dev)
                if (it + 1) % 5 == 0 or it == self.max_iter - 1:
                    vloss = float(torch.nn.functional.binary_cross_entropy_with_logits(raw_v, yt_v).item())
                    if vloss < best_loss - 1e-5:
                        best_loss = vloss
                        best_n = len(self.trees)
                        bad = 0
                    else:
                        bad += 5
                        if self.early_stopping and bad >= self.n_iter_no_change:
                            self.trees = self.trees[:best_n]
                            break
        return self

    def export_npz(self, path, X_check=None):
        vals, feats, thrs, lefts, rights, leafs, mls, offs = [], [], [], [], [], [], [], [0]
        for tr in self.trees:
            vals.extend(tr.value)
            feats.extend(tr.feat)
            thrs.extend(tr.thr)
            lefts.extend(tr.left)
            rights.extend(tr.right)
            leafs.extend(tr.leaf)
            mls.extend(tr.miss_left)
            offs.append(len(vals))
        d = dict(
            value=np.array(vals, dtype=np.float64),
            feat=np.array(feats, dtype=np.int32),
            thr=np.array(thrs, dtype=np.float64),
            left=np.array(lefts, dtype=np.int32),
            right=np.array(rights, dtype=np.int32),
            leaf=np.array(leafs, dtype=bool),
            miss_left=np.array(mls, dtype=bool),
            off=np.array(offs, dtype=np.int64),
            base=np.array(self.base, dtype=np.float64),
        )
        if X_check is not None:
            d["X"] = np.asarray(X_check, dtype=np.float64)
            d["p"] = self.predict_proba(d["X"])[:, 1]
        np.savez(path, **d)
        return path

    def predict_proba(self, X):
        X = np.asarray(X, np.float64)
        n = len(X)
        raw = np.full(n, self.base, dtype=np.float64)
        has_nan = bool(np.isnan(X).any())
        for tr in self.trees:
            t_lf = np.array(tr.leaf, dtype=bool)
            t_ft = np.array(tr.feat, dtype=np.int32)
            t_th = np.array(tr.thr, dtype=np.float64)
            t_l = np.array(tr.left, dtype=np.int32)
            t_r = np.array(tr.right, dtype=np.int32)
            t_ml = np.array(tr.miss_left, dtype=bool)
            t_v = np.array(tr.value, dtype=np.float64)
            node = np.zeros(n, dtype=np.int32)
            act = np.ones(n, dtype=bool)
            rows = np.arange(n, dtype=np.int32)
            while act.any():
                k = node[act]
                lf = t_lf[k]
                x = X[rows[act], t_ft[k]]
                go_left = np.where(np.isnan(x), t_ml[k], x <= t_th[k]) if has_nan else (x <= t_th[k])
                node[act] = np.where(lf, k, np.where(go_left, t_l[k], t_r[k]))
                a2 = act.copy()
                a2[act] = ~lf
                act = a2
            raw += t_v[node]
        p = 1.0 / (1.0 + np.exp(-raw))
        return np.stack([1.0 - p, p], axis=1)


def make(seed):
    b = G.gen_batch(seed)
    idx = R.build_index(b["pages"])
    b["index"] = idx
    X_full = R.pair_features(b)
    Xs = [X_full.reshape(-1, X_full.shape[-1])]
    ys = [b["rel"].reshape(-1)]
    # 同じページ群から単一クエリ検索 (n_sib=1, 項目順シャッフルあり) も生成し、rel_free 向けに学習させる
    rng = np.random.default_rng(seed + 100000)
    U = b["units"]
    if len(U) > 0:
        picks = rng.choice(len(U), min(8, len(U)), replace=False)
        for pick in picks:
            u0 = dict(U[pick])
            fs0 = list(u0["fields"])
            if len(fs0) > 1 and rng.random() < 0.35:
                rot = int(rng.integers(1, len(fs0)))
                fs0 = fs0[rot:] + fs0[:rot]
            u0["fields"] = fs0
            tk_s = {"pages": b["pages"], "units": [u0], "procs": {u0["pid"]: b["procs"].get(u0["pid"], [])}, "index": idx}
            Xs.append(R.pair_features(tk_s).reshape(-1, X_full.shape[-1]))
            ys.append(b["rel"][pick:pick + 1].reshape(-1))
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0), seed


def rule(tk): return np.array([[R.rule_score(u["fields"], p["text"], True, p.get("lp")) for p in tk["pages"]] for u in tk["units"]])


def model_scorer(m, cols=None):
    def f(tk):
        X = R.pair_features(tk); x = X.reshape(-1, X.shape[-1]); return m.predict_proba(x if cols is None else x[:, cols])[:, 1].reshape(X.shape[:2])
    return f


def make_scorers(models):
    return {"規則(学習なし)": rule, "規則 + 前後2ページ": lambda tk: R.neighbor(tk, rule(tk)), "珍しさで重みづけ(学習なし)": lambda tk: R.pair_features(tk)[:, :, 20],
            "学習: 木(全部)": model_scorer(models["hgb"]),
            "学習: 木(手続名なし)": model_scorer(models["hgb_noproc"], NOPROC),
            "学習: 木(ページ単独)": model_scorer(models["hgb_noctx"], NOCTX)}


if __name__ == "__main__":
    n, state, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; srcs = sys.argv[4:]
    t0 = time.time()
    workers = min(8, os.cpu_count() or 4)
    with Pool(workers) as pool: parts = pool.map(make, range(1000, 1000 + n), chunksize=4)
    val = [p for p in parts if p[2] % 7 == 0]; tr = [p for p in parts if p[2] % 7]
    X = np.concatenate([p[0] for p in tr]); y = np.concatenate([p[1] for p in tr])
    Xv = np.concatenate([p[0] for p in val]); yv = np.concatenate([p[1] for p in val])
    print("train batches", len(tr), "pairs", len(y), "positives", int(y.sum()), "| gen+feat", round(time.time() - t0, 1), "s", flush=True)

    t0 = time.time(); models = {}
    for k, cols in (("hgb", None), ("hgb_noproc", NOPROC), ("hgb_noctx", NOCTX)):
        X_in = X if cols is None else X[:, cols]
        Xv_in = Xv if cols is None else Xv[:, cols]
        m = TorchHistGBDT(**HP).fit(X_in, y, Xv_in, yv)
        print(f"  {k}: {len(m.trees)} trees", flush=True)
        models[k] = m
    print("fit", round(time.time() - t0, 1), "s", flush=True)

    npz_path = out + "_trees.npz"
    models["hgb"].export_npz(npz_path, X_check=Xv[:min(2000, len(Xv))])
    chk_m = r2_np.TreeEnsemble(npz_path)
    diff = float(np.abs(chk_m.predict(Xv[:min(2000, len(Xv))]) - models["hgb"].predict_proba(Xv[:min(2000, len(Xv))])[:, 1]).max())
    print("exported", npz_path, "| npz parity max diff:", diff, flush=True)

    scorers = make_scorers(models)
    res = {"train_pairs": int(len(y)), "train_pos": int(y.sum()), "feats": R.FEATS}
    vb = [G.gen_batch(p[2]) for p in val[:40]]; res["synth_val"] = {}
    print("== 合成データ(取り置き)", len(vb), "一式")
    for k, s in scorers.items(): res["synth_val"][k] = {kk: v for kk, v in R.report(k, vb, s).items() if kk != "per_area"}

    if srcs:
        st = R.load_state(state); is_dev = lambda a: int(hashlib.md5(a.encode()).hexdigest(), 16) % 2 == 0
        for src in srcs:
            T = R.tasks(st, src); res[src] = {}
            for part, sel in (("dev", [t for t in T if is_dev(t["area"])]), ("test", [t for t in T if not is_dev(t["area"])]), ("all", T)):
                print(f"== C / {src} / {part}: 領域", [t["area"] for t in sel] if part != "all" else len(sel)); res[src][part] = {}
                for k, s in scorers.items(): res[src][part][k] = R.report(k, sel, s)

    # 特徴の効き(合成の取り置き)
    def _ap(y_true, y_score):
        o = np.argsort(-y_score, kind="stable")
        h = y_true[o]
        return float((np.cumsum(h) / (np.arange(len(h)) + 1) * h).sum() / max(h.sum(), 1))
    base = _ap(yv, chk_m.predict(Xv)); rng = np.random.default_rng(0); imp = {}
    for i, f in enumerate(R.FEATS):
        Xp = Xv.copy(); Xp[:, i] = rng.permutation(Xp[:, i])
        imp[f] = round(float(base - _ap(yv, chk_m.predict(Xp))), 4)
    res["synth_pair_AP"] = round(float(base), 4); res["importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    print("pair AP on synth val", res["synth_pair_AP"], "| top features", list(res["importance"].items())[:12])
    pickle.dump(models, open(out + ".pkl", "wb"))
    json.dump(res, open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("RELDONE", flush=True)
