"""自由な文のクエリから、関連する文書とページを推定する部品(CPU)。
  クエリを「照合に使う語」に分けるのは学習したモデル(qsplit)。分けた語を、関連判定 r2 が使う「項目」の形にして、ページごとの得点を出す。文書(ファイル)の得点は、その中のページの最高点。
  検索の対象は、あらかじめ読み取ってあるページの集まり(簡易アプリでは検証データ C の 425 ページ。文字は今の本体の読み取り結果)。"""
import json, os, pickle, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rel"))
import relcore as R, r2_np


def _resolve(path):
    if os.path.exists(path):
        return path
    ev = os.environ.get("EV_DIR", r"C:\Users\nyham\evidence_gpu")
    alt = os.path.join(ev, "ocr", path)
    return alt if os.path.exists(alt) else path


def load_pool(state="c_state_slim.pkl", result="results_w/plus_latest.json"):
    """→ (ST, ページの一覧 [{file, page, text, i, area, raw}])"""
    state_p, res_p = _resolve(state), _resolve(result)
    if not (os.path.exists(state_p) and os.path.exists(res_p)): return {}, []   # 検証データを置いていないとき(公開版)。探す範囲は、自分で追加したページだけになる
    ST = pickle.load(open(state_p, "rb")); res = {int(k): v for k, v in json.load(open(res_p, encoding="utf-8")).items()}; pages = []
    for i, r in enumerate(ST["RC"]): raw = "\n".join(o["text"] for o in res.get(i, [])); pages.append({"file": r["file"], "page": r["page"], "text": R.nz(raw), "raw": raw, "i": i, "area": r["set"], "lp": None})
    return ST, pages


def score(fields, names, pages, index=None):
    """fields: R.fields と同じ形 [(型, 値, 表記の集合)](1 つ目が主の語)。names: 文書の名前。→ ページごとの得点 [P]"""
    tk = {"pages": pages, "units": [{"pid": "X", "unit": fields[0][1] if fields else "", "fields": fields or [("name", "", set())]}], "procs": {"X": names} if names else {}}
    if index is not None:
        tk["index"] = index
    X = R.pair_features(tk)
    Xf = X.reshape(-1, X.shape[-1])
    p = r2_np.predict(Xf).reshape(-1)
    # 複数項目一致でシグモイド確率が 0.999 付近に飽和した際、実一致重み W(feat 20)・完全一致率(feat 48)で同点順位崩れを防ぐ
    if len(p) > 1:
        tie = 1e-4 * np.clip(Xf[:, 20], 0.0, 20.0) + 5e-5 * Xf[:, 48] + 2e-5 * Xf[:, 40]
        p = np.clip(p * (1.0 - 2.5e-3) + tie, 0.0, 1.0)
    return p


def by_doc(S, pages, top_pages=3):
    """ページの得点 → 文書(ファイル)ごとにまとめる。[{file, score, pages: [(ページ番号, 得点, 番号 i)]}](得点の高い順)"""
    d = {}
    for p, s in zip(pages, S): d.setdefault(p["file"], []).append((float(s), p["page"], p["i"]))
    out = [{"file": f, "score": max(v)[0], "pages": [{"page": pg, "score": round(sc, 3), "i": i} for sc, pg, i in sorted(v, reverse=True)[:top_pages]], "n_pages": len(v)} for f, v in d.items()]
    return sorted(out, key=lambda o: -o["score"])


def ap(S, rel):
    o = np.argsort(-S, kind="stable"); h = rel[o]; return float((np.cumsum(h) / (np.arange(len(h)) + 1) * h).sum() / max(rel.sum(), 1))
