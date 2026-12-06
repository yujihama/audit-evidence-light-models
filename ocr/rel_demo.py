"""簡易アプリの関連判定の部分。自由な文のクエリから、関連する文書とページを推定する。
  クエリ → 学習したモデル qsplit が「照合に使う語」に分ける(文の区切り方の手書きの規則は使わない)→ 関連判定 r2 がページごとの得点を出す(rel/r2_np.py。scikit-learn なし)→ 文書(ファイル)ごとにまとめる。
  探す範囲: (1) 検証データ C の 425 ページ(文字は、いまの本体 checks.OcrPlus の読み取り結果 results_w/plus_latest.json) (2) 画面から自分で追加したページ(add()。サーバを止めると消える)。"""
import os, threading, time
import numpy as np
import rel_free as F, qsplit
R = F.R; ST, PAGES = F.load_pool(); PAGES_IDX = R.build_index(PAGES) if PAGES else None
SP = qsplit.Splitter("models/q1/qsplit.onnx"); NAMES = {"id": "番号", "date": "日付", "amt": "金額", "name": "固有の語", "doc": "文書の名前"}
FILES = sorted({p["file"] for p in PAGES}); ADDED = []; LOCK = threading.Lock(); BASE = 100000   # 追加したページの番号は BASE から


def _bg(v): v = R.nz(v); return [v[i:i + 2] for i in range(len(v) - 1)] or [v]


def add(doc, raw, jpg, lines, ms):
    """追加したページを 1 枚入れる。doc = 文書の名前(同じ名前のページは、入れた順に 1 つの文書のページとして扱う)。"""
    with LOCK:
        n = sum(p["file"] == doc for p in ADDED) + 1; ADDED.append({"file": doc, "page": n, "text": R.nz(raw), "raw": raw, "i": BASE + len(ADDED), "area": "追加", "lp": None, "jpg": jpg, "lines": lines, "ms": ms}); return {"ok": True, "doc": doc, "page": n, "lines": lines, "ms": ms}


def added():
    d = {}
    for p in ADDED: d.setdefault(p["file"], []).append(p)
    return {"docs": [{"name": f, "pages": len(v), "lines": sum(p["lines"] for p in v)} for f, v in d.items()], "n_pages": len(ADDED), "base": {"files": len(FILES), "pages": len(PAGES)}}


def clear():
    with LOCK: ADDED.clear()
    return {"ok": True}


def image(i): return ADDED[i - BASE]["jpg"] if BASE <= i < BASE + len(ADDED) else None


def query(text, scope="all", top_docs=8, top_pages=4):
    """scope: all = 検証データ + 追加したページ、added = 追加したページだけ、base = 検証データだけ"""
    t0 = time.time(); text = (text or "").strip()
    with LOCK:
        added_snap = list(ADDED)
    pool = ([] if scope == "added" else PAGES) + ([] if scope == "base" else added_snap)
    if not text: return {"error": "クエリを入力してください"}
    if not pool: return {"error": "探す範囲にページがありません。ページを追加するか、検証データを範囲に含めてください"}
    fs, names, spans = SP.fields(text); t1 = time.time(); real = [f for f in fs if f[1]]
    if not real and not names: return {"error": "クエリの中に、照合に使える語(番号・日付・金額・名前・文書の名前)が見つかりませんでした", "spans": spans, "ms": round((time.time() - t0) * 1000)}
    idx = PAGES_IDX if (scope != "added" and (scope == "base" or not added_snap)) else None
    S = F.score(fs, names, pool, index=idx); docs = F.by_doc(S, pool, top_pages)[:top_docs]; ngs = [(n, _bg(n)) for n in names]; byi = {p["i"]: p for p in pool}
    for d in docs:
        mine = byi[d["pages"][0]["i"]]["area"] == "追加"; d["name"] = d["file"] if mine else os.path.basename(d["file"]); d["folder"] = "自分で追加した文書" if mine else os.path.dirname(d["file"]); d["score"] = round(d["score"], 3); d["mine"] = mine
        for p in d["pages"]:
            pg = byi[p["i"]]; t = pg["text"]; p["hits"] = [f[1] for f in real if R.match(f, t) > 0] + [n for n, g in ngs if sum(b in t for b in g) / len(g) >= 0.7]; p["head"] = " ".join(pg["raw"].split())[:70]; p["img"] = f"/rel/img/{p['i']}" if mine else f"/page/{p['i']}"
    return {"spans": spans, "fields": [{"type": f[0], "label": NAMES[f[0]], "value": f[1], "forms": sorted(f[2])[:6]} for f in real], "names": names, "docs": docs, "n_pages": len(pool), "n_files": len({p["file"] for p in pool}), "ms": round((time.time() - t0) * 1000), "ms_split": round((t1 - t0) * 1000, 1)}
