"""自由な文のクエリでの関連判定を、検証データ C で測る。正解のある 127 単位について、1 単位 = 1 クエリとして、
  (a) 分け方の正解(サンプル表の列そのまま)を使った場合 と (b) 自由な文にして、学習したモデル(qsplit)で分けた場合 を比べる。検索の対象は 手続のある領域のページ / 全 425 ページ の 2 通り。
  自由な文は、想定する証跡の名前・サンプル名・サンプルの値を、学習に使っていない言い回しでつないで作る(mk_query)。
usage: python rel_free_eval.py [QSPLIT.onnx] [RESULT.json]"""
import sys
import numpy as np
import rel_free as F

R = F.R
res_arg = sys.argv[2] if len(sys.argv) > 2 else "results_w/plus_latest.json"
ST, pages = F.load_pool("c_state_slim.pkl", res_arg)
byarea = {}
for p in pages: byarea.setdefault(p["area"], []).append(p)
pages_idx = R.build_index(pages) if pages else None
area_idx = {a: R.build_index(ps) for a, ps in byarea.items()}
TEMPL = ["{docs}を見たい。対象は{unit}({vals})。", "{unit}の件で、{vals}が載っている{docs}はどれですか", "{vals}、{unit}について{docs}を確認したいので、該当するページを出してください", "監査手続のため {docs} のうち {unit} {vals} に当たるものを探しています"]


def mk_query(names, unit, raw, k):
    docs = "や".join(names[:2]) if names else "証跡"; vals = "、".join(str(v) for v in raw if str(v).strip()) or "指定なし"; return TEMPL[k % len(TEMPL)].format(docs=docs, unit=unit, vals=vals)


split = None
if len(sys.argv) > 1 and sys.argv[1] and sys.argv[1] != "-":
    import qsplit
    split = qsplit.Splitter(sys.argv[1])
RES = {k: [] for k in ("正解の分け方 / 領域の中", "正解の分け方 / 全ページ", "モデルで分ける / 領域の中", "モデルで分ける / 全ページ", "分けない(文全体を 1 語) / 全ページ")}; TOP = {k: [] for k in RES}; n = 0; shown = 0
for u in ST["UN"]:
    if not (u["has_q"] and u["loc"]): continue
    a, pid, unit = u["area"], u["pid"], u["unit"]; q = ST["SQ"][(a, pid, unit)]; names = ST["Q"][a].get(pid, []); fs = R.fields(unit, q); n += 1; text = mk_query(names, unit, q["raw"] if "raw" in q else list(q.values()), n)
    for tag, pool, idx in (("領域の中", byarea[a], area_idx[a]), ("全ページ", pages, pages_idx)):
        rel = np.array([(p["file"], p["page"]) in u["loc"] for p in pool]); docrel = {p["file"] for p in pool if (p["file"], p["page"]) in u["loc"]}
        cand = [("正解の分け方", fs, names)]
        if split is not None: f2, n2, _ = split.fields(text); cand.append(("モデルで分ける", f2, n2))
        if tag == "全ページ": cand.append(("分けない(文全体を 1 語)", [("name", R.nz(text), {R.nz(text)})], []))
        for nm, f_, n_ in cand: S = F.score(f_, n_, pool, index=idx); RES[f"{nm} / {tag}"].append(F.ap(S, rel)); TOP[f"{nm} / {tag}"].append(F.by_doc(S, pool)[0]["file"] in docrel)
    if split is not None and shown < 6: shown += 1; print("例:", text, "→", [(t, v) for t, v, _ in f2], "| 文書名", n2)
print("単位(クエリ)", n)
for k in RES:
    if RES[k]: print(f"  {k}: ページの AP {np.mean(RES[k]):.4f}、1 位の文書が正解 {np.mean(TOP[k]):.1%}")
