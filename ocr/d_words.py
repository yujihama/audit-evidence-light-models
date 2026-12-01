"""検証データ C(読みにくい版)の各ページに対応する、D(読みやすい対照版)の同じファイル・同じページの文字層を取り出す(OCR の採点用の正解の候補。学習には使わない)。
C の文字層は、わざと画像と違う内容にしてあるページがあるので、正解には使えない。
usage: python d_words.py c_eval.json OUT.json   → {ページ番号: {"same": D に同名ファイルがあり同じページ数か, "img_cov": 画像が占める割合, "words": [[x0, y0, x1, y1, 文字, 行番号]]}}(座標は D のページを 150dpi にしたときの画素)"""
import glob, json, os, sys
import fitz
rows = json.load(open(sys.argv[1], encoding="utf-8"))["rows"]; out = {}; cache = {}; S = 150 / 72; stat = {"C のページ": len(rows), "D に同じファイル": 0, "ページ数も同じ": 0, "文字層あり": 0}
for i, r in enumerate(rows):
    sd = glob.glob(f"/content/iatest/datasets/{r['set']}_検証データ_小_実務版")[0]; pc = f"{sd}/C_実務版_難/{r['file']}"; pd = f"{sd}/D_実務版_対照/{r['file']}"
    if not pd.lower().endswith(".pdf") or not os.path.exists(pd): continue
    stat["D に同じファイル"] += 1
    try: doc = cache.get(pd) or fitz.open(pd); cache[pd] = doc; dc = cache.get(pc) or fitz.open(pc); cache[pc] = dc
    except Exception as e: print("ERR", pd, e); continue
    if len(doc) != len(dc) or doc.needs_pass: continue
    stat["ページ数も同じ"] += 1; pg = doc[r["page"] - 1]; ws = pg.get_text("words"); M = pg.rotation_matrix; words = []; lines = {}; area = sum(abs(fitz.Rect(b["bbox"]).get_area()) for b in pg.get_text("dict")["blocks"] if b["type"] == 1) / max(pg.rect.get_area(), 1)
    for x0, y0, x1, y1, t, b, l, _ in ws:
        q = fitz.Rect(x0, y0, x1, y1) * M; q.normalize(); words.append([round(q.x0 * S, 1), round(q.y0 * S, 1), round(q.x1 * S, 1), round(q.y1 * S, 1), t, lines.setdefault((b, l), len(lines))])
    stat["文字層あり"] += bool(words); out[i] = {"wh": [round(pg.rect.width * S), round(pg.rect.height * S)], "img_cov": round(area, 3), "prot": pg.rotation, "words": words}
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("DWORDSDONE", stat, "語", sum(len(v["words"]) for v in out.values()))
