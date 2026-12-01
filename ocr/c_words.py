"""検証データ C の PDF のうち文字層を持つページについて、語ごとの位置と文字を取り出す(OCR の採点用の正解。学習には使わない)。
usage: python c_words.py c_eval.json OUT.json   → {ページ番号: {"wh": [w, h], "words": [[x0, y0, x1, y1, 文字, 行の番号], ...]}}(座標は cpages/NNNN.jpg の画素)"""
import glob, json, sys
import fitz
rows = json.load(open(sys.argv[1], encoding="utf-8"))["rows"]; out = {}; cache = {}; S = 150 / 72
for i, r in enumerate(rows):
    sd = glob.glob(f"/content/iatest/datasets/{r['set']}_検証データ_小_実務版")[0]; path = f"{sd}/C_実務版_難/{r['file']}"
    if not path.lower().endswith(".pdf"): continue
    doc = cache.get(path) or fitz.open(path); cache[path] = doc; pg = doc[r["page"] - 1]; ws = pg.get_text("words")
    if not ws: continue
    W, H = pg.rect.width * S, pg.rect.height * S; M = pg.rotation_matrix; k = (r["rot"] // 90) % 4; words = []; lines = {}
    for x0, y0, x1, y1, t, b, l, _ in ws:
        q = fitz.Rect(x0, y0, x1, y1) * M; q.normalize(); bx = [q.x0 * S, q.y0 * S, q.x1 * S, q.y1 * S]; w, h = W, H
        for _ in range(k): bx = [h - bx[3], bx[0], h - bx[1], bx[2]]; w, h = h, w   # 画像を時計回りに 90 度回したときの座標
        words.append([round(v, 1) for v in bx] + [t, lines.setdefault((b, l), len(lines))])
    w, h = (W, H) if k % 2 == 0 else (H, W); out[i] = {"wh": [round(w), round(h)], "rot": r["rot"], "prot": pg.rotation, "words": words}
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("WORDSDONE pages", len(out), "words", sum(len(v["words"]) for v in out.values()), "回転ありのページ", sum(1 for v in out.values() if v["rot"] or v["prot"]))
