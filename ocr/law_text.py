"""読み手の「文脈つきの追加学習」の元にする、法令の文を取り出す(GPU は不要)。
  e-Gov 法令検索の「全法令データ(XML)一括ダウンロード」の all_xml.zip から、条文の文(Sentence)を取り出す。
  法令の文は、そのままは学習に使わない。law_gen.py が、手元の文書生成 LLM で伏せて埋め直す・参考にして新しく書く。ここで書くのはその材料と、重なりの検査(law_filter.py)の相手。
usage: python law_text.py all_xml.zip OUT_DIR [1 つの法令から材料に取る文の数 PER=40]
  → OUT_DIR/law_all.txt(全部の文。重なりの検査用)、OUT_DIR/law_src.txt(材料。30〜150 字で、かなを含む文を、法令ごとに等間隔に PER 個まで)"""
import re, sys, unicodedata, zipfile
from xml.etree import ElementTree as ET
zp, out = sys.argv[1:3]; PER = int(sys.argv[3]) if len(sys.argv) > 3 else 40; KANA = re.compile(r"[ぁ-ん]"); z = zipfile.ZipFile(zp); names = sorted(n for n in z.namelist() if n.endswith(".xml")); seen = set(); nl = 0
with open(f"{out}/law_all.txt", "w", encoding="utf-8") as fa, open(f"{out}/law_src.txt", "w", encoding="utf-8") as fs:
    for k, n in enumerate(names):
        lid = n.split("/")[-1].split("_")[0]
        if lid in seen: continue   # 同じ法令の別の時点の版は 1 つだけ
        seen.add(lid)
        try: root = ET.fromstring(z.read(n))
        except ET.ParseError: continue
        for p in root.iter():
            for rt in [c for c in p if c.tag == "Rt"]: p.remove(rt)   # ふりがなは除く
        ss = []
        for s in root.iter("Sentence"):
            t = unicodedata.normalize("NFKC", "".join(s.itertext())).strip()
            if len(t) >= 8 and "\n" not in t: ss.append(t)
        for t in ss: fa.write(t + "\n")
        cand = [t for t in dict.fromkeys(ss) if 30 <= len(t) <= 150 and KANA.search(t) and "削除" not in t]
        for t in cand[::max(1, len(cand) // PER)][:PER]: fs.write(t + "\n"); nl += 1
        if k % 2000 == 0: print(k, len(names), "法令", len(seen), "材料の文", nl, flush=True)
print("LAWTEXT DONE 法令", len(seen), "材料の文", nl)
