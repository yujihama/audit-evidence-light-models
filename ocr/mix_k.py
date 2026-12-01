"""A(番号向けの軽い読み取り)に、PP-OCRv5 の認識を「日本語らしい行の上位 K 本」だけ足したときの本文を作る。
A の読みで □(読まない字)が半分以上の行を日本語の行とみなし、背の高い順に K 本を PP-OCRv5 の読みに差し替える。
usage: python mix_k.py BOX_PREFIX c_state.pkl A_TAG K [K ...]   (K=0 は日本語の行すべて)"""
import glob, json, pickle, sys
import numpy as np
boxes = {}
for f in glob.glob(sys.argv[1] + ".*.json"): boxes.update({int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()})
st = pickle.load(open(sys.argv[2], "rb")); tag = sys.argv[3]; layer = st["TXT"]["layer"]
for K in map(int, sys.argv[4:]):
    out = {}; n_pp = 0; n_ja = 0
    for i, b in boxes.items():
        n = len(b["boxes"]); a = st["TXT"][tag][i].split("\n")[:n]; a += [""] * (n - len(a))
        hs = np.array([np.linalg.norm(np.array(q[3]) - np.array(q[0])) for q in b["boxes"]]) if n else np.zeros(0)
        ja = [k for k in range(n) if not a[k] or a[k].count("□") * 2 >= len(a[k])]; n_ja += len(ja)
        pick = sorted(ja, key=lambda k: -hs[k]); pick = set(pick if K == 0 else pick[:K]); n_pp += len(pick)
        out[i] = "\n".join(b["txts"][k] if k in pick else a[k] for k in range(n)) + "\n" + layer.get(i, "")
    name = f"{tag}+pp{'all' if K == 0 else K}"; st["TXT"][name] = out
    print(f"{name}: PP-OCRv5 で読む行 {n_pp / len(boxes):.1f} 本/ページ(日本語らしい行 {n_ja / len(boxes):.1f} 本/ページ、全 {sum(len(b['boxes']) for b in boxes.values()) / len(boxes):.1f} 本)", flush=True)
pickle.dump(st, open(sys.argv[2], "wb")); print("MIXDONE")
