"""読みにくくしたページ(正解つき、学習に使っていない元ページ 300〜399)を、本体(checks.OcrPlus)にページごと通して採点する。振り分けなしと、振り分けあり(v3 → h1)を比べる。
  指標: (1) 書いた文字列のうち、ページの読みに含まれた割合 (2) 行の正しさ(読みが、書いた文字列を 4 個まで続けたものに一致) (3) 誤りの行のうち「要確認」に入った割合。
usage: python eval_gen_plus.py SRC_DIR EDIT_DIR LINE.onnx DET.onnx CHECK.onnx SECOND.onnx VER.onnx HARD.onnx [TAU ...]"""
import collections, glob, json, os, sys, time
import pin
import numpy as np, cv2
import wordeval as W
from checks import OcrPlus
src, edit, line, det, chk, sec, ver, hard = sys.argv[1:9]; taus = [float(v) for v in sys.argv[9:]] or [0.5]
pipes = [("振り分けなし", OcrPlus(line, det, chk, second=sec))] + [(f"振り分けあり(しきい値 {t})", OcrPlus(line, det, chk, second=sec, route=(ver, hard), tau=t, second_skip=float(os.environ["SECOND_SKIP"]) if os.environ.get("SECOND_SKIP") else None, route_skip=float(os.environ["ROUTE_SKIP"]) if os.environ.get("ROUTE_SKIP") else None)) for t in taus]


def made_of(t, G, k=4):
    if not t: return False
    ok = {0: 0}
    for i in range(len(t)):
        if i not in ok or ok[i] >= k: continue
        for g in G:
            if t.startswith(g, i): j = i + len(g); ok[j] = min(ok.get(j, 9), ok[i] + 1)
    return len(t) in ok


files = [f for f in sorted(glob.glob(f"{edit}/p*_*.jpg")) + sorted(glob.glob(f"{src}/p*.png")) if int(os.path.basename(f)[1:5]) >= 300]; R = {nm: collections.defaultdict(collections.Counter) for nm, _ in pipes}
for f in files:
    b = os.path.basename(f)[:-4]; pid, _, style = b.partition("_"); style = style or "元のまま"; meta = json.load(open(f"{src}/{pid}.json", encoding="utf-8")); G = sorted({W.norm(s) for s in meta["strings"] if W.norm(s)}, key=len, reverse=True); g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE)
    for nm, p in pipes:
        r = p(g); T = [W.norm(o["text"]) for o in r]; page = "\n".join(T)
        for key in (style, "全体(読みにくくしたもの)" if style != "元のまま" else "全体(元のまま)", "手書き風" if meta["hand"] else "印字"):
            c = R[nm][key]; c["文字列"] += len(G); c["読めた文字列"] += sum(s in page for s in G)
            for o, t in zip(r, T):
                if not t: continue
                ok = made_of(t, G); c["行"] += 1; c["誤り"] += not ok; c["要確認"] += o["check"]; c["要確認の誤り"] += (not ok) and o["check"]; c["h1"] += o["reader"] == "hard"
print(f"ページ {len(files)}")
for key in sorted(R[pipes[0][0]]):
    print(f"== {key}(文字列 {R[pipes[0][0]][key]['文字列']})")
    for nm, p in pipes: c = R[nm][key]; print(f"  {nm}: 読めた文字列 {c['読めた文字列'] / max(c['文字列'], 1):.1%} | 行 {c['行']}、行の誤り率 {c['誤り'] / max(c['行'], 1):.1%}、h1 が読んだ行 {c['h1'] / max(c['行'], 1):.1%} | 要確認 {c['要確認'] / max(c['行'], 1):.1%}、誤りのうち要確認に入った割合 {c['要確認の誤り'] / max(c['誤り'], 1):.1%}、要確認でない行の誤り率 {(c['誤り'] - c['要確認の誤り']) / max(c['行'] - c['要確認'], 1):.2%}")
for nm, p in pipes: print(f"{nm}: {1000 * sum(p.t) / len(files):.0f} ms/ページ(うち振り分けと読み直し {1000 * p.t[6] / len(files):.0f})")
