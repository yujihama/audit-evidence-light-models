"""英数字の専門の読み手 e1 を、汎用 g3f と組み合わせたときの効果を、検証データ C で測る。
  組み合わせ方(規則は「英数字だけの行か」の振り分けだけ): g3f の読みが英数字・記号だけで、e1 の読みに □(日本語)が無い行は、e1 の読みを採る。
  あわせて、2 人の読みが食い違った行を「要確認」にしたときの拾える割合も出す。
usage: python eval_spec.py DET.onnx MAIN_LINE_FAST.onnx SPEC_LINE_FAST.onnx OUT_PREFIX   → OUT_PREFIX.base.json / OUT_PREFIX.spec.json(wordeval / err_class で採点できる形)"""
import json, re, sys
import pin
import numpy as np, cv2
import wordeval as W
from ocr_pipe import LineDet, LineReader, read_page
det = LineDet(sys.argv[1]); g = LineReader(sys.argv[2]); e = LineReader(sys.argv[3]); out = sys.argv[4]; ASCII = re.compile(r"[\x20-\x7e¥]+")


class Both:
    """read_page に渡す読み手。g3f と e1 の両方で読み、振り分けた結果を返す。mode: base = g3f だけ、spec = 振り分け。"""
    def __init__(self): self.mode = "spec"; self.n = [0, 0, 0]   # 行、英数字だけの行、読みが変わった行
    def __call__(self, cs):
        t, c = g(cs); t = list(t); c = np.array(c, np.float64)
        if self.mode == "base": return t, c
        ks = [k for k, s in enumerate(t) if s and ASCII.fullmatch(s)]; self.n[0] += len(t); self.n[1] += len(ks)
        if ks:
            t2, c2 = e([cs[k] for k in ks])
            for k, s2, q in zip(ks, t2, c2):
                if s2 and "□" not in s2 and s2 != t[k]: self.n[2] += 1; t[k] = s2; c[k] = q
        return t, c


rd = Both(); res = {"base": {}, "spec": {}}
for i in sorted(W.WORDS):
    im = cv2.imread(f"cpages/{i:04d}.jpg", cv2.IMREAD_GRAYSCALE); Q = det(im)
    for m in ("base", "spec"): rd.mode = m; res[m][i] = read_page(im, Q, rd)
print("行", rd.n[0], "英数字だけの行", rd.n[1], "e1 で読みが変わった行", rd.n[2])
for m in ("base", "spec"): json.dump(res[m], open(f"{out}.{m}.json", "w", encoding="utf-8"), ensure_ascii=False); print("==", m); W.evaluate(res[m])
