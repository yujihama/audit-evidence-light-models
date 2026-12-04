"""自由な文のクエリを、「照合に使う語」に分ける(CPU、onnxruntime)。分けるのは学習したモデル(train_qsplit.py)で、文の区切り方についての手書きの規則は使わない。
  モデルが出すのは、語の位置と種類(id 番号 / date 日付 / amt 金額 / name 固有の語 / doc 文書の名前)。
  そのあと、種類ごとに「ページの文字と照らすときの表記」を作る(日付なら 2025/06/23・2025年6月23日 など、金額なら桁区切りあり・なし。和暦・税込の金額は、プロファイルの match に書いたときだけ。既定の audit は 2026-12-05 から書いていない)。これは語を分けた後の表記のそろえ方で、関連判定 r2 が今まで使ってきたものと同じ。
usage(単体): python qsplit.py QSPLIT.onnx "文" ["文" ...]"""
import os, re, sys, unicodedata
import numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rel"))
import relcore as R
TYPES = ["id", "date", "amt", "name", "doc"]; NB = 8192


def _kind(c):
    if c.isdigit(): return 1
    if c.isascii() and c.isalpha(): return 2
    o = ord(c)
    if 0x3040 <= o <= 0x309F: return 3
    if 0x30A0 <= o <= 0x30FF: return 4
    if 0x4E00 <= o <= 0x9FFF: return 5
    if c.isspace(): return 6
    return 7


def variants(t, v):
    """種類 t の語 v → r2 の項目 (型, 値, 表記の集合)。日付・金額として数が取り出せなければ、固有の語として扱う。"""
    v = R.nz(v)
    if t == "id": return ("id", v, {v})
    if t == "date":
        base = R.era_base(v); n = [int(x) for x in re.findall(r"\d+", v.replace("元年", "1年") if R.CONV["gannen"] else v)]   # 和暦の一覧は書き方の決めごと(relcore.CONV)から
        if n and base is not None: n[0] += base
        elif re.match(r"[^\d]+\d{1,2}年|[A-Z]\d{1,2}\.", v): return ("date", v, {v})   # 「令和7年6月23日」「R7.6.23」のように年の前に字がある日付で、その和暦の決めごとが無いとき: 西暦に直さず、書いてあるとおりの形だけを探す(直そうとすると 2007 年や 7 月 6 日と取り違える)
        elif len(n) == 3 and n[0] < 100: n[0] += 2000
        if len(n) >= 3 and 1 <= n[1] <= 12 and 1 <= n[2] <= 31: y, mo, d = n[:3]; return ("date", f"{y}/{mo:02d}/{d:02d}", R._dvar(y, mo, d))
        if len(n) == 2 and n[0] >= 1900 and 1 <= n[1] <= 12: y, mo = n; return ("date", f"{y}/{mo:02d}", R._mvar(y, mo))
        if len(n) == 2 and 1 <= n[0] <= 12 and 1 <= n[1] <= 31: mo, d = n; return ("date", f"{mo}月{d}日", {f"{mo}月{d}日", f"/{mo:02d}/{d:02d}", f"/{mo}/{d}", f".{mo:02d}.{d:02d}", f"-{mo:02d}-{d:02d}", f"年{mo:02d}月{d:02d}日"})
    if t == "amt":
        d = re.sub(r"[^\d]", "", v)
        if d: k = int(d) * (10000 if "万" in v else 1); return ("amt", v, R._avar(k))
    v2 = R.strip_corp(v); return ("name", v2, {v2} if v2 else set())


class Splitter:
    def __init__(self, onnx, threads=2):
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])

    def spans(self, text):
        """→ [(開始, 終了, 種類, 確からしさ)](文の中の位置)"""
        if not text: return []
        cs = [(unicodedata.normalize("NFKC", c) or c)[:1] for c in text]; ch = np.array([[(ord(c) * 2654435761) % (NB - 1) + 1 for c in cs]], np.int64); kd = np.array([[_kind(c) for c in cs]], np.int64); lg = self.sess.run(None, {"ch": ch, "kd": kd})[0][0]
        e = np.exp(lg - lg.max(1, keepdims=True)); pr = e / e.sum(1, keepdims=True); y = pr.argmax(1); out = []; cur = None
        for i, v in enumerate(list(y) + [0]):
            k = (v - 1) // 2 if v > 0 else -1; beg = v > 0 and v % 2 == 1
            if cur is not None and (k != cur[1] or beg): out.append((cur[0], i, TYPES[cur[1]], round(float(pr[cur[0]:i].max(1).min()), 3))); cur = None
            if k >= 0 and cur is None: cur = (i, k)
        return [s for s in out if text[s[0]:s[1]].strip()]

    def fields(self, text):
        """→ (r2 の項目の一覧(文に出てきた順。1 つ目が主の語), 文書の名前の一覧, 語の一覧 [{start, end, type, text, conf}])"""
        sp = self.spans(text); fs = []; names = []
        for a, b, t, c in sp:
            if t == "doc": names.append(text[a:b].strip())
            else:
                f = variants(t, text[a:b])
                if f[1]: fs.append(f)
        return fs or [("name", "", set())], names, [{"start": a, "end": b, "type": t, "text": text[a:b], "conf": c} for a, b, t, c in sp]


if __name__ == "__main__":
    s = Splitter(sys.argv[1])
    for q in sys.argv[2:]: f, n, sp = s.fields(q); print(q); print("  語:", [(x["text"], x["type"], x["conf"]) for x in sp]); print("  項目:", [(a, b) for a, b, _ in f], "| 文書名:", n)
