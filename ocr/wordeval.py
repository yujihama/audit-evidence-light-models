"""OCR の結果を、検証データ C の文字層(PDF に埋め込まれた正しい文字と位置)で採点する。PP-OCRv5 を基準にしない採点。
  語ごとに: その語の位置に重なる OCR の行を集め、つないだ文字列に語が含まれれば「読めた」。重なる行が無ければ「検出もれ」。
  比較は NFKC・空白なし。大文字と小文字は区別する採点としない採点の両方を出す。開発用の領域(dev)と確認用の領域(test)に分けて出す。
usage(単体): python wordeval.py RESULT.json [RESULT.json ...]   RESULT = {ページ番号: [{box: 4 点, text}]}"""
import collections, hashlib, json, os, sys, unicodedata
import numpy as np
from rapidfuzz import fuzz
HERE = os.path.dirname(os.path.abspath(__file__)); ROWS = json.load(open(os.path.join(HERE, "..", "ctest", "c_eval.json"), encoding="utf-8"))["rows"]
WORDS = {int(k): v for k, v in json.load(open(os.path.join(HERE, "c_gt.json"), encoding="utf-8")).items()}
WORDS = {i: v for i, v in WORDS.items() if v["fit"]["倍率"] >= 0.3}   # 位置合わせが壊れているページ(語の位置が 1 か所に潰れている)は採点から外す
is_dev = lambda a: int(hashlib.md5(a.encode()).hexdigest(), 16) % 2 == 0
is_wdev = lambda i: int(hashlib.md5(f'{ROWS[i]["set"]}/{ROWS[i]["file"]}#{ROWS[i]["page"]}'.encode()).hexdigest(), 16) % 2 == 0   # 文字層の採点用の分け方(ページ単位で半分ずつ)。領域やファイルで分けると、文字層のあるページが片方に偏るため
FKEY = lambda i: ROWS[i]["set"] + "/" + ROWS[i]["file"]
DASH = dict.fromkeys(map(ord, "‐‑‒–—―−─━"), "-"); DASH.update({ord("〇"): "○", ord("〜"): "~", ord("∼"): "~", ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"'})   # 読み取りモデルの正解の作り方(ocrsynth.to_label)と同じまとめ方


def norm(s, fold=True):
    s = unicodedata.normalize("NFKC", s).translate(DASH).replace("\\", "¥"); s = "".join(c for c in s if not c.isspace())
    return s.upper() if fold else s


def score_page(words, lines, charset=None):
    """words: [[x0, y0, x1, y1, 文字, 行番号]]、lines: [{box, text}] → 語ごとの (字数, 読めた(大小区別なし), 読めた(区別あり), 重なる行があるか, 字の一致度, 字種の外か)"""
    if lines: Q = np.array([o["box"] for o in lines], np.float32); L = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
    out = []
    for x0, y0, x1, y1, t, _ in words:
        g = norm(t); gc = norm(t, False)
        if not g: continue
        a = max((x1 - x0) * (y1 - y0), 1e-6); T = ""
        if lines:
            iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None); ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None); hit = np.where(iw * ih / a >= 0.5)[0]
            if len(hit) == 0: hit = np.where(iw * ih / a >= 0.2)[0]   # 語が2つの行に分かれて読まれた場合
            T = "".join(lines[k]["text"] for k in sorted(hit, key=lambda k: L[k, 0]))
        Tn = norm(T); out.append((len(g), g in Tn, gc in norm(T, False), bool(T), fuzz.partial_ratio(g, Tn) / 100 if Tn else 0.0, bool(charset) and any(c not in charset for c in g), g, Tn))
    return out


def evaluate(res, charset=None, verbose=True, keep=False):
    """res: {ページ番号: [{box, text}]} → {dev/test/all: 指標}。charset を渡すと、その字種だけで書ける語に限った値も出す。"""
    agg = collections.defaultdict(list)
    for i, v in WORDS.items():
        if i not in res: continue
        sc = score_page(v["words"], res[i], charset); part = "wdev" if is_wdev(i) else "wtest"; agg[part] += [(i,) + s for s in sc]; agg["all"] += [(i,) + s for s in sc]
    out = {}
    for part in ("wdev", "wtest", "all"):
        s = agg[part]
        if not s: continue
        n = len(s); nch = sum(x[1] for x in s); inset = [x for x in s if not x[6]]
        out[part] = {"語の数": n, "読めた語": round(sum(x[2] for x in s) / n, 4), "読めた語(大小区別)": round(sum(x[3] for x in s) / n, 4), "検出もれ": round(sum(not x[4] for x in s) / n, 4), "字の一致度": round(sum(x[1] * x[5] for x in s) / nch, 4), "字種の外の語": round(sum(x[6] for x in s) / n, 4), "読めた語(字種内)": round(sum(x[2] for x in inset) / max(len(inset), 1), 4)}
        bf = collections.defaultdict(list)
        for x in s: bf[FKEY(x[0])].append(x[2])
        out[part]["ファイル数"] = len(bf); out[part]["読めた語(ファイル平均)"] = round(float(np.mean([np.mean(v) for v in bf.values()])), 4)   # 1つの長い一覧(115 ページ)が語の大半を占めるので、ファイルごとの平均も出す
        if verbose: print(f"  {part}: " + "  ".join(f"{k} {v}" for k, v in out[part].items()), flush=True)
    if keep: out["_raw"] = dict(agg)
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print("==", f); evaluate({int(k): v for k, v in json.load(open(f, encoding="utf-8")).items()})
