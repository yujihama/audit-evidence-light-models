"""後処理の「専用の仕組み」の試作: 形がほぼ同じ字(一/ー、口/ロ、力/カ、二/ニ、工/エ、夕/タ、卜/ト、八/ハ、べ/ベ、ぺ/ペ、へ/ヘ)を、手書きの規則ではなく
  語の頻度表(日本語 9 万語)で決める。その字を入れ替えた 2 通りについて、その字を含む 2〜7 字の並びが頻度表の語として出てくるかを調べ、よく出る語になる方を採る。
usage(採点): python lexfix.py RAW_RESULT.json   RAW = 後処理なし(FIX=0)で読んだ結果。規則(fix_kana)と頻度表の方式を、同じ結果に当てて比べる。"""
import json, math, os, sys
PAIRS = ["一ー", "口ロ", "力カ", "二ニ", "工エ", "夕タ", "卜ト", "八ハ", "べベ", "ぺペ", "へヘ"]; SWAP = {}
for a, b in PAIRS: SWAP[a] = b; SWAP[b] = a
LEX = None


def load():
    global LEX
    wf = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wordfreq.json"), encoding="utf-8")); LEX = {}
    for w, f in wf["ja"]:
        if 2 <= len(w) <= 7 and any(c in SWAP for c in w): LEX[w] = max(LEX.get(w, 0.0), math.log(f + 1.0) + 1.0)


def best(s, i):
    """位置 i の字を含む並びのうち、頻度表にある語の点数の最大(長い語ほど高くする)。"""
    m = 0.0
    for L in range(2, 8):
        for a in range(max(0, i - L + 1), min(i, len(s) - L) + 1):
            v = LEX.get(s[a:a + L])
            if v: m = max(m, v * L)
    return m


def lex_fix(s, margin=1.5):
    if LEX is None: load()
    if not any(c in SWAP for c in s): return s
    t = list(s)
    for i, c in enumerate(t):
        if c in SWAP:
            cur = "".join(t); alt = cur[:i] + SWAP[c] + cur[i + 1:]; a, b = best(cur, i), best(alt, i)
            if b > a * margin and b > 0: t[i] = SWAP[c]
    return "".join(t)


if __name__ == "__main__":
    import wordeval as W
    from ocr_pipe import fix_kana, fix_o0
    raw = {int(k): v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}
    for name, f in (("後処理なし", lambda s: s), ("O/0 の規則だけ", fix_o0), ("かなの規則 + O/0 の規則(現行)", lambda s: fix_o0(fix_kana(s))), ("頻度表 + O/0 の規則", lambda s: fix_o0(lex_fix(s))), ("頻度表 → かなの規則 + O/0 の規則", lambda s: fix_o0(fix_kana(lex_fix(s))))):
        res = {i: [dict(o, text=f(o["text"])) for o in v] for i, v in raw.items()}; r = W.evaluate(res, verbose=False)["wdev"]; print(f"{name}: 読めた語 {r['読めた語']:.4f} ファイル平均 {r['読めた語(ファイル平均)']:.4f} 字の一致度 {r['字の一致度']:.4f}")
    n = 0
    for i, v in raw.items():
        for o in v:
            a, b = fix_kana(o["text"]), lex_fix(o["text"])
            if a != b and n < 24: n += 1; print("   元:", o["text"][:30], "| 規則:", a[:30], "| 頻度表:", b[:30])
