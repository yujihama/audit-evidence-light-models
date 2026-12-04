"""LLM が作った文(law_gen.py の gen_*.jsonl)を検査して、学習用の文のファイルにする(GPU は不要)。元の法令の文と重なる文を外すのが主な役目。
  外す基準(どれかに当たれば外す):
    形: 12 字未満・160 字超、ひらがなが無い、読み手の字種に無い字がある、〔 〕が残っている
    元の文との重なり: その文の材料にした法令の文と、同じ並びが 10 字以上続く。または、5 字の並びの 25% 以上が材料の文にもある
    法令全体との重なり: 法令のどれかの文(law_all.txt の全部)と、同じ並びが 12 字以上続く
    作った文どうしの重なり: 先に採った文と、同じ並びが 20 字以上続く(LLM の決まり文句のくり返しを減らす)
usage: python law_filter.py GEN_DIR(gen_*.jsonl のある所) LAW_ALL.txt CHARS.txt OUT.txt   → OUT.txt(1 行 1 文)と、外した数の内訳・形の似た字の出方"""
import json, re, sys, time
from difflib import SequenceMatcher
import numpy as np
gd, law, chars, out = sys.argv[1:5]; OWN_RUN, OWN_5G, LAW_RUN, SELF_RUN = 10, 0.25, 12, 20; t0 = time.time(); CH = set(open(chars, encoding="utf-8").read().rstrip("\n")) | {" "}; KANA = re.compile(r"[ぁ-ん]")
P = np.uint64(1099511628211)


def grams(s, n):
    """文 → n 字の並びごとのハッシュ(uint64 の配列)"""
    a = np.frombuffer(s.encode("utf-32-le"), np.uint32).astype(np.uint64)
    if len(a) < n: return np.zeros(0, np.uint64)
    h = np.zeros(len(a) - n + 1, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n): h = h * P + a[j:len(a) - n + 1 + j]
    return h


txt = open(law, encoding="utf-8").read(); LAW = np.unique(grams(txt, LAW_RUN)); print("法令の文 %.0f 万字、%d 字の並び %d 通り %.0f 秒" % (len(txt) / 1e4, LAW_RUN, len(LAW), time.time() - t0), flush=True); del txt
st = {}; seen = set(); kept = []; n_in = {"mask": 0, "gen": 0}; n_ok = {"mask": 0, "gen": 0}
def drop(k): st[k] = st.get(k, 0) + 1
import glob
for ln in (ln for fn in sorted(glob.glob(f"{gd}/gen_*.jsonl")) for ln in open(fn, encoding="utf-8")):
    r = json.loads(ln); src = r["src"]; g5 = None
    for s in r["out"]:
        n_in[r["mode"]] += 1
        if not 12 <= len(s) <= 160 or not KANA.search(s) or "〔" in s or any(c not in CH for c in s): drop("形"); continue
        if SequenceMatcher(None, s, src, autojunk=False).find_longest_match(0, len(s), 0, len(src)).size >= OWN_RUN: drop("元の文と 10 字以上同じ並び"); continue
        if g5 is None: g5 = set(grams(src, 5).tolist())
        h5 = grams(s, 5).tolist()
        if sum(h in g5 for h in h5) >= OWN_5G * len(h5): drop("元の文と 5 字の並びの 25% 以上が同じ"); continue
        h = grams(s, LAW_RUN); k = np.searchsorted(LAW, h); k[k == len(LAW)] = 0
        if (LAW[k] == h).any(): drop("法令のどれかの文と 12 字以上同じ並び"); continue
        hs = grams(s, SELF_RUN).tolist()
        if any(x in seen for x in hs) or (not hs and s in seen): drop("先に採った文と 20 字以上同じ並び"); continue
        seen.update(hs); seen.add(s); kept.append(s); n_ok[r["mode"]] += 1
open(out, "w", encoding="utf-8").write("\n".join(kept) + "\n"); tot = sum(n_in.values())
print("作った文", tot, "(伏せて埋める %d、参考にして書く %d)→ 採った文 %d(%.1f%%。伏せて埋める %d、参考にして書く %d)、%.1f 万字" % (n_in["mask"], n_in["gen"], len(kept), 100 * len(kept) / max(tot, 1), n_ok["mask"], n_ok["gen"], sum(map(len, kept)) / 1e4))
for k, v in sorted(st.items(), key=lambda x: -x[1]): print("  外した:", k, v, "(%.1f%%)" % (100 * v / max(tot, 1)))
print("形の似た字を含む文の数:", {c: sum(c in s for s in kept) for c in "一ー口ロ力カ夕タ二ニ工エ卜ト八ハ才オ千チ"}); print("LAWFILTER DONE", round(time.time() - t0), "秒")
