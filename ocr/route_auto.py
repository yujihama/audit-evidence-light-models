"""auto(auto_profile.AutoPlus)を、実際に通して採点する(管理簿 7-29 節)。route_run.py と同じページ(検証データ C から作る。採点にだけ使う)を auto で読む。
  usage: python route_auto.py SET [SET …]     SET = c(正解のある全ページ)/ s80・s67・s50(縮めたページ)/ n2・n4(2 面・4 面に並べたページ)
  → results_w/route/SET.auto.json({ページの名前: {lines, sec, route(どちらで読んだか・理由・両方で読んだときの字の数), words}}) と、
     読めた語・行の数・余計な行(正解の語の中心が 1 つも入っていない行)・読んだ決めごとの内訳・両方で読んだページ数・1 ページの秒"""
import collections, json, os, sys, time
import pin
import cv2
import wordeval as W
import route_run as RR
from route_model import junk_lines
from auto_profile import AutoPlus
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_w", "route")

if __name__ == "__main__":
    A = AutoPlus()
    for v in sys.argv[1:]:
        out = {}; t0 = time.time()
        for key, g, words, src in RR.pages(v):
            info = {}; t = time.time(); lines = A(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), info); sec = time.time() - t
            out[key] = {"lines": [{k: o[k] for k in ("box", "text", "conf", "check", "reader") if k in o} for o in lines], "sec": round(sec, 3), "route": info["route"], "src": src, "words": [x for x in words if W.norm(x[4])]}
        json.dump(out, open(os.path.join(D, f"{v}.auto.json"), "w", encoding="utf-8"), ensure_ascii=False)
        n = hit = nl = jk = 0; why = collections.Counter(); picked = collections.Counter(); both = 0
        for r in out.values():
            s = W.score_page(r["words"], r["lines"])
            if not s: continue
            n += len(s); hit += sum(x[1] for x in s); nl += len(r["lines"]); jk += junk_lines(r["lines"], r["words"]); why[r["route"]["why"]] += 1; picked[r["route"]["picked"]] += 1; both += "sure_each" in r["route"]
        print(f"{v} auto: {len(out)} ページ、語 {n}、読めた語 {100 * hit / max(n, 1):.2f}%、行 {nl}、余計な行 {jk}、読んだ決めごと {dict(picked)}、理由 {dict(why)}、両方で読んだページ {both}、{sum(r['sec'] for r in out.values()) / max(len(out), 1):.2f} 秒/ページ(全体 {time.time() - t0:.0f} 秒)", flush=True)
