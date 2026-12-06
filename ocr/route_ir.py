"""振り分けの検討(文字入りの PDF のページ。統合報告書など): eval_pdf.py make で作ったページを設定ごとに読み、ページごとに採点する。
usage: python route_ir.py WORK ARM [THREADS=4]   → WORK/route.ARM.json({ページ: {f 指標, sec, up, nl 行の数, n 語, hit 読めた語, miss 検出もれ, chars 読んだ字の数, c9 自信 0.9 以上の行の字の数, csum 自信×字数, nocheck 要確認でない行の字の数, 小さい字(7pt 未満)・縦書きの語の内訳}})"""
import hashlib, json, os, sys, time
import cv2
import eval_pdf as E
from route_lib import Arm
work, arm = sys.argv[1:3]; A = Arm(arm, int(sys.argv[3]) if len(sys.argv) > 3 else 4); name = os.path.basename(arm).replace(".json", ""); gt = json.load(open(os.path.join(work, "gt.json"), encoding="utf-8"))["pages"]; out = {}; t0 = time.time()
for pid, v in gt.items():
    g = cv2.imread(os.path.join(work, "pages", pid + ".png"), cv2.IMREAD_GRAYSCALE); lines, f, sec, td, up = A(g); sc = E.score_page(v["units"], lines)
    sm = [r for r in sc if not r["vert"] and r["size"] < 7]; vt = [r for r in sc if r["vert"]]
    out[pid] = {"f": f, "sec": sec, "sec_det1": td, "up": up, "nl": len(lines), "doc": v["doc"], "pt": v["pt"], "dev": int(hashlib.md5(pid.encode()).hexdigest(), 16) % 2 == 0, "n": len(sc), "hit": sum(bool(r["hit"]) for r in sc), "miss": sum(not r["det"] for r in sc),
                "chars": sum(len(o["text"]) for o in lines), "c9": sum(len(o["text"]) for o in lines if o.get("conf", 1.0) >= 0.9), "csum": round(sum(len(o["text"]) * o.get("conf", 1.0) for o in lines), 1), "nocheck": sum(len(o["text"]) for o in lines if not o.get("check")), "l9": sum(o.get("conf", 1.0) >= 0.9 for o in lines),
                "n_small": len(sm), "hit_small": sum(bool(r["hit"]) for r in sm), "n_vert": len(vt), "hit_vert": sum(bool(r["hit"]) for r in vt), "size_med": round(float(sorted(r["size"] for r in sc)[len(sc) // 2]), 1) if sc else 0}
    print(f"{name} {pid} {f['w']}x{f['h']} hmed {f['hmed']:5.1f} h10 {f['h10']:5.1f} up {up:.2f} 行 {len(lines):5d} 語 {out[pid]['hit']}/{out[pid]['n']} {sec:6.2f} 秒", flush=True)
json.dump(out, open(os.path.join(work, f"route.{name}.json"), "w", encoding="utf-8"), ensure_ascii=False); n = sum(r["n"] for r in out.values())
print(f"終わり {name}: {len(out)} ページ、語 {n}、読めた語 {100 * sum(r['hit'] for r in out.values()) / max(n, 1):.2f}%、検出もれ {100 * sum(r['miss'] for r in out.values()) / max(n, 1):.2f}%、{time.time() - t0:.0f} 秒", flush=True)
