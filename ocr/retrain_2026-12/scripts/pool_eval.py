"""新しいブランチのページ並列(page_pool.py)でページを読み、採点用の形(res_NAME.json)で書く。usage: python pool_eval.py WT WORK NAME PROFILE WORKERS [THREADS=1]"""
import sys, os, json, time
wt, work, name, prof, workers = sys.argv[1:6]; threads = int(sys.argv[6]) if len(sys.argv) > 6 else 1
sys.path.insert(0, wt + "/ocr"); os.chdir(wt + "/ocr")
import page_pool as PP
if __name__ == "__main__":
    ids = sorted(json.load(open(f"{work}/gt.json", encoding="utf-8"))["pages"]); t0 = time.time(); pool = PP.PagePool(int(workers), prof, threads=threads); t1 = time.time()
    rs = list(pool.map([f"{work}/pages/{i}.png" for i in ids])); T = time.time() - t1; pool.close()
    assert not any("error" in r for r in rs), [r for r in rs if "error" in r][:2]
    json.dump(PP._plain({"name": name, "profile": prof, "workers": int(workers), "threads": threads, "wall_per_page": round(T / len(ids), 3), "sec_per_page": round(sum(r["sec"] for r in rs) / len(ids), 3), "pages": {i: {"lines": r["lines"], "sec": r["sec"]} for i, r in zip(ids, rs)}}), open(f"{work}/res_{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{name}: 同時 {workers} / スレッド {threads} | {len(ids)} ページ {T:.1f} 秒 = {T / len(ids):.3f} 秒/ページ | 1 ページの待ち {sum(r['sec'] for r in rs) / len(ids):.2f} 秒 | 準備 {t1 - t0:.1f} 秒", flush=True)
