"""ページを並べて流す試し: N 個のプロセスで同時にページを読む。
usage: python par.py WORK NAME PROFILE N THREADS READ_THREADS PAR(0/1) BATCH_PAR(0/1) [LIMIT_PAGES]
出力: res_NAME.json(eval_pdf と同じ形)と、総時間・1 ページの待ち・メモリの最大(全プロセスの合計)。"""
import sys, os, json, time, threading, multiprocessing as mp
SP = "/tmp/claude-0/-home-user-audit-evidence-light-models/3958d508-43cc-5f7c-82a4-0fc39dd11ebc/scratchpad"; WT = os.environ.get("WT", SP + "/wtA") + "/ocr"
KEYS = ("box", "text", "conf", "check", "agree", "sim", "min_conf", "diff", "vert", "p_ok", "reader", "src", "kind", "script")

def worker(work, prof, th, rt, par, bp, qi, qo):
    sys.path.insert(0, WT); os.chdir(WT)
    import pin, cv2, numpy as np, resource
    from checks import OcrPlus
    L2 = f"models/g1_lite_{os.environ['LITE2']}/line_body.onnx" if os.environ.get("LITE2") else "models/g1_sp/line_body.onnx"
    E = os.environ.get; L2 = E("M_SECOND", L2)
    ocr = OcrPlus(E("M_MAIN", "models/g3f_sp/line_body.onnx"), E("M_DET", "models/d4/det.onnx"), "models/c2/check.onnx", second=L2, route=None if os.environ.get("NOROUTE") else ("models/v3/ver.onnx", E("M_HARD", "models/h1_sp/line_body.onnx")), threads=th, read_threads=rt, batch_par=bool(bp), par=bool(par), route_skip=0.99, second_skip=float(os.environ["SECOND_SKIP"]) if os.environ.get("SECOND_SKIP") else None, recover=not os.environ.get("NORECOVER"), profile=prof)
    ocr(np.full((800, 600, 3), 255, np.uint8)); qo.put(("ready", os.getpid()))
    while True:
        pid = qi.get()
        if pid is None: break
        img = cv2.imread(os.path.join(work, "pages", pid + ".png")); t = time.time(); c = time.process_time(); info = {}; lines = ocr(img, info)
        qo.put(("page", pid, {"lines": [{k: o[k] for k in KEYS if k in o} for o in lines], "info": {k: info[k] for k in ("side", "up", "quality", "vertical", "second_det") if k in info}, "sec": round(time.time() - t, 3)}, time.process_time() - c))
    qo.put(("done", os.getpid(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, ocr.t2))

def mem(pids):
    rss = pss = 0
    for p in pids:
        try:
            for ln in open(f"/proc/{p}/smaps_rollup"):
                if ln.startswith("Rss:"): rss += int(ln.split()[1])
                elif ln.startswith("Pss:"): pss += int(ln.split()[1])
        except Exception: pass
    return rss / 1e6, pss / 1e6

if __name__ == "__main__":
    work, name, prof, N, th, rt, par, bp = sys.argv[1:9]; N, th, rt, par, bp = int(N), int(th), int(rt), int(par), int(bp); lim = int(sys.argv[9]) if len(sys.argv) > 9 else None
    if os.path.exists(prof): prof = os.path.abspath(prof)
    work = os.path.abspath(work); ids = sorted(json.load(open(work + "/gt.json", encoding="utf-8"))["pages"])[:lim]; ctx = mp.get_context("spawn"); qi, qo = ctx.Queue(), ctx.Queue()
    ps = [ctx.Process(target=worker, args=(work, prof, th, rt, par, bp, qi, qo)) for _ in range(N)]; [p.start() for p in ps]; pids = [qo.get()[1] for _ in ps]
    peak = [0.0, 0.0]; stop = False
    def watch():
        while not stop:
            r, s = mem(pids); peak[0] = max(peak[0], r); peak[1] = max(peak[1], s); time.sleep(0.15)
    th_ = threading.Thread(target=watch, daemon=True); th_.start()
    t0 = time.time(); [qi.put(i) for i in ids]; [qi.put(None) for _ in ps]; res = {}; cpu = 0.0; done = []; 
    while len(done) < N:
        m = qo.get()
        if m[0] == "page": res[m[1]] = m[2]; cpu += m[3]
        elif m[0] == "done": done.append(m)
        if m[0] == "page" and len(res) == len(ids): T = time.time() - t0
    stop = True; [p.join() for p in ps]; n = len(ids); lat = sum(v["sec"] for v in res.values()) / n; t2 = sum(d[3] for d in done) / n
    json.dump({"name": name, "engine": "own", "profile": prof, "det_limit": None, "lite": None, "sec_per_page": round(lat, 3), "sec_second_det": round(t2, 3), "cpu_per_page": round(cpu / n, 3), "wall_per_page": round(T / n, 3), "workers": N, "threads": [th, rt, par, bp], "peak_rss_gb": round(peak[0], 2), "peak_pss_gb": round(peak[1], 2), "maxrss_each": [round(d[2], 2) for d in done], "pages": {k: res[k] for k in ids}}, open(f"{work}/res_{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{name}: 同時 {N} / スレッド {th}・{rt}・段の並列 {par}・束の並列 {bp} | {n} ページ {T:.1f} 秒 = {T / n:.3f} 秒/ページ({3600 * n / T:.0f} ページ/時)| 1 ページの待ち {lat:.2f} 秒 | CPU {cpu / n:.2f} 秒/ページ | メモリの最大(合計)実 {peak[1]:.2f} GB(共有を重ねて数えると {peak[0]:.2f} GB)| 各プロセスの最大 {[round(d[2], 2) for d in done]}", flush=True)
