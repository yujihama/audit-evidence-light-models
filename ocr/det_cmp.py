"""行検出だけを速く比べる(読み取りは省く。管理簿 7-29 節): general の決めごと(長辺 2560・1.5 倍・行の確認 c2)のまま、行検出のモデルだけを差し替えて、
  検証データ C(正解の語のある 379 ページ。採点にだけ使う)で、残る枠の数・余計な枠(正解の語の中心が 1 つも入っていない枠)・語のもれ(中心がどの枠にも入らない正解の語)を数える。
  usage: python det_cmp.py NAME=DET.onnx … [--workers 12] [--sets c,n4]   → results_w/route/detcmp.NAME.SET.json({ページ: {"n": 残る枠, "junk": 余計な枠, "miss": もれた語, "words": 語, "sec"}}) と合計の表
  SET: c = そのまま / s50 など・n2・n4 = route_run.py の作るページ(字の小さいページ)"""
import json, os, sys, time
import pin
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results_w", "route"); _O = {}


def _init(models):
    os.chdir(HERE); sys.path.insert(0, HERE); import pin
    from checks import OcrPlus; from ocr_pipe import LineDet
    global _O, _B
    _B = OcrPlus("models/g3f_sp/line_body.onnx", "models/d4/det.onnx", "models/c2/check.onnx", threads=1, profile="general")
    for name, path in models: _O[name] = LineDet(path, threads=1, limit=_B.det.limit, th=_B.det.th)


def _one(job):
    import noisesynth as NS
    key, g, words = job; C = np.array([[(w[0] + w[2]) / 2, (w[1] + w[3]) / 2] for w in words], np.float32).reshape(-1, 2); out = {}
    for name, det in _O.items():
        t = time.time(); _B.det = det; NS._OCR = _B; cen, nq, Q = kept(g); sec = time.time() - t; hit = np.zeros(len(C), bool); junk = 0
        for q in Q:
            x0, y0 = q.min(0) - 2; x1, y1 = q.max(0) + 2; m = (C[:, 0] >= x0) & (C[:, 0] <= x1) & (C[:, 1] >= y0) & (C[:, 1] <= y1) if len(C) else np.zeros(0, bool); hit |= m; junk += not bool(m.any())
        out[name] = {"n": int(len(Q)), "det": int(nq), "junk": int(junk), "miss": int((~hit).sum()), "words": int(len(C)), "sec": round(sec, 2)}
    return key, out


def kept(g):
    """noisesynth.kept_boxes と同じ(行検出 → 行の確認で「字ではない」とされなかった枠)。枠そのものも返す"""
    from ocr_pipe import crop, order
    o = _B; Q = o.det(g, up=o.up)
    if len(Q) == 0: return np.zeros((0, 2), np.float32), 0, Q
    bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); side = float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()); G = g; R = Q; W0 = g.shape[1]
    if side: G = np.ascontiguousarray(np.rot90(g, 1)); R = np.stack([order(np.stack([q[:, 1], W0 - 1 - q[:, 0]], 1)) for q in Q])
    cr = [crop(G, q, o.pol, o.vertical == "restack") for q in R]; keep = [k for k, c in enumerate(cr) if c is not None]
    if not keep: return np.zeros((0, 2), np.float32), len(Q), Q[:0]
    P = o.chk([cr[k] for k in keep]); ok = [keep[k] for k in range(len(keep)) if P[k, 2] < o.drop]; return Q[ok].mean(1), len(Q), Q[ok]


if __name__ == "__main__":
    import multiprocessing as mp, route_run as RR
    a = sys.argv[1:]; opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d; models = [tuple(x.split("=", 1)) for x in a if "=" in x and not x.startswith("--")]; sets = opt("--sets", "c").split(",")
    with mp.Pool(opt("--workers", 12), initializer=_init, initargs=(models,)) as pool:
        for v in sets:
            t = time.time(); jobs = ((key, g, [w for w in words]) for key, g, words, _ in RR.pages(v)); R = dict(pool.imap_unordered(_one, jobs, chunksize=1))
            for name, _ in models:
                r = {k: x[name] for k, x in R.items()}; json.dump(r, open(os.path.join(D, f"detcmp.{name}.{v}.json"), "w")); s = lambda f: sum(x[f] for x in r.values())
                print(f"{v:4s} {name:10s} {len(r)} ページ: 残る枠 {s('n'):7d}(検出 {s('det'):7d})余計な枠 {s('junk'):6d} 語のもれ {s('miss'):5d} / {s('words')} = {100 * s('miss') / max(s('words'), 1):.2f}%  検出と確認 {s('sec'):.0f} 秒(1 スレッドの合計)", flush=True)
            print(f"  {v}: {time.time() - t:.0f} 秒", flush=True)
