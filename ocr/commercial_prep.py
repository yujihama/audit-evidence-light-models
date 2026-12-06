"""Build 100% commercial-clean permissive-real teacher cache (prep_clean.pkl).

Strictly excludes u_ir, u_rvl, u_jdoc (EXCLUDE_POOLS=u_ir,u_rvl,u_jdoc).
Reads ONLY the Apache-2.0 PP-OCRv5 JSON annotations for permissive pools:
  u_cord, u_cuad, u_invjp, u_kat, u_nwpo, u_pol, u_ptinv, u_sroie, u_tern
and image paths from DATA_ROOT (read-only).

Usage:
  python commercial_prep.py [TEACH_DIR] [DATA_ROOT] [OUT_PKL]
"""
import glob
import json
import os
import pickle
import sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import commercial_synth as CS


def build_prep_clean(teach_dir, data_root, out_pkl):
    os.makedirs(os.path.dirname(os.path.abspath(out_pkl)), exist_ok=True)
    excl = set(filter(None, os.environ.get("EXCLUDE_POOLS", "u_ir,u_rvl,u_jdoc").split(",")))
    excl |= set(CS.FORBIDDEN_POOLS)
    out = {}
    nb = nt = nv = 0
    for f in sorted(glob.glob(os.path.join(teach_dir, "u_*.json"))):
        base = os.path.basename(f)
        if base.endswith(".m.json"):
            continue
        name = base.split(".")[0]
        if name in excl or name in CS.FORBIDDEN_POOLS:
            continue
        if name not in CS.ALLOWED_POOLS:
            raise RuntimeError(f"Unapproved pool {name!r} in {f}")
        mob_path = f[:-5] + ".m.json"
        mob = json.load(open(mob_path, encoding="utf-8")) if os.path.exists(mob_path) else {}
        for fn, v in json.load(open(f, encoding="utf-8")).items():
            img_path = os.path.join(data_root, name, fn)
            g = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            Q = np.array(v["boxes"], np.float32).reshape(-1, 4, 2)
            T = Q.copy()
            for k, q in enumerate(Q):
                e1 = (q[1] - q[0] + q[2] - q[3]) / 2
                e2 = (q[3] - q[0] + q[2] - q[1]) / 2
                L = np.linalg.norm(e1)
                h = np.linalg.norm(e2)
                nb += 1
                if h < 2 or L < 2:
                    continue
                if h > 1.5 * L:
                    q = q[[1, 2, 3, 0]]
                    e1, e2, L, h = e2, -e1, h, L
                    nv += 1
                u = e1 / L
                w = e2 / h
                m = [0.26, 0.20, 0.22, 0.22]
                if abs(q[1, 1] - q[0, 1]) <= 2 and abs(q[3, 0] - q[0, 0]) <= 2 and h >= 8:
                    x0, y0 = q.min(0)
                    x1, y1 = q.max(0)
                    a = g[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
                    if a.size and a.std() >= 12:
                        b = a < cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
                        if b.mean() > 0.6:
                            b = ~b
                        rows = b.mean(1)
                        rows[rows > 0.7] = 0
                        cols = b.mean(0)
                        cols[cols > 0.9] = 0
                        ys = np.where(rows > 0.02)[0]
                        xs = np.where(cols > 0.02)[0]
                        if len(ys) >= 3 and len(xs) >= 3:
                            mm = [ys[0] / h, (len(rows) - 1 - ys[-1]) / h, xs[0] / h, (len(cols) - 1 - xs[-1]) / h]
                            if mm[0] <= 0.42 and mm[1] <= 0.42 and mm[0] + mm[1] <= 0.7 and mm[2] <= 0.6 and mm[3] <= 0.6:
                                m = mm
                                nt += 1
                if (m[2] + m[3]) * h > 0.6 * L:
                    m[2] = m[3] = 0.3 * L / h
                T[k] = [
                    q[0] + m[2] * h * u + m[0] * h * w,
                    q[1] - m[3] * h * u + m[0] * h * w,
                    q[2] - m[3] * h * u - m[1] * h * w,
                    q[3] + m[2] * h * u - m[1] * h * w,
                ]
            out[(name, fn)] = {
                "q": T,
                "s": np.array(v["scores"], np.float32),
                "t": v["txts"],
                "raw": Q,
                "wh": v["wh"],
                "tm": mob[fn]["txts"] if fn in mob and len(mob[fn]["txts"]) == len(v["txts"]) else None,
            }
    CS.assert_clean_keys(out.keys())
    with open(out_pkl, "wb") as fp:
        pickle.dump(out, fp)
    pools = sorted({k[0] for k in out})
    print(f"prep_clean: pages={len(out)}, boxes={nb}, tight={nt}, tall={nv}, pools={pools}, excluded={sorted(excl)}")
    return out_pkl


if __name__ == "__main__":
    teach_dir = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\nyham\evidence_gpu\ocr\teach"
    data_root = sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\nyham\evidence_gpu\data"
    out_pkl = sys.argv[3] if len(sys.argv) > 3 else os.path.abspath(os.path.join(HERE, "..", "data", "clean_scratch", "prep_clean.pkl"))
    build_prep_clean(teach_dir, data_root, out_pkl)
