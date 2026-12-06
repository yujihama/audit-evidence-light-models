"""ページ画像のフォルダで、振り分けの指標(audit の 1 回目の行検出で測った字の高さなど)の分布を見る。読み取りはしない(行検出だけ)。正解は要らない。
usage: python route_dist.py OUT.json GLOB [N=300]"""
import glob, json, sys
import pin
import numpy as np, cv2
from ocr_pipe import LineDet
from route_run import box_feats
out, pat = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
fs = sorted(glob.glob(pat)); fs = [fs[int(k)] for k in np.linspace(0, len(fs) - 1, min(n, len(fs)))]; det = LineDet("models/d4/det.onnx", 4, limit=1280, th=0.3); R = {}
for f in fs:
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE); R[f.replace("\\", "/").rsplit("/", 1)[1]] = box_feats(det(g), g.shape[1], g.shape[0])
json.dump(R, open(out, "w", encoding="utf-8"), ensure_ascii=False)
for k in ("hmed", "h25", "h10", "boxes", "per_mp", "cover"):
    v = np.array([r[k] for r in R.values()]); print(f"{k:7s} 5% {np.percentile(v, 5):7.2f}  25% {np.percentile(v, 25):7.2f}  中央 {np.median(v):7.2f}  75% {np.percentile(v, 75):7.2f}  95% {np.percentile(v, 95):7.2f}")
for th in (8, 9, 10, 11, 12, 13, 14, 16): print(f"  hmed < {th}: {100 * np.mean([r['hmed'] < th for r in R.values()]):5.1f}%   h25 < {th}: {100 * np.mean([r['h25'] < th for r in R.values()]):5.1f}%   h10 < {th}: {100 * np.mean([r['h10'] < th for r in R.values()]):5.1f}%")
