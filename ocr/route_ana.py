"""route_feat.py の出力を見る: ページごとの勝ち負け、指標ごとの帯で見た差、ページごとに良い方を選べたときの上限。
usage: python route_ana.py ROUTE.json [比べる相手=general]"""
import json, sys
import numpy as np
rows = [r for r in json.load(open(sys.argv[1], encoding="utf-8")) if r["gt"] and r.get("n")]; B = sys.argv[2] if len(sys.argv) > 2 else "general"
N = sum(r["n"] for r in rows); a = np.array([r["hit_audit"] for r in rows]); g = np.array([r["hit_" + B] for r in rows]); n = np.array([r["n"] for r in rows]); d = g - a
print(f"正解ありのページ {len(rows)}、語 {N}")
print(f"audit {100 * a.sum() / N:.2f}%  {B} {100 * g.sum() / N:.2f}%  ページごとに良い方 {100 * np.maximum(a, g).sum() / N:.2f}%")
print(f"{B} が良いページ {(d > 0).sum()}(+{d[d > 0].sum()} 語)、audit が良いページ {(d < 0).sum()}({d[d < 0].sum()} 語)、同じ {(d == 0).sum()}")
for key, edges in (("hmed", [0, 8, 10, 12, 14, 16, 18, 20, 24, 30, 999]), ("h10", [0, 6, 8, 10, 12, 14, 16, 20, 999]), ("small", [0, 0.01, 0.05, 0.2, 0.5, 1.01]), ("lines", [0, 30, 60, 120, 250, 500, 99999]), ("per_mp", [0, 30, 60, 120, 250, 500, 99999]), ("cover", [0, 0.05, 0.1, 0.2, 0.3, 1.01]), ("scale", [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]), ("conf", [0, 0.9, 0.95, 0.98, 0.99, 1.01])):
    v = np.array([r["f"][key] for r in rows]); print(f"-- {key}(中央値 {np.median(v):.3g})")
    for lo, hi in zip(edges, edges[1:]):
        m = (v >= lo) & (v < hi)
        if m.sum(): print(f"   {lo:>6}〜{hi:<6} ページ {m.sum():4d} 語 {n[m].sum():6d}  audit {100 * a[m].sum() / n[m].sum():6.2f}%  {B} {100 * g[m].sum() / n[m].sum():6.2f}%  差 {100 * d[m].sum() / n[m].sum():+6.2f}  {B} が良い {(d[m] > 0).sum():3d} / audit が良い {(d[m] < 0).sum():3d}")
print(f"-- {B} が大きく良いページ / 大きく悪いページ(語の差の順)")
for j in list(np.argsort(-d)[:12]) + list(np.argsort(d)[:12]):
    r = rows[j]; f = r["f"]; print(f"   p{r['page']:04d} 差 {d[j]:+5d} / {r['n']:5d} 語  hmed {f['hmed']:5.1f} h10 {f['h10']:5.1f} 行 {f['lines']:4d}→{r['lines_g']:4d} {f['w']}x{f['h']} 縮尺 {f['scale']} conf {f['conf']}  {r['file'][-40:]}")
