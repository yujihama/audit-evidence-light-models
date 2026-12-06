"""表の構造のモデルを、検証データ C で採点する(正解は table_gt.py が対照版 D の PDF から作ったもの)。
  ページの向きは、本体と同じ方法(行の検出 + 行の確認役の多数決)で決めて、正しい向きにしてから読む。正解の座標も同じだけ回す。
  指標: 表の見つかり方(箱の IoU 0.5 以上で 1 対 1 に対応)、行数・列数の一致、セルの一致(IoU 0.5 以上)、表まるごと正解(セルが全部一致し、余分なセルがない)。
usage: python eval_table.py T1.onnx GT.json [OUT_PREFIX]   環境変数 TH_SEP、TH_MERGE、PART(dev / test / 空 = 全部)"""
import collections, hashlib, json, os, sys
import pin
import numpy as np, cv2
from ocr_pipe import LineDet, crop
from checks import LineChecker, order
TableFinder = __import__(os.environ.get("TPMOD", "table_pipe")).TableFinder
EV = os.environ.get("EV_DIR", r"C:\Users\nyham\evidence_gpu")
_p = lambda rel: rel if os.path.exists(rel) else os.path.join(EV, "ocr", rel)
GT = {int(k): v for k, v in json.load(open(_p(sys.argv[2]), encoding="utf-8")).items()}; C = json.load(open("../ctest/c_eval.json" if os.path.exists("../ctest/c_eval.json") else os.path.join(EV, "ctest", "c_eval.json"), encoding="utf-8"))["rows"]; OUT = sys.argv[3] if len(sys.argv) > 3 else None
TF = TableFinder(sys.argv[1].split(","), mix=json.loads(os.environ["MIX"]) if os.environ.get("MIX") else None, threads=4, th_sep=float(os.environ.get("TH_SEP", 0.3)), th_merge=float(os.environ.get("TH_MERGE", 0.25)), th_reg=float(os.environ.get("TH_REG", 0.5)), min_mean=float(os.environ.get("MIN_MEAN", 0)), q=float(os.environ["Q"]) if os.environ.get("Q") else None, lines=os.environ.get("LINES") == "1", line_cov=float(os.environ.get("LCOV", 0.6)), add_lines=os.environ.get("ADDL", "1") == "1", agree=float(os.environ.get("AGREE", 0.6)), grow_r=float(os.environ.get("GROWR", 0.7)), keep_cov=float(os.environ.get("KEEPC", 0.2)), split=os.environ.get("SPLIT", "1") == "1", deskew=os.environ.get("DESKEW", "1") == "1", photo_dark=float(os.environ.get("PHOTO", 40)), **json.loads(os.environ.get("KW", "{}"))); det = chk = None
part = os.environ.get("PART", ""); ORI = _p("tablegt/orient.json"); ori = json.load(open(ORI)) if os.path.exists(ORI) else {}


def orient(g):
    """本体(checks.OcrPlus)と同じ向きの判定 → (横倒し, 上下逆)"""
    global det, chk
    if det is None: det = LineDet("models/d4/det.onnx"); chk = LineChecker("models/c2/check.onnx")
    Q = det(g)
    if len(Q) == 0: return False, False
    bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1); side = float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()); G = g; R = Q
    if side: G = np.ascontiguousarray(np.rot90(g, 1)); R = np.stack([order(np.stack([q[:, 1], g.shape[1] - 1 - q[:, 0]], 1)) for q in Q])
    cs = [c for c in (crop(G, q) for q in R) if c is not None]
    if not cs: return bool(side), False
    P = chk(cs); wt = np.array([c.shape[1] for c in cs], np.float32); return bool(side), bool(float((P[:, 1] * wt).sum()) > float((P[:, 0] * wt).sum()))


def rot_pts(pts, k, W, H):
    """画像を反時計回りに 90 度 × k 回したときの点の移り先"""
    pts = np.array(pts, np.float32).reshape(-1, 2)
    for _ in range(k): pts = np.stack([pts[:, 1], W - 1 - pts[:, 0]], 1); W, H = H, W
    return pts


def bbox(q): q = np.array(q).reshape(-1, 2); return [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0: return 0.0
    return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)


def match(A, B, th=0.5):
    pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(A) for j, b in enumerate(B)), reverse=True); ua, ub, out = set(), set(), []
    for v, i, j in pairs:
        if v < th: break
        if i in ua or j in ub: continue
        ua.add(i); ub.add(j); out.append((i, j))
    return out


PERT = os.environ.get("PERTURB", "")


def perturb(im, i):
    """ページの揺らし(正解の位置は変わらないものだけ)"""
    r = np.random.default_rng(1000 + i)
    if PERT == "blur": return cv2.GaussianBlur(im, (0, 0), 1.6)
    if PERT == "faint": return np.clip(255 - (255 - im.astype(np.float32)) * 0.45, 0, 255).astype(np.uint8)   # 字と線を薄く
    if PERT == "salt": m = r.random(im.shape); o = im.copy(); o[m < 0.04] = 0; o[m > 0.96] = 255; return o   # ごま塩 8%
    if PERT == "jpeg": return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 12])[1], cv2.IMREAD_GRAYSCALE)
    if PERT == "small": h, w = im.shape; return cv2.resize(cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)   # 半分の解像度で撮ったページ
    if PERT == "shade": h, w = im.shape; g = np.linspace(0.6, 1.0, w, dtype=np.float32)[None, :] * np.linspace(1.0, 0.75, h, dtype=np.float32)[:, None]; return np.clip(im * g, 0, 255).astype(np.uint8)   # 影(片側が暗い)
    return im


S = collections.Counter(); per = []; changed = False; unm = []
for i, g in sorted(GT.items()):
    dev = int(hashlib.md5(C[i]["file"].encode()).hexdigest(), 16) % 2 == 0
    if part and (part == "dev") != dev: continue
    im = cv2.imread(_p(f"cpages/{i:04d}.jpg"), cv2.IMREAD_GRAYSCALE); H, W = im.shape
    if PERT: im = perturb(im, i)
    if str(i) not in ori: ori[str(i)] = orient(im); changed = True
    side, up = ori[str(i)]; k = (1 if side else 0) + (2 if up else 0); pred, _ = TF.oriented(im, side, up)
    gt = [{"box": bbox(rot_pts(t["box"], k, W, H)), "cells": [[c[0], c[1], c[2], c[3]] + bbox(rot_pts(c[4], k, W, H)) for c in t["cells"]], "n_rows": t["n_rows"], "n_cols": t["n_cols"]} for t in g["tables"]]
    S["ページ"] += 1; S["正解の表"] += len(gt); S["見つけた表"] += len(pred); mt = match([t["box"] for t in gt], [t["box"] for t in pred]); S["対応した表"] += len(mt); used = {j for _, j in mt}; ok_pages = True
    S["正解のセル"] += sum(len(t["cells"]) for t in gt); S["見つけたセル"] += sum(len(t["cells"]) for t in pred)
    for a, b in mt:
        G_, P_ = gt[a], pred[b]; cm = match([c[4:] for c in G_["cells"]], [c[4:] for c in P_["cells"]]); S["一致したセル"] += len(cm)
        S["行数が一致"] += G_["n_rows"] == P_["n_rows"]; S["列数が一致"] += G_["n_cols"] == P_["n_cols"]; perfect = len(cm) == len(G_["cells"]) == len(P_["cells"]); S["表まるごと正解"] += perfect
        mg = [c for c in G_["cells"] if (c[2] - c[0]) * (c[3] - c[1]) > 1]; S["正解の結合セル"] += len(mg); S["結合セルが一致"] += sum(1 for x, _ in cm if (G_["cells"][x][2] - G_["cells"][x][0]) * (G_["cells"][x][3] - G_["cells"][x][1]) > 1)
        per.append((i, a, perfect, G_["n_rows"], G_["n_cols"], P_["n_rows"], P_["n_cols"], len(cm), len(G_["cells"]), len(P_["cells"])))
    um = [a for a in range(len(gt)) if a not in {x for x, _ in mt}]
    for a in um: best = max([iou(gt[a]["box"], p["box"]) for p in pred] or [0]); S["見落とした表: 予測と少し重なる" if best > 0.1 else "見落とした表: 予測なし"] += 1; big = [p for p in pred if p["box"][0] <= gt[a]["box"][0] + 5 and p["box"][1] <= gt[a]["box"][1] + 5 and p["box"][2] >= gt[a]["box"][2] - 5 and p["box"][3] >= gt[a]["box"][3] - 5]; S["見落とした表のうち、もっと大きい予測に含まれる"] += bool(big)
    for b in range(len(pred)):
        if b not in used: best = max([iou(t["box"], pred[b]["box"]) for t in gt] or [0]); S["余分な表: 正解と少し重なる" if best > 0.1 else "余分な表: 正解と重ならない"] += 1; S["余分な表のうち罫線のまとまり" if pred[b].get("ruled") else "余分な表のうちモデルだけ"] += 1; unm.append((i, "余分", bool(pred[b].get("ruled")), round(best, 2), [round(v) for v in pred[b]["box"]], pred[b]["n_rows"], pred[b]["n_cols"], round(pred[b].get("reg", 0), 2)))
    for a in um: unm.append((i, "見落とし", None, round(max([iou(gt[a]["box"], p["box"]) for p in pred] or [0]), 2), [round(float(v)) for v in gt[a]["box"]], gt[a]["n_rows"], gt[a]["n_cols"]))
    S["対応した表のうち罫線のまとまり"] += sum(bool(pred[b].get("ruled")) for _, b in mt); unm += [(i, "対応", False, 1.0, [round(v) for v in pred[b]["box"]], pred[b]["n_rows"], pred[b]["n_cols"], round(pred[b].get("reg", 0), 2)) for _, b in mt if not pred[b].get("ruled")]
    for a, b in mt: dr = pred[b]["n_rows"] - gt[a]["n_rows"]; dc = pred[b]["n_cols"] - gt[a]["n_cols"]; S["行数の差 " + ("0" if dr == 0 else "+" if dr > 0 else "-")] += 1; S["列数の差 " + ("0" if dc == 0 else "+" if dc > 0 else "-")] += 1
    S["ページまるごと正解"] += len(mt) == len(gt) == len(pred) and all(p[2] for p in per if p[0] == i)
if changed and os.path.exists("tablegt"): json.dump(ori, open("tablegt/orient.json", "w"))
n = S; pr = lambda a, b: a / max(b, 1)
print(f"ページ {n['ページ']}(PART={part or '全部'}, TH_SEP={TF.th_sep}, TH_MERGE={TF.th_merge})")
print(f"  表: 正解 {n['正解の表']}、見つけた {n['見つけた表']}、対応 {n['対応した表']} → 再現率 {pr(n['対応した表'], n['正解の表']):.1%}、適合率 {pr(n['対応した表'], n['見つけた表']):.1%}")
print(f"  対応した表のうち: 行数が一致 {pr(n['行数が一致'], n['対応した表']):.1%}、列数が一致 {pr(n['列数が一致'], n['対応した表']):.1%}、表まるごと正解 {pr(n['表まるごと正解'], n['対応した表']):.1%}(正解の表のうち {pr(n['表まるごと正解'], n['正解の表']):.1%})")
print(f"  セル: 正解 {n['正解のセル']}、見つけた {n['見つけたセル']}、一致 {n['一致したセル']} → 再現率 {pr(n['一致したセル'], n['正解のセル']):.1%}、適合率 {pr(n['一致したセル'], n['見つけたセル']):.1%} | 結合セル {n['結合セルが一致']} / {n['正解の結合セル']}")
print(f"  ページまるごと正解 {pr(n['ページまるごと正解'], n['ページ']):.1%} | 1 ページ {1000 * TF.t / max(n['ページ'], 1):.0f} ms(モデルだけ、待ち時間)")
print("  内訳:", {k: v for k, v in S.items() if k.startswith(("見落と", "余分", "行数の差", "列数の差"))})
if OUT: json.dump({"stats": dict(S), "per": per, "unm": unm},open(OUT + ".json", "w", encoding="utf-8"), ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
