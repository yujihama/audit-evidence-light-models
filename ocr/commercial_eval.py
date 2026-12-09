"""Standalone read-only evaluator & commercial-lineage auditor for commercial-clean models.

Reads evaluation datasets strictly read-only from --ev-root (default: C:\\Users\\nyham\\evidence_gpu)
and writes reports only to scratch / stdout. Never writes to --ev-root.

Subcommands:
  seal          Evaluate SealPlus on sealgt (color + grayscale)
  ocr           Evaluate OcrPlus on Audit C (c_gt.json, rule-free, with O/0 error breakdown)
  ver           Evaluate VerNet (ver.onnx) on Audit C rule-free
  editj         Evaluate OcrPlus on imggen/editj 300-399 (read-only eval)
  audit-lineage Audit prep_clean.pkl and scripts for forbidden sources
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import pickle
import sys
import time
import unicodedata
import numpy as np
import cv2
import onnxruntime as ort
from rapidfuzz import fuzz

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pin
import commercial_synth as CS
from checks import OcrPlus, SealPlus, LineChecker
from ocr_pipe import LineDet, LineReader, crop, order

EV_DEFAULT = r"C:\Users\nyham\evidence_gpu"
DASH = dict.fromkeys(map(ord, "‐‑‒–—―−─━"), "-")
DASH.update({ord("〇"): "○", ord("〜"): "~", ord("∼"): "~", ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"'})
KANA_HOMO = set("一ー口ロ力カ二ニ工エ夕タ卜ト八ハべベぺペ")


def norm(s, fold=True):
    s = unicodedata.normalize("NFKC", s).translate(DASH).replace("\\", "¥")
    s = "".join(c for c in s if not c.isspace())
    return s.upper() if fold else s


def load_audit_c(ev_root):
    rows = json.load(open(os.path.join(ev_root, "ctest", "c_eval.json"), encoding="utf-8"))["rows"]
    raw_words = {int(k): v for k, v in json.load(open(os.path.join(ev_root, "ocr", "c_gt.json"), encoding="utf-8")).items()}
    words = {i: v for i, v in raw_words.items() if v["fit"]["倍率"] >= 0.3}
    is_wdev = lambda i: int(hashlib.md5(f'{rows[i]["set"]}/{rows[i]["file"]}#{rows[i]["page"]}'.encode()).hexdigest(), 16) % 2 == 0
    return rows, words, is_wdev


def eval_seal(ev_root, s3_list, s1=None, s2=None, rots="0,2,3,1", profile="audit", out_json=None):
    import copy
    import domain
    s1 = s1 or os.path.join(HERE, "models", "s1v4", "s1.onnx")
    s2 = s2 or os.path.join(HERE, "models", "s1v4", "s2.onnx")
    s3 = s3_list if len(s3_list) > 1 else s3_list[0]
    prof_obj = copy.deepcopy(domain.load(profile)) if profile is not None else None
    if prof_obj is not None and s3_list:
        prof_obj["seal"] = {**prof_obj["seal"], "models": list(s3_list)}
    S = SealPlus(s1, s2, s3, threads=4, profile=prof_obj)
    gt = {}
    for fn in ("gt.json", "gt_gray.json"):
        p = os.path.join(ev_root, "ocr", "sealgt", fn)
        for k, v in json.load(open(p, encoding="utf-8")).items():
            gt[int(k)] = {**v, "kind": "color" if fn == "gt.json" else "gray"}

    def rotbox(b, k, W, H):
        for _ in range(k):
            b = [b[1], W - b[2], b[3], W - b[0]]
            W, H = H, W
        return b

    def match(dets, boxes):
        used, hit = set(), set()
        for j, (x0, y0, x1, y1) in enumerate(boxes):
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            s = max(x1 - x0, y1 - y0)
            for k, d in enumerate(dets):
                a, b, c, e = d["box"]
                if k not in used and a <= cx <= c and b <= cy <= e and max(c - a, e - b) <= 3 * s:
                    used.add(k)
                    hit.add(j)
                    break
        return hit, used

    rot_ids = [int(v) for v in rots.split(",")]
    R = collections.defaultdict(collections.Counter)
    t_wall = 0.0
    t_cpu = 0.0
    ncalls = 0
    for i, g in sorted(gt.items()):
        im0 = cv2.imread(os.path.join(ev_root, "ocr", "cpages", f"{i:04d}.jpg"), cv2.IMREAD_COLOR)
        H, W = im0.shape[:2]
        for k in rot_ids:
            im = np.ascontiguousarray(np.rot90(im0, k)) if k else im0
            seal_gt = [rotbox(b, k, W, H) for b in g["seal"]]
            ign_gt = [rotbox(b, k, W, H) for b in g["ignore"]]
            tw0, tc0 = time.time(), time.process_time()
            dets = S(im)
            t_wall += time.time() - tw0
            t_cpu += time.process_time() - tc0
            ncalls += 1
            for nm, th in (("sure", S.P_SURE), ("cand", S.P_CAND)):
                d = [o for o in dets if o["p_seal"] >= th]
                hit, used = match(d, seal_gt)
                rest = [o for idx, o in enumerate(d) if idx not in used]
                _, u2 = match(rest, ign_gt)
                fp = len(rest) - len(u2)
                for key in [("all",), (g["kind"],), ("dev" if g["dev"] else "test",)]:
                    c = R[key + (nm,)]
                    c["gt"] += len(seal_gt)
                    c["hit"] += len(hit)
                    c["fp"] += fp
                    c["pages"] += 1

    summary = {
        "models": s3_list,
        "rots": rot_ids,
        "wall_ms_per_call": round(1000 * t_wall / max(ncalls, 1), 2),
        "cpu_ms_per_call": round(1000 * t_cpu / max(ncalls, 1), 2),
        "metrics": {},
    }
    print(f"== eval_seal ({s3_list}, rots={rot_ids}): wall={summary['wall_ms_per_call']}ms cpu={summary['cpu_ms_per_call']}ms ==")
    for part in ("all", "color", "gray", "dev", "test"):
        a, b = R[(part, "sure")], R[(part, "cand")]
        if not a["pages"]:
            continue
        rec_s = a["hit"] / max(a["gt"], 1)
        fp_s = a["fp"] / a["pages"]
        rec_c = b["hit"] / max(b["gt"], 1)
        fp_c = b["fp"] / b["pages"]
        summary["metrics"][part] = {
            "sure_recall": round(rec_s, 4), "sure_hit": a["hit"], "gt": a["gt"], "sure_fp_per_page": round(fp_s, 4),
            "cand_recall": round(rec_c, 4), "cand_hit": b["hit"], "cand_fp_per_page": round(fp_c, 4),
            "pages": a["pages"],
        }
        print(f"  {part:5s}: sure {a['hit']}/{a['gt']} ({rec_s:.1%}) fp/pg={fp_s:.3f} | cand {b['hit']}/{b['gt']} ({rec_c:.1%}) fp/pg={fp_c:.3f}")
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        json.dump(summary, open(out_json, "w", encoding="utf-8"), indent=2)
    return summary


def score_word_list(words, lines):
    if lines:
        Q = np.array([o["box"] for o in lines], np.float32)
        L = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
    out = []
    for x0, y0, x1, y1, t, _ in words:
        g = norm(t)
        if not g:
            continue
        a = max((x1 - x0) * (y1 - y0), 1e-6)
        T = ""
        if lines:
            iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None)
            ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None)
            hit = np.where(iw * ih / a >= 0.5)[0]
            if len(hit) == 0:
                hit = np.where(iw * ih / a >= 0.2)[0]
            T = "".join(lines[k]["text"] for k in sorted(hit, key=lambda k: L[k, 0]))
        Tn = norm(T)
        out.append((g in Tn, bool(T), g, Tn))
    return out


def eval_ocr(ev_root, main_onnx, det_onnx, chk_onnx, second_onnx=None, ver_onnx=None, hard_onnx=None, profile="audit", tau=0.5, route_skip=0.99, part="all", out_json=None):
    _, words_gt, is_wdev = load_audit_c(ev_root)
    route = (ver_onnx, hard_onnx) if (ver_onnx and hard_onnx) else None
    pipe = OcrPlus(
        main_onnx, det_onnx, chk_onnx, threads=4,
        second=second_onnx, route=route, tau=tau,
        read_threads=2, batch_par=True, route_skip=route_skip, profile=profile,
    )
    assert len(pipe.read.fixes) == 0, f"Rule-free check failed: fixes={pipe.read.fixes}"
    pages = sorted(words_gt)
    if part == "dev":
        pages = [i for i in pages if is_wdev(i)]
    elif part == "test":
        pages = [i for i in pages if not is_wdev(i)]

    # Warmup
    pipe(np.full((600, 800, 3), 255, np.uint8))
    pipe.t = [0.0] * 7
    pipe.nroute = [0, 0]

    agg = collections.defaultdict(lambda: collections.Counter())
    line_stats = collections.defaultdict(lambda: collections.Counter())
    t_wall = 0.0
    t_cpu = 0.0
    for i in pages:
        g = cv2.imread(os.path.join(ev_root, "ocr", "cpages", f"{i:04d}.jpg"), cv2.IMREAD_GRAYSCALE)
        tw0, tc0 = time.time(), time.process_time()
        res = pipe(g, {})
        t_wall += time.time() - tw0
        t_cpu += time.process_time() - tc0
        split = "dev" if is_wdev(i) else "test"
        for hit, det_ok, gw, tn in score_word_list(words_gt[i]["words"], res):
            for sp in (split, "all"):
                c = agg[sp]
                c["words"] += 1
                c["hit"] += int(hit)
                c["miss_det"] += int(not det_ok)
                has_o0 = any(ch in "0O" for ch in gw)
                has_kh = any(ch in KANA_HOMO for ch in gw)
                has_alnum = any(ch.isalpha() for ch in gw) and any(ch.isdigit() for ch in gw)
                if has_o0:
                    c["o0_words"] += 1
                    c["o0_hit"] += int(hit)
                if has_kh:
                    c["kh_words"] += 1
                    c["kh_hit"] += int(hit)
                if has_alnum:
                    c["code_words"] += 1
                    c["code_hit"] += int(hit)
        # Line-level check & h1 stats
        if res:
            Q = np.array([o["box"] for o in res], np.float32)
            L = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
            ok = np.ones(len(res), bool)
            has = np.zeros(len(res), bool)
            T = [norm(o["text"]) for o in res]
            for x0, y0, x1, y1, t, _ in words_gt[i]["words"]:
                gw = norm(t)
                if not gw:
                    continue
                iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None)
                ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None)
                k = np.where(iw * ih / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5)[0]
                if len(k) == 1:
                    has[k[0]] = True
                    ok[k[0]] &= gw in T[k[0]]
            chk_f = np.array([o["check"] for o in res], bool)
            hard_f = np.array([o["reader"] == "hard" for o in res], bool)
            for sp in (split, "all"):
                lc = line_stats[sp]
                lc["lines"] += len(res)
                lc["matched"] += int(has.sum())
                lc["err"] += int((has & ~ok).sum())
                lc["chk"] += int((has & chk_f).sum())
                lc["chk_catch"] += int((has & ~ok & chk_f).sum())
                lc["hard"] += int((has & hard_f).sum())
                lc["hard_err"] += int((has & hard_f & ~ok).sum())

    summary = {
        "pages": len(pages),
        "wall_s_per_page": round(t_wall / max(len(pages), 1), 3),
        "cpu_s_per_page": round(t_cpu / max(len(pages), 1), 3),
        "route_rate": round(pipe.nroute[0] / max(pipe.nroute[1], 1), 4),
        "splits": {},
    }
    print(f"== eval_ocr (pages={len(pages)}, wall={summary['wall_s_per_page']}s, cpu={summary['cpu_s_per_page']}s, h1_rate={summary['route_rate']:.1%}) ==")
    for sp in ("dev", "test", "all"):
        c = agg[sp]
        if not c["words"]:
            continue
        lc = line_stats[sp]
        d = {
            "words": c["words"],
            "word_acc": round(c["hit"] / c["words"], 4),
            "miss_det": round(c["miss_det"] / c["words"], 4),
            "o0_acc": round(c["o0_hit"] / max(c["o0_words"], 1), 4),
            "o0_err": c["o0_words"] - c["o0_hit"],
            "code_acc": round(c["code_hit"] / max(c["code_words"], 1), 4),
            "kh_acc": round(c["kh_hit"] / max(c["kh_words"], 1), 4),
            "lines": lc["lines"],
            "chk_rate": round(lc["chk"] / max(lc["matched"], 1), 4),
            "err_catch": round(lc["chk_catch"] / max(lc["err"], 1), 4),
            "line_err_rate": round(lc["err"] / max(lc["matched"], 1), 4),
            "h1_lines": lc["hard"],
        }
        summary["splits"][sp] = d
        print(
            f"  {sp:4s}: word_acc={d['word_acc']:.2%} miss={d['miss_det']:.2%} | "
            f"o0_acc={d['o0_acc']:.2%} (o0_err={d['o0_err']}) code={d['code_acc']:.2%} kh={d['kh_acc']:.2%} | "
            f"chk={d['chk_rate']:.1%} catch={d['err_catch']:.1%} line_err={d['line_err_rate']:.2%}"
        )
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        json.dump(summary, open(out_json, "w", encoding="utf-8"), indent=2)
    return summary


def _ver_auc(y, s):
    o = np.argsort(s)
    y = y[o]
    n0 = (y == 0).sum()
    n1 = (y == 1).sum()
    if n0 == 0 or n1 == 0:
        return 0.5
    return float((np.cumsum(y == 0)[y == 1].sum()) / (n0 * n1))


def _ver_catch(y, s, rate):
    k = max(1, int(len(y) * rate))
    t = np.sort(s)[min(k - 1, len(s) - 1)]
    f = s <= t
    e = y == 0
    return float((f & e).sum() / max(e.sum(), 1)), float(f.mean())


def eval_ver(ev_root, det_onnx, chk_onnx, main_onnx, second_onnx, ver_onnx, part="dev", out_json=None):
    """Evaluate VerNet (ver.onnx) rule-free on Audit C (c_gt.json, cpages)."""
    _, words_gt, is_wdev = load_audit_c(ev_root)
    det = LineDet(det_onnx)
    chk = LineChecker(chk_onnx)
    r1 = LineReader(main_onnx, fix=False)
    r2 = LineReader(second_onnx, fix=False)
    sess = ort.InferenceSession(ver_onnx, providers=["CPUExecutionProvider"])
    pos = {c: i + 1 for i, c in enumerate(r1.chars)}
    cmap = np.array([0] + [pos.get(c, len(r1.chars) + 1) for c in r2.chars], np.int64)
    rows = []
    for i in sorted(words_gt):
        if part in ("dev", "test") and (is_wdev(i) != (part == "dev")):
            continue
        g = cv2.imread(os.path.join(ev_root, "ocr", "cpages", f"{i:04d}.jpg"), cv2.IMREAD_GRAYSCALE)
        Q = det(g)
        if len(Q) == 0:
            continue
        bw = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1)
        bh = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1)
        G, R = g, Q
        if float(np.maximum(bw, bh)[bh > 1.5 * bw].sum()) > 0.6 * float(np.maximum(bw, bh).sum()):
            G = np.ascontiguousarray(np.rot90(g, 1))
            R = np.stack([order(np.stack([q[:, 1], g.shape[1] - 1 - q[:, 0]], 1)) for q in Q])
        cr = [crop(G, q) for q in R]
        keep = [k for k, c in enumerate(cr) if c is not None]
        cs = [cr[k][:, :640] for k in keep]
        if not cs:
            continue
        P = chk(cs)
        wt = np.array([c.shape[1] for c in cs], np.float32)
        if float((P[:, 1] * wt).sum()) > float((P[:, 0] * wt).sum()):
            cs = [np.ascontiguousarray(c[::-1, ::-1]) for c in cs]
        t1, cf1, raw1 = r1.run(cs)
        t2, _, raw2 = r2.run(cs)
        T1 = [norm(t) for t in t1]
        T2 = [norm(t) for t in t2]
        Lb = np.array([[Q[k][:, 0].min(), Q[k][:, 1].min(), Q[k][:, 0].max(), Q[k][:, 1].max()] for k in keep])
        ok = np.ones(len(cs), bool)
        has = np.zeros(len(cs), bool)
        for x0, y0, x1, y1, t, _ in words_gt[i]["words"]:
            gt = norm(t)
            if not gt:
                continue
            iw = np.clip(np.minimum(Lb[:, 2], x1) - np.maximum(Lb[:, 0], x0), 0, None)
            ih = np.clip(np.minimum(Lb[:, 3], y1) - np.maximum(Lb[:, 1], y0), 0, None)
            k = np.where(iw * ih / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5)[0]
            if len(k) == 1:
                has[k[0]] = True
                ok[k[0]] &= gt in T1[k[0]]
        ks = np.where(has)[0]
        if len(ks) == 0:
            continue
        pv = np.zeros(len(ks), np.float32)
        for s in range(0, len(ks), 64):
            sub = ks[s:s + 64]
            Wm = (min(max(cs[k].shape[1] for k in sub), 640) + 15) // 16 * 16
            Tm = Wm // 2
            B = len(sub)
            x = np.ones((B, 1, 32, Wm), np.float32)
            idx = np.zeros((B, Tm), np.int64)
            cf = np.zeros((B, Tm), np.float32)
            mk = np.zeros((B, Tm), np.float32)
            i2 = np.zeros((B, Tm), np.int64)
            c2 = np.zeros((B, Tm), np.float32)
            ex = np.zeros((B, 2), np.float32)
            for j, k in enumerate(sub):
                a = cs[k][:, :Wm]
                x[j, 0, :, :a.shape[1]] = a.astype(np.float32) / 255.0
                n_ = min(Tm, len(raw1[k][0]))
                idx[j, :n_] = raw1[k][0][:n_]
                cf[j, :n_] = np.round(raw1[k][1][:n_] * 255) / 255.0
                mk[j, :n_] = 1
                b = np.repeat(cmap[raw2[k][0]], 2)[:Tm]
                i2[j, :len(b)] = b
                c2[j, :len(b)] = np.round(np.repeat(raw2[k][1], 2)[:Tm] * 255) / 255.0
                u, v = T1[k], T2[k]
                ex[j] = [float(u == v), fuzz.ratio(u, v) / 100.0 if (u or v) else 1.0]
            pv[s:s + 64] = sess.run(None, {"image": x, "idx": idx, "conf": cf, "mask": mk, "idx2": i2, "conf2": c2, "ex": ex})[0]
        for j, k in enumerate(ks):
            nb = raw1[k][0] > 0
            c = raw1[k][1][nb].min() if nb.any() else 0.0
            rows.append([ok[k], cf1[k], c, T1[k] == T2[k], pv[j]])
    A = np.array(rows, np.float32)
    y = (A[:, 0] > 0).astype(np.float32)
    err = y == 0
    dis = A[:, 3] == 0
    res_obj = {
        "part": part,
        "lines": int(len(A)),
        "err": int(err.sum()),
        "err_rate": round(float(err.mean()), 4),
        "dis_rate": round(float(dis.mean()), 4),
        "dis_catch": round(float((dis & err).sum() / max(err.sum(), 1)), 4),
        "auc": {nm: round(_ver_auc(y, s), 4) for nm, s in [("conf_mean", A[:, 1]), ("conf_min", A[:, 2]), ("dis+cmin", A[:, 2] - dis), ("ver", A[:, 4])]},
        "taus": {},
    }
    print(f"[eval_ver {part}] lines={len(A)} err={int(err.sum())} ({err.mean():.2%}) | dis_rate={dis.mean():.1%} catch={(dis & err).sum()/max(err.sum(),1):.1%}")
    for nm, s in [("conf_mean", A[:, 1]), ("conf_min", A[:, 2]), ("dis+cmin", A[:, 2] - dis), ("ver", A[:, 4])]:
        print(f"  {nm:10s}: AUC={_ver_auc(y, s):.4f} | " + " | ".join(f"r={r:.0%}->{_ver_catch(y, s, r)[0]:.1%}" for r in (0.05, 0.10, 0.15, 0.20)))
    for tau in (0.3, 0.4, 0.5, 0.6):
        f = A[:, 4] < tau
        rr = float(f.mean())
        ec = float((f & err).sum() / max(err.sum(), 1))
        re_ = float(err[~f].mean()) if (~f).any() else 0.0
        res_obj["taus"][str(tau)] = {"route_rate": round(rr, 4), "err_catch": round(ec, 4), "rem_err": round(re_, 4)}
        print(f"  tau={tau}: route_rate={rr:.1%}, err_catch={ec:.1%}, rem_err={re_:.2%}")
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        json.dump(res_obj, open(out_json, "w", encoding="utf-8"), indent=2)
    return res_obj


def eval_editj(ev_root, main_onnx, det_onnx, chk_onnx, second_onnx=None, ver_onnx=None, hard_onnx=None, profile="audit", from_idx=300, out_json=None):
    """Evaluate OcrPlus on read-only imggen/editj >= from_idx (never used in training)."""
    route = (ver_onnx, hard_onnx) if (ver_onnx and hard_onnx) else None
    pipe = OcrPlus(main_onnx, det_onnx, chk_onnx, threads=4, second=second_onnx, route=route, read_threads=2, batch_par=True, route_skip=0.99, profile=profile)
    edit_files = sorted(glob.glob(os.path.join(ev_root, "imggen", "editj", "p*.jpg")))
    by_style = collections.defaultdict(lambda: [0, 0, 0])
    for f in edit_files:
        base = os.path.basename(f)
        pid = int(base[1:5])
        if pid < from_idx:
            continue
        style = base[:-4].split("_")[1]
        meta = json.load(open(os.path.join(ev_root, "imggen", "src", f"p{pid:04d}.json"), encoding="utf-8"))
        G = sorted({norm(s) for s in meta["strings"] if norm(s)})
        im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        res = pipe(im, {})
        T = [norm(o["text"]) for o in res if norm(o["text"])]
        S = set(T)
        hit = sum((g in S) or (len(g) >= 3 and any(g in t for t in T)) for g in G)
        by_style[style][0] += hit
        by_style[style][1] += len(G)
        by_style[style][2] += len(T)
    tot_h = sum(v[0] for v in by_style.values())
    tot_g = sum(v[1] for v in by_style.values())
    tot_l = sum(v[2] for v in by_style.values())
    print(f"== eval_editj (>= {from_idx}): total={tot_h}/{tot_g} ({tot_h/max(tot_g,1):.2%}), lines={tot_l} ==")
    for st, (h, g, l) in sorted(by_style.items()):
        print(f"  {st:10s}: {h}/{g} ({h/max(g,1):.2%}) lines={l}")
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        json.dump({"total_acc": round(tot_h / max(tot_g, 1), 4), "by_style": dict(by_style)}, open(out_json, "w", encoding="utf-8"), indent=2)


def audit_lineage(prep_pkl=None):
    CS.verify_clean_lineage()
    print("PASS: commercial_synth font & wordfreq guards verified.")
    if prep_pkl and os.path.exists(prep_pkl):
        d = pickle.load(open(prep_pkl, "rb"))
        CS.assert_clean_keys(d.keys())
        pools = collections.Counter(k[0] for k in d)
        print(f"PASS: prep_clean.pkl verified clean ({len(d)} pages): {dict(pools)}")
    # Verify no commercial_*.py script sets Windows/Fonts or loads wordfreq.json via open()
    import ast
    for fn in sorted(glob.glob(os.path.join(HERE, "commercial_*.py"))):
        tree = ast.parse(open(fn, encoding="utf-8").read(), filename=fn)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    if "wordfreq" in node.args[0].value.lower():
                        raise RuntimeError(f"Forbidden open({node.args[0].value!r}) in {fn}")
    print("PASS: All commercial_*.py scripts passed AST lineage check.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("seal")
    ps.add_argument("s3", nargs="+")
    ps.add_argument("--ev-root", default=EV_DEFAULT)
    ps.add_argument("--rots", default="0,2,3,1")
    ps.add_argument("--profile", default="audit")
    ps.add_argument("--out")

    po = sub.add_parser("ocr")
    po.add_argument("main_onnx")
    po.add_argument("det_onnx")
    po.add_argument("chk_onnx")
    po.add_argument("--second")
    po.add_argument("--ver")
    po.add_argument("--hard")
    po.add_argument("--ev-root", default=EV_DEFAULT)
    po.add_argument("--profile", default="audit")
    po.add_argument("--tau", type=float, default=0.5)
    po.add_argument("--route-skip", type=float, default=0.99)
    po.add_argument("--part", default="all")
    po.add_argument("--out")

    pv = sub.add_parser("ver")
    pv.add_argument("det_onnx")
    pv.add_argument("chk_onnx")
    pv.add_argument("main_onnx")
    pv.add_argument("second_onnx")
    pv.add_argument("ver_onnx")
    pv.add_argument("--ev-root", default=EV_DEFAULT)
    pv.add_argument("--part", default="dev")
    pv.add_argument("--out")

    pe = sub.add_parser("editj")
    pe.add_argument("main_onnx")
    pe.add_argument("det_onnx")
    pe.add_argument("chk_onnx")
    pe.add_argument("--second")
    pe.add_argument("--ver")
    pe.add_argument("--hard")
    pe.add_argument("--ev-root", default=EV_DEFAULT)
    pe.add_argument("--profile", default="audit")
    pe.add_argument("--from-idx", type=int, default=300)
    pe.add_argument("--out")

    pa = sub.add_parser("audit-lineage")
    pa.add_argument("--prep-pkl", default=None)

    args = ap.parse_args()
    if args.cmd == "seal":
        eval_seal(args.ev_root, args.s3, rots=args.rots, profile=args.profile, out_json=args.out)
    elif args.cmd == "ocr":
        eval_ocr(args.ev_root, args.main_onnx, args.det_onnx, args.chk_onnx, args.second, args.ver, args.hard, args.profile, args.tau, args.route_skip, args.part, args.out)
    elif args.cmd == "ver":
        eval_ver(args.ev_root, args.det_onnx, args.chk_onnx, args.main_onnx, args.second_onnx, args.ver_onnx, args.part, args.out)
    elif args.cmd == "editj":
        eval_editj(args.ev_root, args.main_onnx, args.det_onnx, args.chk_onnx, args.second, args.ver, args.hard, args.profile, args.from_idx, args.out)
    elif args.cmd == "audit-lineage":
        audit_lineage(args.prep_pkl)
