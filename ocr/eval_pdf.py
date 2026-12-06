"""文字入りの PDF(統合報告書など)で、読み取りを採点する。PDF に埋め込まれた文字と位置を正解にするので、手作業の正解づくりが要らない。
  証跡以外の文書で今の実力を測るための道具(管理簿 7-17 節)。PDF とページ画像はリポジトリに入れない(作業用のフォルダに置く)。

  make  : PDF からページを選んで画像にし、正解(語の位置・文字・字の大きさ・縦書きか・地の色)を作る
  degrade: ページ画像をわざと読みにくくした版を作る(字の位置は変えないので、正解はそのまま使える)
  run   : ページ画像を読む(本体 OcrPlus、または比較用の PP-OCRv5 mobile)
  score : 正解と突き合わせて採点する(全体、文書ごと、字の大きさ・地の色・文字の種類ごと。ページごとの「苦手の目安」との関係も出す)

usage:
  python eval_pdf.py make  PDF_DIR WORK [--pages 20] [--dpi 150]
  python eval_pdf.py degrade WORK OUT KIND          KIND = lowres 粗い解像度 / blur ぼかし / jpeg 強い圧縮 / fax FAX 風 / copy コピーのくり返し風
  python eval_pdf.py run   WORK NAME [--engine own|pp] [--profile audit|general] [--det-limit 1280] [--only DOC] [--lite p60]
  python eval_pdf.py score WORK NAME [NAME ...]
    WORK/pages/<文書>_<ページ>.png、WORK/gt.json、WORK/res_NAME.json、WORK/score_NAME.json ができる。

正解の作り方(make):
  - PDF の文字層を 1 字ずつ取り出し、空白と大きなすき間で「語」に分ける(日本語の文は、行のひと続きが 1 語になる)。
  - 画像にしたときに見えない字(透明、地と同じ色、ページの外)は、その場所の濃淡の差で見分けて外す。
  - 文字層が壊れている字(外字の番号など)を含む語、記号だけの語(目次の点線、箇条書きの点)は外す。
  - 同じ場所に同じくらいの大きさの別の語が重なっているもの(画面に見えていない裏の層の字)は、両方外す。
  - 縦組みの字は、PyMuPDF の返す位置が 1 字ぶん下にずれるので直す。
  - 語ごとに、字の大きさ(ポイント)、縦書き・回転か、地の色(白 / 色つき・写真 / 暗い地に明るい字)を付ける。
採点(score):
  - 語ごとに、その位置に重なる OCR の行をつないだ文字列と比べる(wordeval.py と同じ考え方)。
  - 「読めた字」= 語の字のうち、編集距離で合っていた割合(字数で重みづけ)。「読めた語」= 語がそのまま含まれていた割合。「検出もれ」= 重なる行が無かった語の割合。
  - 比較は NFKC・空白なし・大文字小文字の区別なし(wordeval.norm と同じ)。"""
import collections, glob, json, os, re, sys, time, unicodedata
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DASH = dict.fromkeys(map(ord, "‐‑‒–—―−─━"), "-"); DASH.update({ord("〇"): "○", ord("〜"): "~", ord("∼"): "~", ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"'})   # wordeval.py と同じまとめ方


def norm(s, fold=True):
    s = unicodedata.normalize("NFKC", s).translate(DASH).replace("\\", "¥"); s = "".join(c for c in s if not c.isspace())
    return s.upper() if fold else s


def _opt(args, name, default=None, cast=str):
    """--name 値 の形の引数を取り出す。"""
    if name in args: i = args.index(name); v = cast(args[i + 1]); del args[i:i + 2]; return v
    return default


# ---------- make: PDF → ページ画像と正解 ----------
_LEAD = re.compile(r"[.．・…‥]{3,}")


def _bad_char(c):
    o = ord(c); return 0xE000 <= o <= 0xF8FF or o == 0xFFFD or o < 0x20 or 0xF0000 <= o   # 外字の番号、置き換え文字、制御文字


def page_units(page, gray, z):
    """1 ページの文字層 → 語の一覧 [[x0, y0, x1, y1, 文字, 字の大きさ(pt), 縦書き・回転か, 地の色]](座標は画像の画素)と、外した数。
    地の色: "white" 白い地 / "color" 色つき・写真 / "dark" 暗い地に明るい字"""
    import pymupdf
    H, W = gray.shape; out = []; drop = collections.Counter(); seen = set()
    rd = page.get_text("rawdict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP)
    for b in rd["blocks"]:
        for l in b.get("lines", []):
            vert = bool(l["wmode"] == 1 or abs(l["dir"][0]) < 0.95); ax = 1 if vert else 0; cur = []; units = []
            for s in l["spans"]:
                if s.get("alpha", 255) == 0: drop["透明の字"] += len(s["chars"]); continue
                for ch in s["chars"]:
                    c = ch["c"]; x0, y0, x1, y1 = ch["bbox"]
                    if l["wmode"] == 1: y0, y1 = y0 - (y1 - y0), y0   # 縦組みの字は、PyMuPDF の返す箱が 1 字ぶん下にずれている(伊藤忠・味の素の統合報告書で、画像と重ねて確かめた)
                    gap = cur and abs((x0, y0)[ax] - cur[-1][1][ax + 2]) > 0.8 * s["size"]   # 表の列のように大きく離れた字は別の語にする
                    if c.isspace() or gap:
                        if cur: units.append(cur); cur = []
                    if not c.isspace(): cur.append((c, (x0, y0, x1, y1), s["size"]))
            if cur: units.append(cur)
            for u in units:
                t = _LEAD.sub("", "".join(c for c, _, _ in u))   # 目次の点線は字として数えない
                if not norm(t): continue
                if not any(unicodedata.category(c)[0] in "LN" for c in t): drop["記号だけの語"] += 1; continue   # 罫線代わりの記号、箇条書きの点など
                if any(_bad_char(c) for c in t): drop["文字層が壊れている語"] += 1; continue
                bb = np.array([q for _, q, _ in u]); x0, y0, x1, y1 = bb[:, 0].min() * z, bb[:, 1].min() * z, bb[:, 2].max() * z, bb[:, 3].max() * z
                if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H or x1 - x0 < 2 or y1 - y0 < 2: drop["ページの外"] += 1; continue
                a = gray[max(0, int(y0)):min(H, int(np.ceil(y1))), max(0, int(x0)):min(W, int(np.ceil(x1)))]
                if a.size == 0: drop["ページの外"] += 1; continue
                lo, md, hi = np.percentile(a, [3, 50, 97])
                if hi - lo < 40: drop["見えない字"] += 1; continue
                key = (norm(t), round(x0 / 4), round(y0 / 4))
                if key in seen: drop["重ね書き"] += 1; continue   # 影や太字のために同じ字を 2 回置いてある PDF がある
                seen.add(key); bg = "dark" if md < 128 else ("white" if hi >= 235 else "color")
                out.append([round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1), t, round(max(sz for _, _, sz in u), 1), vert, bg])
    if len(out) >= 2:   # 同じ場所に、同じくらいの大きさの別の語が重なっている = どちらかは画面に見えていない(メニューの裏の層など)。どちらが見えているかは分からないので、両方外す
        B = np.array([u[:4] for u in out], np.float64); S = np.array([u[5] for u in out]); w = B[:, 2] - B[:, 0]; h = B[:, 3] - B[:, 1]
        iw = np.clip(np.minimum(B[:, None, 2], B[None, :, 2]) - np.maximum(B[:, None, 0], B[None, :, 0]), 0, None); ih = np.clip(np.minimum(B[:, None, 3], B[None, :, 3]) - np.maximum(B[:, None, 1], B[None, :, 1]), 0, None)
        m = (iw > 0.5 * np.minimum(w[:, None], w[None, :])) & (ih > 0.6 * np.minimum(h[:, None], h[None, :])) & (np.maximum(S[:, None], S[None, :]) < 1.25 * np.minimum(S[:, None], S[None, :])); np.fill_diagonal(m, False); bad = m.any(1)   # 上付きの注の番号などは字の大きさが違うので残る
        drop["重なった語"] += int(bad.sum()); out = [u for u, b in zip(out, bad) if not b]
    return out, drop


def make(pdf_dir, work, n_pages=20, dpi=150):
    import pymupdf, cv2
    os.makedirs(os.path.join(work, "pages"), exist_ok=True); gt = {}; z = dpi / 72; alldrop = collections.Counter()
    for f in sorted(glob.glob(os.path.join(pdf_dir, "*.pdf"))):
        doc = os.path.splitext(os.path.basename(f))[0]; d = pymupdf.open(f)
        cand = [i for i in range(len(d)) if len(norm(d[i].get_text())) >= 200]   # 文字の少ないページ(表紙、写真だけ)は選ばない
        pick = [cand[int(round(k))] for k in np.linspace(0, len(cand) - 1, min(n_pages, len(cand)))] if cand else []   # 文書の頭から終わりまで、等間隔に選ぶ
        nu = 0
        for i in sorted(set(pick)):
            p = d[i]
            if p.rotation: p.remove_rotation()
            pm = p.get_pixmap(dpi=dpi, alpha=False); img = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3][:, :, ::-1]; gray = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2GRAY)
            units, drop = page_units(p, gray, z); alldrop.update(drop); pid = f"{doc}_{i + 1:03d}"; cv2.imwrite(os.path.join(work, "pages", pid + ".png"), img)
            gt[pid] = {"doc": doc, "page": i + 1, "wh": [pm.width, pm.height], "pt": [round(p.rect.width), round(p.rect.height)], "units": units}; nu += len(units)
        print(f"{doc}: {len(d)} ページ中 {len(set(pick))} ページを選んだ(文字のあるページ {len(cand)})、語 {nu}", flush=True)
    json.dump({"dpi": dpi, "pages": gt}, open(os.path.join(work, "gt.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("ページ", len(gt), "語", sum(len(v["units"]) for v in gt.values()), "字", sum(len(norm(u[4])) for v in gt.values() for u in v["units"]), "外したもの", dict(alldrop))


# ---------- degrade: ページ画像をわざと読みにくくする(字の位置は変えないので、正解はそのまま使える) ----------
def degrade_image(img, kind, rng):
    import cv2
    h, w = img.shape[:2]
    if kind == "lowres": return cv2.resize(cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)   # 半分の解像度で取り込んだ画像
    if kind == "blur": return cv2.GaussianBlur(img, (0, 0), 1.6)   # ピントの甘い取り込み
    if kind == "jpeg": return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 12])[1], cv2.IMREAD_COLOR)   # 強く圧縮した画像
    if kind == "fax":   # 白黒 2 値・粗い・ごみの点(FAX 風)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); g = cv2.resize(g, (int(w * 0.66), int(h * 0.66)), interpolation=cv2.INTER_AREA); b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, 12)
        n = rng.random(b.shape); b[n < 0.002] = 0; b[n > 0.997] = 255; return cv2.cvtColor(cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
    if kind == "copy":   # コピーをくり返した紙(かすれ、濃淡のむら、ざらつき)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), 0.9); g = 255 - (255 - g) * 0.62 + rng.normal(0, 14, g.shape).astype(np.float32)
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]; g = g - 35 * yy; return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    raise ValueError(kind)


KINDS = ("lowres", "blur", "jpeg", "fax", "copy")


def degrade(work, out, kind):
    import cv2
    os.makedirs(os.path.join(out, "pages"), exist_ok=True); G = json.load(open(os.path.join(work, "gt.json"), encoding="utf-8")); rng = np.random.default_rng(0)
    for pid in sorted(G["pages"]): cv2.imwrite(os.path.join(out, "pages", pid + ".png"), degrade_image(cv2.imread(os.path.join(work, "pages", pid + ".png")), kind, rng))
    G["degrade"] = kind; json.dump(G, open(os.path.join(out, "gt.json"), "w", encoding="utf-8"), ensure_ascii=False); print(f"{kind}: {len(G['pages'])} ページ → {out}")


# ---------- run: ページ画像を読む ----------
def run(work, name, engine="own", profile=None, det_limit=None, only=None, lite=None):
    sys.path.insert(0, HERE); os.chdir(HERE)
    import pin, cv2
    gt = json.load(open(os.path.join(work, "gt.json"), encoding="utf-8"))["pages"]; res = {}; t_all = 0.0; c_all = 0.0
    if engine == "own":
        from checks import OcrPlus
        kw = {}
        if profile is not None: kw["profile"] = profile
        if lite: import domain; kw["profile"] = domain.without_models(profile)   # 軽い読み手を試すときは、プロファイルが決めた読み手ではなく、そちらを使う
        if det_limit is not None: kw["det_limit"] = det_limit
        L1, L2 = (f"models/g3f_lite_{lite}/line_body.onnx", f"models/g1_lite_{lite}/line_body.onnx") if lite else ("models/g3f_sp/line_body.onnx", "models/g1_sp/line_body.onnx")   # lite: 軽い読み手(管理簿 7-16)。p80・p70・p60・p50
        ocr = OcrPlus(L1, "models/d4/det.onnx", "models/c2/check.onnx", second=L2, route=("models/v3/ver.onnx", "models/h1_sp/line_body.onnx"), read_threads=2, batch_par=True, route_skip=0.99, **kw)
        ocr(np.full((800, 600, 3), 255, np.uint8))
    else:   # 比較用: PP-OCRv5 mobile(RapidOCR。管理簿 4-4 節と同じ相手)
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import LangRec, OCRVersion, ModelType
        p = {"Global.log_level": "error", "Global.use_cls": False, "Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": ModelType.MOBILE, "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE, "Rec.lang_type": LangRec.CH, "EngineConfig.onnxruntime.intra_op_num_threads": 4}
        if det_limit: p.update({"Det.limit_side_len": det_limit, "Det.limit_type": "max"})
        eng = RapidOCR(params=p)
    for k, (pid, v) in enumerate(sorted(gt.items())):
        if only and v["doc"] != only: continue
        img = cv2.imread(os.path.join(work, "pages", pid + ".png")); t = time.time(); c = time.process_time()
        if engine == "own":
            info = {}; lines = ocr(img, info); res[pid] = {"lines": [{kk: o[kk] for kk in ("box", "text", "conf", "check", "agree", "sim", "min_conf", "diff", "vert", "p_ok", "reader", "src", "kind", "script") if kk in o} for o in lines], "info": {kk: info[kk] for kk in ("side", "up", "quality", "vertical", "second_det") if kk in info}}
        else:
            r = eng(img); res[pid] = {"lines": [] if r.boxes is None else [{"box": [[round(float(a), 1) for a in q] for q in b], "text": t_, "conf": round(float(s), 3)} for b, t_, s in zip(r.boxes, r.txts, r.scores)], "info": {}}
        dt = time.time() - t; t_all += dt; c_all += time.process_time() - c; res[pid]["sec"] = round(dt, 3)
        if k % 10 == 0: print(f"  {pid}: {len(res[pid]['lines'])} 行、{dt:.2f} 秒", flush=True)
    json.dump({"name": name, "engine": engine, "profile": profile, "det_limit": det_limit, "lite": lite, "sec_per_page": round(t_all / max(len(res), 1), 3), "sec_second_det": round(ocr.t2 / max(len(res), 1), 3) if engine == "own" else None, "cpu_per_page": round(c_all / max(len(res), 1), 3), "pages": res}, open(os.path.join(work, f"res_{name}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{name}: {len(res)} ページ、待ち {t_all / max(len(res), 1):.2f} 秒/ページ、CPU {c_all / max(len(res), 1):.2f} 秒/ページ")
    if engine == "own" and ocr.two_scale: print(f"  うち 2 回目の行検出 {ocr.t2 / max(len(res), 1):.2f} 秒/ページ")


# ---------- score: 採点 ----------
def score_page(units, lines):
    """→ 語ごとの {n 字数, hit 読めた語, det 重なる行があるか, acc 読めた字の割合, ...}"""
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein
    if lines: Q = np.array([o["box"] for o in lines], np.float32); L = np.stack([Q[:, :, 0].min(1), Q[:, :, 1].min(1), Q[:, :, 0].max(1), Q[:, :, 1].max(1)], 1)
    out = []
    for x0, y0, x1, y1, t, size, vert, bg in units:
        g = norm(t); a = max((x1 - x0) * (y1 - y0), 1e-6); T = ""; hit = []
        if lines:
            iw = np.clip(np.minimum(L[:, 2], x1) - np.maximum(L[:, 0], x0), 0, None); ih = np.clip(np.minimum(L[:, 3], y1) - np.maximum(L[:, 1], y0), 0, None); hit = np.where(iw * ih / a >= 0.5)[0]
            if len(hit) == 0: hit = np.where(iw * ih / a >= 0.2)[0]   # 語が 2 つの行に分かれて読まれた場合
            T = norm("".join(lines[k]["text"] for k in sorted(hit, key=lambda k: (L[k, 1] if vert else L[k, 0]))))
        if not T: acc = 0.0
        elif len(T) <= len(g): acc = max(0.0, 1 - Levenshtein.distance(g, T) / len(g))
        else: al = fuzz.partial_ratio_alignment(g, T); acc = max(0.0, 1 - Levenshtein.distance(g, T[al.dest_start:al.dest_end]) / len(g))
        out.append({"n": len(g), "hit": g in T, "det": bool(T), "acc": acc, "size": size, "vert": vert, "bg": bg, "g": g, "T": T, "lines": [int(k) for k in hit]})
    return out


def _agg(rows):
    n = sum(r["n"] for r in rows)
    return {"語": len(rows), "字": n, "読めた字": round(sum(r["n"] * r["acc"] for r in rows) / max(n, 1), 4), "読めた語": round(sum(r["hit"] for r in rows) / max(len(rows), 1), 4), "検出もれ": round(sum(not r["det"] for r in rows) / max(len(rows), 1), 4)}


def _script(g):
    if all(c.isascii() for c in g): return "英数字と記号だけ"
    return "日本語を含む"


def _size(s): return "7pt 未満" if s < 7 else "7〜9pt" if s < 9 else "9〜12pt" if s < 12 else "12pt 以上"


def score(work, name, verbose=True):
    gt = json.load(open(os.path.join(work, "gt.json"), encoding="utf-8"))["pages"]; R = json.load(open(os.path.join(work, f"res_{name}.json"), encoding="utf-8")); res = R["pages"]
    charset = set(open(os.path.join(HERE, "models", "g3f", "chars.txt"), encoding="utf-8").read().rstrip("\n")); rows = []; per_page = {}
    for pid, v in gt.items():
        if pid not in res: continue
        sc = score_page(v["units"], res[pid]["lines"])
        for r, u in zip(sc, v["units"]): r["doc"] = v["doc"]; r["pid"] = pid; r["out"] = any(c not in charset for c in norm(u[4], False))
        rows += sc; ls = res[pid]["lines"]; pg = _agg(sc); pg["行"] = len(ls)
        if ls and "check" in ls[0]:
            w = np.array([max(len(o["text"]), 1) for o in ls], np.float64)   # 行の字数で重みづけ
            pg["要確認の率"] = round(float((w * [o["check"] for o in ls]).sum() / w.sum()), 4)
            if "agree" in ls[0]: pg["食い違いの率"] = round(float((w * [o["agree"] is False for o in ls]).sum() / w.sum()), 4)
            if "quality" in res[pid]["info"]:
                pg["目安"] = res[pid]["info"]["quality"]
                if pg["目安"].get("est_err") is not None: pg["誤りの見積もり"] = pg["目安"]["est_err"]
        per_page[pid] = pg
    plain = [r for r in rows if not r["vert"] and not r["out"]]   # 横書きで、読み手の字種だけで書ける語
    out = {"name": name, "engine": R.get("engine"), "profile": R.get("profile"), "det_limit": R.get("det_limit"), "ページ": len(per_page), "待ち(秒/ページ)": R.get("sec_per_page"), "CPU(秒/ページ)": R.get("cpu_per_page"), "全体": _agg(rows), "横書き・字種内": _agg(plain)}
    grp = lambda key, src=rows: {k: _agg([r for r in src if key(r) == k]) for k in sorted({key(r) for r in src})}
    out["文書ごと"] = grp(lambda r: r["doc"]); out["字の大きさ"] = grp(lambda r: _size(r["size"]), plain); out["地の色"] = grp(lambda r: {"white": "白い地", "color": "色つき・写真", "dark": "暗い地に明るい字"}[r["bg"]], plain)
    out["文字の種類"] = grp(lambda r: _script(r["g"]), plain); out["向き"] = grp(lambda r: "縦書き・回転" if r["vert"] else "横書き"); out["字種"] = grp(lambda r: "字種の外の字を含む" if r["out"] else "字種内", [r for r in rows if not r["vert"]])
    out["ページごと"] = per_page
    if any("要確認の率" in p for p in per_page.values()):   # 「苦手の目安」と実際の成績の関係(ページ単位)
        P = [p for p in per_page.values() if "要確認の率" in p and p["字"] >= 100]; acc = np.array([p["読めた字"] for p in P])
        for key in ("誤りの見積もり", "要確認の率", "食い違いの率"):
            if all(key in p for p in P) and len(P) >= 5: x = np.array([p[key] for p in P]); out[f"相関({key} と 読めた字)"] = round(float(np.corrcoef(x, acc)[0, 1]), 3) if x.std() > 0 and acc.std() > 0 else None
    json.dump(out, open(os.path.join(work, f"score_{name}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump([{k: r[k] for k in ("pid", "g", "T", "acc", "size", "bg", "vert", "out")} for r in rows if r["acc"] < 1], open(os.path.join(work, f"miss_{name}.json"), "w", encoding="utf-8"), ensure_ascii=False)   # 誤りの中身を見る用
    if verbose:
        f = lambda a: f"読めた字 {a['読めた字']:.1%}  読めた語 {a['読めた語']:.1%}  検出もれ {a['検出もれ']:.1%}  (語 {a['語']}、字 {a['字']})"
        print(f"== {name}({out['ページ']} ページ、待ち {out['待ち(秒/ページ)']} 秒/ページ、CPU {out['CPU(秒/ページ)']} 秒/ページ)"); print("  全体          :", f(out["全体"])); print("  横書き・字種内:", f(out["横書き・字種内"]))
        for sec in ("文書ごと", "字の大きさ", "地の色", "文字の種類", "向き", "字種"):
            print(f"  [{sec}]")
            for k, a in out[sec].items(): print(f"    {k:　<10}:", f(a))
        for k in out:
            if k.startswith("相関"): print(f"  {k}: {out[k]}")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]; cmd = a.pop(0) if a else ""
    if cmd == "make": n = _opt(a, "--pages", 20, int); dpi = _opt(a, "--dpi", 150, int); make(a[0], a[1], n, dpi)
    elif cmd == "degrade": degrade(a[0], a[1], a[2])
    elif cmd == "run": eng = _opt(a, "--engine", "own"); prof = _opt(a, "--profile"); lim = _opt(a, "--det-limit", None, int); only = _opt(a, "--only"); lite = _opt(a, "--lite"); run(os.path.abspath(a[0]), a[1], eng, prof, lim, only, lite)
    elif cmd == "score":
        for nm in a[1:]: score(a[0], nm)
    else: print(__doc__)
