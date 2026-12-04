"""サンプル単位の関連判定の共通部品(CPU)。問い(サンプルの項目)とページの文字から、照合の特徴と得点を作る。
  問い = サンプル表の1行(1列目のサンプル名・番号 + 残りの列の値)。ページ = OCR または PDF の文字情報の文字列。"""
import collections, pickle, re, unicodedata
import numpy as np
from rapidfuzz import fuzz

SIMP = str.maketrans("查樣额曰请单发处应对实际机总结订购货务与设备检验规记录项类术", "査様額日請単発処応対実際機総結訂購貨務与設備検験規記録項類術")   # PP-OCRv5(中国語モデル)が出す簡体字・異体字を日本の字に寄せる
nz = lambda s: re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).upper().translate(SIMP)


# 書き方の決めごと(分野ごとに変わるもの)。既定は「使わない」(2026-12-05 から。和暦の書き方を作らない・税込の金額を探さない・会社の種類の語を取り除かない)。
# 使うときは、プロファイルの match に書く(ocr/domain.py の use_match() が差し替える)。ひとつ前の証跡向けの値は ocr/profiles/audit_prev.json にある。
CONV = {"eras": [],              # 和暦 [名前, 略号, 西暦から引く数, 始まりの年, 終わりの年]。年の範囲が None なら、どの年にも当てはめる。例: ["令和", "R", 2018, None, None]
        "gannen": False,         # 1 年目を「元年」とも書くか
        "tax_multipliers": [],   # 金額を照らすときに、税込の金額も探す倍率。例: [1.1]
        "corp_words": []}        # 名前を照らす前に取り除く、会社の種類の語。例: ["株式会社", "有限会社", "(株)"]
_CORP = None


def set_conventions(c=None):
    """書き方の決めごとを差し替える(c に無い項目は今のまま)。"""
    global _CORP
    if c: CONV.update({k: c[k] for k in CONV if k in c})
    _CORP = "|".join(re.escape(w) for w in sorted(CONV["corp_words"], key=len, reverse=True)); return CONV


def _eras(y):
    """西暦 y → [(名前, 略号, その元号での年)]"""
    return [(n, a, y - base) for n, a, base, first, last in CONV["eras"] if (first is None or y >= first) and (last is None or y <= last)]


def era_base(v):
    """文字列 v に和暦の名前(または「略号 + 数字」の書き出し)があれば、西暦にするために足す数。無ければ None。"""
    for n, a, base, _, _ in CONV["eras"]:
        if n in v or re.match(re.escape(a) + r"\d", v): return base
    return None


def _dvar(y, mo, d):
    s = {f"{y}/{mo:02d}/{d:02d}", f"{y}/{mo}/{d}", f"{y}年{mo}月{d}日", f"{y}年{mo:02d}月{d:02d}日", f"{y}.{mo:02d}.{d:02d}", f"{y}-{mo:02d}-{d:02d}"}
    for n, a, k in _eras(y):
        s |= {f"{a}{k}.{mo}.{d}", f"{n}{k}年{mo}月{d}日"}
        if k == 1 and CONV["gannen"]: s.add(f"{n}元年{mo}月{d}日")
    return s


def _mvar(y, mo):
    """年月だけの日付の表記。"""
    s = {f"{y}/{mo:02d}/", f"{y}/{mo}/", f"{y}年{mo}月", f"{y}年{mo:02d}月", f"{y}.{mo:02d}.", f"{y}-{mo:02d}-"}
    for n, a, k in _eras(y):
        s.add(f"{n}{k}年{mo}月")
        if k == 1 and CONV["gannen"]: s.add(f"{n}元年{mo}月")
    return s


def _avar(k):
    """金額 k の表記(桁区切りあり・なし、税込)。"""
    s = {f"{k:,}", str(k)}
    for m in CONV["tax_multipliers"]: s |= {f"{round(k * m):,}", str(round(k * m))}
    return s


def strip_corp(v, paren=False):
    """会社の種類の語を取り除く。paren=True なら、かっこ書きも取り除く。"""
    pat = "|".join(x for x in (_CORP, r"\(.*?\)" if paren else "") if x)   # 会社の語が空のときは、かっこ書きだけを取り除く(空の候補を混ぜると、かっこ書きが残ってしまう)
    return re.sub(pat, "", v) if pat else v


set_conventions()


def fields(unit, q):
    """問いを、型つきの項目の一覧にする。[(型, 元の値, 照合に使う表記の集合)]。型 = id / date / amt / name。1つ目は必ずサンプル名(1列目)。"""
    out = []
    for n, v in enumerate([unit] + list(q["raw"] if "raw" in q else q.values())):
        v = nz(v)
        if not v:
            if n == 0: out.append(("name", "", set()))
            continue
        m = re.fullmatch(r"(\d{4})[/年.\-](\d{1,2})[/月.\-](\d{1,2})日?", v)
        if m: y, mo, d = map(int, m.groups()); out.append(("date", v, _dvar(y, mo, d))); continue
        m = re.fullmatch(r"(\d{4})[/年.\-](\d{1,2})月?(?:度|分)?", v)
        if m and 1 <= int(m.group(2)) <= 12: y, mo = map(int, m.groups()); out.append(("date", v, _mvar(y, mo))); continue
        m = re.fullmatch(r"[¥\\]?([\d,]{3,})円?", v)
        if m and ("円" in v or "," in v or "¥" in v): k = int(m.group(1).replace(",", "")); out.append(("amt", v, _avar(k))); continue
        if re.fullmatch(r"[A-Z0-9#][A-Z0-9\-_/.#]{1,}", v) and re.search(r"\d", v): out.append(("id", v, {v})); continue
        v2 = strip_corp(v, paren=True)
        if len(v2) >= 2 or n == 0: out.append(("name", v2, {v2} if v2 else set()))
        if n:   # 値の中に埋もれた日付も項目にする
            for y, mo, d in re.findall(r"(\d{4})[/年.\-](\d{1,2})[/月.\-](\d{1,2})", v): out.append(("date", f"{int(y)}/{int(mo):02d}/{int(d):02d}", _dvar(int(y), int(mo), int(d))))
    return out


SOFT = None   # (to_label, spot, 高いしきい値, 低いしきい値)。B の「字の地図」に問いを直接当てる照合を使うときに set_soft() で入れる


def set_soft(hi=0.8, lo=0.6):
    global SOFT
    import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ocr"))
    import ocrsynth, dense_decode; SOFT = (ocrsynth.to_label, dense_decode.spot, hi, lo)


def match(f, t, lp=None):
    """項目 f がページの文字 t にどれだけ現れるか(0〜1)。そのまま含まれれば 1、読み違いを許した一致は 0.75〜0.99。
    lp(B の字種の確率)があれば、確定した文字ではなく確率に問いを当てた得点も使う(番号・日付・金額で、5字以上のとき)。"""
    kind, v, var = f
    if any(x in t for x in var): return 1.0
    soft = 0.0
    if lp is not None and SOFT is not None and kind in ("id", "date", "amt"):
        for x in var:
            q = SOFT[0](x)
            if len(q) >= 5 and "□" not in q: soft = max(soft, SOFT[1](q, lp))
        if soft >= SOFT[2]: return 1.0
        soft = soft if soft >= SOFT[3] else 0.0
    if not t or not v: return soft
    if kind in ("id", "name") and len(v) >= (5 if kind == "id" else 4):
        r = fuzz.partial_ratio(v, t)
        return max(soft, min(r, 99) / 100 if r >= (80 if kind == "id" else 75) else 0.0)
    return soft


W0 = {"id": 3.0, "name": 1.5, "date": 1.0, "amt": 1.0}


def rule_score(fs, t, fuzzy=True, lp=None):
    """学習なしの得点(重みは手で決めたもの)。"""
    s = 0.0
    for f in fs:
        m = match(f, t, lp)
        if m == 1.0: s += W0[f[0]]
        elif m > 0 and fuzzy: s += W0[f[0]] * 2 / 3
    return s


def load_state(path): return pickle.load(open(path, "rb"))


def tasks(st, src):
    """領域ごとに {pages, units, rel} を返す。ページは {file, page, text}、サンプルは {pid, unit, fields}。採点の対象は、問いと正解ページの両方がある単位だけ。"""
    RC, UN, SQ, TXT = st["RC"], st["UN"], st["SQ"], st["TXT"]; out = []
    for a in st["AREAS"]:
        pidx = [i for i, r in enumerate(RC) if r["set"] == a]; us = [u for u in UN if u["area"] == a and u["has_q"] and u["loc"]]
        LPS = st.get("LP", {}).get(src); pages = [{"file": RC[i]["file"], "page": RC[i]["page"], "text": nz(TXT[src][i]), "doc": RC[i]["doc"], "i": i, "lp": None if LPS is None else np.asarray(LPS[i], np.float32)} for i in pidx]
        units = [{"pid": u["pid"], "unit": u["unit"], "fields": fields(u["unit"], SQ[(a, u["pid"], u["unit"])])} for u in us]
        rel = np.array([[(p["file"], p["page"]) in u["loc"] for p in pages] for u in us], bool); out.append({"area": a, "pages": pages, "units": units, "rel": rel, "procs": st["Q"][a]})
    return out


def metrics(tk, S):
    """S[サンプル, ページ] の得点から、サンプルごとの平均適合率(AP)・R適合率と、ページ → 同じ手続の中で最高得点のサンプルの正解数を出す。"""
    aps, rps, ok, n = [], [], 0, 0; rel = tk["rel"]; us = tk["units"]
    for ui in range(len(us)):
        if not rel[ui].any(): continue
        o = np.argsort(-S[ui], kind="stable"); h = rel[ui][o]; aps.append(float((np.cumsum(h) / (np.arange(len(h)) + 1) * h).sum() / rel[ui].sum())); rps.append(float(h[:rel[ui].sum()].mean()))
    for j in range(len(tk["pages"])):
        own = [ui for ui in range(len(us)) if rel[ui, j]]
        for pid in {us[ui]["pid"] for ui in own}:
            cand = [ui for ui in range(len(us)) if us[ui]["pid"] == pid]
            if len(cand) < 2: continue
            cs = S[cand, j]; best = cand[int(np.argmax(cs))]; n += 1; ok += (best in own) and cs.max() > cs.min()   # 全員同点のページは不正解に数える
    return aps, rps, ok, n


def neighbor(tk, S, w=0.5, span=2):
    """同じファイルの前後 span ページの得点の最大値を w 倍して足す(続きのページ・添付を拾う)。"""
    f = [p["file"] for p in tk["pages"]]; g = [p["page"] for p in tk["pages"]]; S2 = S.copy()
    for j in range(len(f)):
        nb = [k for k in range(len(f)) if f[k] == f[j] and 0 < abs(g[k] - g[j]) <= span]
        if nb: S2[:, j] = S[:, j] + w * S[:, nb].max(1)
    return S2


def report(name, T, scorer, quiet=False):
    A, R, ok, n = [], [], 0, 0; per = {}
    for tk in T:
        a, r, o, m = metrics(tk, scorer(tk)); A += a; R += r; ok += o; n += m; per[tk["area"]] = (round(float(np.mean(a)), 3) if a else None, o, m)
    if not quiet: print(f"{name}: units {len(A)}  mean AP {np.mean(A):.3f}  R-precision {np.mean(R):.3f} | page→sample {ok}/{n} = {ok / max(n, 1):.3f}", flush=True)
    return {"units": len(A), "AP": round(float(np.mean(A)), 4), "Rprec": round(float(np.mean(R)), 4), "page_ok": int(ok), "page_n": int(n), "per_area": per}


FEATS = ["key_m", "key_m_idf", "key_m_uniq", "key_is_id", "key_idf", "key_len", "id_max", "id_sum", "name_max", "name_sum", "date_max", "date_sum", "amt_max", "amt_sum", "bg_max", "bg_sum", "n_fields", "n_matched", "frac_matched", "rule", "W",
         "W_minus_best_other", "W_rank", "sib_any_on_page", "sib_key_on_page", "W_share", "nb1", "nb2", "file_max", "file_share", "prev_margin", "next_margin", "file_pages", "is_first", "pos", "text_len", "page_claim", "n_sib", "n_pages", "nb_share",
         "pq", "pq_head", "pq_margin", "pq_rank", "pq_file", "pq_nb"]   # 手続の「想定する証跡の名前」がページの文字にどれだけ現れるか(他の手続との比較つき)
N_SAMPLE_FEATS = 40


def pair_features(tk):
    """全(サンプル, ページ)の組の特徴 [U, P, F]。同じ手続のサンプル同士の比較、同じファイルの前後のページ、その値が一式の中でどれだけ珍しいか、を入れる。"""
    pages, units = tk["pages"], tk["units"]; P, U = len(pages), len(units); texts = [p["text"] for p in pages]; lps = [p.get("lp") for p in pages]; bgs = [{t[i:i + 2] for i in range(len(t) - 1)} for t in texts]; cache = {}

    def mrow(f):
        k = (f[0], f[1])
        if k not in cache:
            m = np.array([match(f, t, l) for t, l in zip(texts, lps)])
            if f[0] == "name" and f[1]: g = [f[1][i:i + 2] for i in range(len(f[1]) - 1)] or [f[1]]; b = np.array([sum(x in s for x in g) / len(g) for s in bgs])
            else: b = m
            df = float((m > 0).mean()); cache[k] = (m, b, np.log((1 + P) / (1 + df * P)) / np.log(1 + P))
        return cache[k]
    X = np.zeros((U, P, len(FEATS)), np.float32); W = np.zeros((U, P)); KEYX = np.zeros((U, P)); pids = [u["pid"] for u in units]
    for ui, u in enumerate(units):
        fs = u["fields"]; sib = [k for k in range(U) if pids[k] == pids[ui] and k != ui]; x = X[ui]; acc = {t: [np.zeros(P), np.zeros(P)] for t in W0}; nm = np.zeros(P); rule = np.zeros(P); bgm = np.zeros(P); bgsum = np.zeros(P)
        for n, f in enumerate(fs):
            m, b, idf = mrow(f); uniq = 1.0 / (1 + sum(any(g[0] == f[0] and g[1] == f[1] for g in units[k]["fields"]) for k in sib)); w = W0[f[0]] * idf * uniq
            W[ui] += w * m; nm += m > 0; rule += np.where(m == 1, W0[f[0]], np.where(m > 0, W0[f[0]] * 2 / 3, 0))
            if f[0] == "name": bgm = np.maximum(bgm, b); bgsum += b * idf * uniq
            if n == 0: x[:, 0] = m; x[:, 1] = m * idf; x[:, 2] = m * uniq; x[:, 3] = f[0] == "id"; x[:, 4] = idf; x[:, 5] = min(len(f[1]), 20) / 20; KEYX[ui] = m == 1
            else: acc[f[0]][0] = np.maximum(acc[f[0]][0], m); acc[f[0]][1] += m * idf * uniq
        for k, t in enumerate(("id", "name", "date", "amt")): x[:, 6 + 2 * k] = acc[t][0]; x[:, 7 + 2 * k] = acc[t][1]
        x[:, 14] = bgm; x[:, 15] = bgsum; x[:, 16] = len(fs) / 6; x[:, 17] = nm / 6; x[:, 18] = nm / max(len(fs), 1); x[:, 19] = rule / 10; x[:, 20] = W[ui]
    files = [p["file"] for p in pages]; pg = [p["page"] for p in pages]; byfile = collections.defaultdict(list)
    for j in range(P): byfile[files[j]].append(j)
    pos = {(files[j], pg[j]): j for j in range(P)}; tl = np.array([np.log1p(len(t)) / 10 for t in texts])
    for pid in set(pids):
        g = [k for k in range(U) if pids[k] == pid]; Wg = W[g]; tot = Wg.sum(0) + 1e-6; mx = Wg.max(0)
        for a, ui in enumerate(g):
            oth = np.delete(Wg, a, 0).max(0) if len(g) > 1 else np.zeros(P); x = X[ui]; margin = W[ui] - oth
            x[:, 21] = margin; x[:, 22] = (Wg > W[ui][None]).sum(0) / len(g); x[:, 23] = (Wg > 0).sum(0) / len(g); x[:, 24] = KEYX[g].sum(0) / len(g); x[:, 25] = W[ui] / tot; x[:, 36] = mx; x[:, 37] = len(g) / 30; x[:, 38] = np.log(P) / 7; x[:, 35] = tl
            for f, js in byfile.items():
                js = np.array(js); fw = W[ui][js]; x[js, 28] = fw.max(); x[js, 29] = fw.sum() / (tot[js].sum() + 1e-6); x[js, 32] = np.log(len(js)) / 5
                for j in js:
                    n1 = [pos[(f, pg[j] + d)] for d in (-1, 1) if (f, pg[j] + d) in pos]; n2 = n1 + [pos[(f, pg[j] + d)] for d in (-2, 2) if (f, pg[j] + d) in pos]
                    if n1: x[j, 26] = W[ui][n1].max(); x[j, 39] = (W[ui][n1] / tot[n1]).max()
                    if n2: x[j, 27] = W[ui][n2].max()
                    if (f, pg[j] - 1) in pos: x[j, 30] = margin[pos[(f, pg[j] - 1)]]
                    if (f, pg[j] + 1) in pos: x[j, 31] = margin[pos[(f, pg[j] + 1)]]
                    x[j, 33] = pg[j] == 1; x[j, 34] = (pg[j] - 1) / max(len(js) - 1, 1)
    procs = tk.get("procs") or {}
    if procs:
        heads = [{t[i:i + 2] for i in range(min(len(t), 300) - 1)} for t in texts]; PQ = {}; PH = {}
        for pid, names in procs.items():
            gs = [[v[i:i + 2] for i in range(len(v) - 1)] for v in (re.sub(r"\(.*?\)", "", nz(x)) for x in names) if len(v) >= 2]
            PQ[pid] = np.array([max((sum(b in s for b in g) / len(g) for g in gs), default=0.0) for s in bgs]); PH[pid] = np.array([max((sum(b in s for b in g) / len(g) for g in gs), default=0.0) for s in heads])
        for ui, u in enumerate(units):
            if u["pid"] not in PQ: continue
            q = PQ[u["pid"]]; oth = [PQ[k] for k in PQ if k != u["pid"]]; x = X[ui]; x[:, 40] = q; x[:, 41] = PH[u["pid"]]; x[:, 42] = q - (np.max(oth, 0) if oth else 0); x[:, 43] = (np.sum([o > q for o in oth], 0) / len(PQ)) if oth else 0
            for f, js in byfile.items():
                js = np.array(js); x[js, 44] = q[js].max()
                for j in js:
                    n1 = [pos[(f, pg[j] + d)] for d in (-1, 1) if (f, pg[j] + d) in pos]
                    if n1: x[j, 45] = q[n1].max()
    return X
