"""サンプル単位の関連判定の共通部品(CPU)。問い(サンプルの項目)とページの文字から、照合の特徴と得点を作る。
  問い = サンプル表の1行(1列目のサンプル名・番号 + 残りの列の値)。ページ = OCR または PDF の文字情報の文字列。"""
import collections, pickle, re, unicodedata
import numpy as np
from rapidfuzz import fuzz, process

SIMP = str.maketrans("查樣额曰请单发处应对实际机总结订购货务与设备检验规记录项类术‐‑‒–—―−─━", "査様額日請単発処応対実際機総結訂購貨務与設備検験規記録項類術---------")   # PP-OCRv5(中国語モデル)が出す簡体字・異体字とダッシュ類を日本の字・半角ハイフンに寄せる
nz = lambda s: re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).upper().translate(SIMP)
_nz_keep_sp = lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s))).upper().translate(SIMP)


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
        m = re.fullmatch(r"[-−▲]?[¥\\]?([\d,]{3,})円?", v)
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


def _id_boundary_ok(text, pos, lx, sub):
    """ID の部分文字列一致で、前後が同じ種類の英数字にそのまま繋がる桁延長(例: S19 と S190、Q3-7 と Q3-70)を除外する。"""
    end = pos + lx
    if end < len(text):
        nxt = text[end]
        if sub[-1].isdigit() and nxt.isdigit():
            return False
        if sub[-1].isascii() and sub[-1].isalpha() and nxt.isascii() and nxt.isalnum():
            return False
    if pos > 0:
        prv = text[pos - 1]
        if sub[0].isdigit() and prv.isdigit():
            return False
        if sub[0] == "#" and prv.isascii() and prv.isalnum():
            return False
    return True


def _find_hits(text, sub, limit=16, is_id=False, raw_sp=None):
    if is_id and raw_sp:
        # 空白を保持した原文がある場合、ASCII英数字トークン境界も検証
        pat = re.escape(sub)
        if sub[0].isascii() and sub[0].isalnum():
            pat = r"(?<![A-Z0-9])" + pat
        if sub[-1].isascii() and sub[-1].isalnum():
            pat = pat + r"(?![A-Z0-9])"
        if not re.search(pat, raw_sp):
            # 改行跨ぎ等で空白除去後にのみ繋がるケースは _id_boundary_ok にフォールバック
            pass
    out = []
    lx = len(sub)
    pos = text.find(sub)
    while pos >= 0:
        if not is_id or _id_boundary_ok(text, pos, lx, sub):
            if not (is_id and raw_sp and lx <= 6 and sub[0].isascii() and sub[0].isalpha()):
                out.append(pos)
            else:
                # 6文字以下の短尺英数IDで raw_sp がある場合、英数字の途中(例: MILE 内の LE)への部分一致を防ぐ
                pat_s = r"(?<![A-Z0-9-])" + re.escape(sub) + r"(?![A-Z0-9])"
                if re.search(pat_s, raw_sp):
                    out.append(pos)
        if len(out) >= limit: break
        pos = text.find(sub, pos + (1 if is_id else max(1, lx)))
    return out


def match(f, t, lp=None):
    """項目 f がページの文字 t にどれだけ現れるか(0〜1)。そのまま含まれれば 1、読み違いを許した一致は 0.75〜0.99。
    lp(B の字種の確率)があれば、確定した文字ではなく確率に問いを当てた得点も使う(番号・日付・金額で、5字以上のとき)。"""
    kind, v, var = f
    is_id = (kind == "id")
    if any(bool(_find_hits(t, x, 1, is_id=is_id)) for x in var if x):
        return 1.0
    soft = 0.0
    if lp is not None and SOFT is not None and kind in ("id", "date", "amt"):
        for x in var:
            q = SOFT[0](x)
            if len(q) >= 5 and "□" not in q: soft = max(soft, SOFT[1](q, lp))
        if soft >= SOFT[2]: return 1.0
        soft = soft if soft >= SOFT[3] else 0.0
    if not t or not v: return soft
    if kind in ("id", "name") and len(v) >= 4:
        r = fuzz.partial_ratio(v, t)
        thr = (84 if len(v) >= 8 else 75) if kind == "id" else 75
        return max(soft, min(r, 99) / 100 if r >= thr else 0.0)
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
        LPS = st.get("LP", {}).get(src); pages = [{"file": RC[i]["file"], "page": RC[i]["page"], "text": nz(TXT[src][i]), "raw": TXT[src][i], "doc": RC[i]["doc"], "i": i, "lp": None if LPS is None else np.asarray(LPS[i], np.float32)} for i in pidx]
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
         "pq", "pq_head", "pq_margin", "pq_rank", "pq_file", "pq_nb",
         "key_exact", "key_fuzz", "exact_frac", "fuzz_all_max", "fuzz_all_sum", "win_bg_max", "win_bg_sum", "best_id_m", "best_id_idf",
         "win_w", "win_frac", "key_near_frac", "win_margin", "win_share",
         "W_minus_nb1", "W_over_fmax", "W_pool_ratio", "sib_exact_key_on_page"]
N_SAMPLE_FEATS = 40
_ID_TOK_RE = re.compile(r"[#A-Z0-9][A-Z0-9\-_/.#]{2,}")


class PageIndex:
    """ページ集合の前計算インデックス(転置2-gram・先頭2-gram・隣接ページ配列)。検索プールごとに1回だけ作る。"""

    def __init__(self, pages):
        self.pages = list(pages)
        self.P = P = len(pages)
        self.texts = texts = [p["text"] for p in pages]
        self.raw_sps = [_nz_keep_sp(p["raw"]) if p.get("raw") else None for p in pages]
        self.id_toks = [set(_ID_TOK_RE.findall(rs)) if rs else None for rs in self.raw_sps]
        self.lps = [p.get("lp") for p in pages]
        self.has_lp = any(l is not None for l in self.lps)

        bg_inv = collections.defaultdict(list)
        head_inv = collections.defaultdict(list)
        bgs = []
        heads = []
        for j, t in enumerate(texts):
            s = {t[i:i + 2] for i in range(len(t) - 1)}
            bgs.append(s)
            for b in s:
                bg_inv[b].append(j)
            h = {t[i:i + 2] for i in range(min(len(t), 160) - 1)}
            heads.append(h)
            for b in h:
                head_inv[b].append(j)
        self.bgs = bgs
        self.heads = heads
        self.bg_inv = {b: np.array(js, dtype=np.int32) for b, js in bg_inv.items()}
        self.head_inv = {b: np.array(js, dtype=np.int32) for b, js in head_inv.items()}
        self.tl = np.array([np.log1p(len(t)) / 10 for t in texts], dtype=np.float32)

        files = [p["file"] for p in pages]
        pg = [p["page"] for p in pages]
        pos = {(files[j], pg[j]): j for j in range(P)}
        byfile = collections.defaultdict(list)
        file_map = {}
        file_id = np.empty(P, dtype=np.int32)
        for j in range(P):
            f = files[j]
            byfile[f].append(j)
            fid = file_map.get(f)
            if fid is None:
                fid = len(file_map)
                file_map[f] = fid
            file_id[j] = fid
        self.file_id = file_id
        self.n_files = len(file_map)

        prev_idx = np.full(P, -1, dtype=np.int32)
        next_idx = np.full(P, -1, dtype=np.int32)
        prev2_idx = np.full(P, -1, dtype=np.int32)
        next2_idx = np.full(P, -1, dtype=np.int32)
        file_log_pages = np.zeros(P, dtype=np.float32)
        pos_norm = np.zeros(P, dtype=np.float32)
        is_first = np.zeros(P, dtype=np.float32)

        for f, js in byfile.items():
            js_arr = np.array(js, dtype=np.int32)
            file_log_pages[js_arr] = np.log(len(js)) / 5
            denom = max(len(js) - 1, 1)
            for j in js:
                pnum = pg[j]
                if (f, pnum - 1) in pos: prev_idx[j] = pos[(f, pnum - 1)]
                if (f, pnum + 1) in pos: next_idx[j] = pos[(f, pnum + 1)]
                if (f, pnum - 2) in pos: prev2_idx[j] = pos[(f, pnum - 2)]
                if (f, pnum + 2) in pos: next2_idx[j] = pos[(f, pnum + 2)]
                is_first[j] = 1.0 if pnum == 1 else 0.0
                pos_norm[j] = (pnum - 1) / denom

        self.has_prev = prev_idx >= 0
        self.has_next = next_idx >= 0
        self.has_prev2 = prev2_idx >= 0
        self.has_next2 = next2_idx >= 0
        self.prev_safe = np.maximum(prev_idx, 0)
        self.next_safe = np.maximum(next_idx, 0)
        self.prev2_safe = np.maximum(prev2_idx, 0)
        self.next2_safe = np.maximum(next2_idx, 0)
        self.file_log_pages = file_log_pages
        self.pos_norm = pos_norm
        self.is_first = is_first

    def nb1_max(self, v):
        out = np.zeros(self.P, dtype=np.float32)
        if self.has_prev.any(): np.maximum(out, np.where(self.has_prev, v[self.prev_safe], 0.0), out=out)
        if self.has_next.any(): np.maximum(out, np.where(self.has_next, v[self.next_safe], 0.0), out=out)
        return out

    def nb2_max(self, v):
        out = self.nb1_max(v)
        if self.has_prev2.any(): np.maximum(out, np.where(self.has_prev2, v[self.prev2_safe], 0.0), out=out)
        if self.has_next2.any(): np.maximum(out, np.where(self.has_next2, v[self.next2_safe], 0.0), out=out)
        return out


_IDX_CACHE = collections.OrderedDict()


def build_index(pages):
    return PageIndex(pages)


def _get_index(tk):
    if "index" in tk and tk["index"] is not None:
        return tk["index"]
    pages = tk["pages"]
    P = len(pages)
    if P == 0:
        return PageIndex(pages)
    key = (P, id(pages[0]), id(pages[-1]))
    cached = _IDX_CACHE.get(key)
    if cached is not None and len(cached.pages) == P and all(a is b and a["text"] is t for a, b, t in zip(pages, cached.pages, cached.texts)):
        _IDX_CACHE.move_to_end(key)
        return cached
    idx = PageIndex(pages)
    _IDX_CACHE[key] = idx
    if len(_IDX_CACHE) > 24:
        _IDX_CACHE.popitem(last=False)
    return idx


def _window_bg(text, bg_counts, n_bg, win_w):
    """文中の 2-gram が狭い窓(幅 win_w)にどれだけ固まって現れるかを返す (最大割合, 窓の中心位置)。行割れ・列混入対策。"""
    hits = []
    for bi, (bg, w) in enumerate(bg_counts):
        p = text.find(bg)
        cnt = 0
        while p >= 0:
            hits.append((p, bi))
            cnt += 1
            if cnt >= 12: break
            p = text.find(bg, p + 2)
    if not hits:
        return 0.0, 0
    hits.sort()
    m = len(bg_counts)
    have = [0] * m
    cur = 0
    best = 0
    best_pos = hits[0][0]
    l = 0
    for r in range(len(hits)):
        pr, br = hits[r]
        if have[br] == 0:
            cur += bg_counts[br][1]
        have[br] += 1
        while pr - hits[l][0] > win_w:
            bl = hits[l][1]
            have[bl] -= 1
            if have[bl] == 0:
                cur -= bg_counts[bl][1]
            l += 1
        if cur > best:
            best = cur
            best_pos = (hits[l][0] + pr) >> 1
    return best / max(n_bg, 1), best_pos


def _match_field_indexed(f, idx):
    """1 項目を転置インデックスで全 P ページに照合し、(m_legacy, m_exact, m_fuzz, win_bg, bg_frac, hit_pos) を返す。"""
    P = idx.P
    texts = idx.texts
    raw_sps = idx.raw_sps
    id_toks = idx.id_toks
    bg_inv = idx.bg_inv
    kind, v, var = f
    is_id = (kind == "id")

    m_exact = np.zeros(P, dtype=np.float32)
    m_soft = np.zeros(P, dtype=np.float32)
    hit_pos = {}

    for x in var:
        lx = len(x)
        if lx == 0: continue
        if lx == 1:
            for j, t in enumerate(texts):
                ps = _find_hits(t, x, 8, is_id=is_id, raw_sp=raw_sps[j])
                if ps:
                    m_exact[j] = 1.0
                    hit_pos.setdefault(j, []).extend(ps)
            continue
        arrs = [bg_inv.get(x[i:i + 2]) for i in range(lx - 1)]
        if any(a is None for a in arrs): continue
        cands = min(arrs, key=len)
        for j in cands:
            t = texts[j]
            ps = _find_hits(t, x, 12, is_id=is_id, raw_sp=raw_sps[j])
            if ps:
                m_exact[j] = 1.0
                hit_pos.setdefault(j, []).extend(ps)

    if idx.has_lp and SOFT is not None and kind in ("id", "date", "amt"):
        for j, (t, lp) in enumerate(zip(texts, idx.lps)):
            if m_exact[j] >= 1.0 or lp is None: continue
            sv = 0.0
            for x in var:
                q = SOFT[0](x)
                if len(q) >= 5 and "□" not in q: sv = max(sv, SOFT[1](q, lp))
            if sv >= SOFT[2]: m_exact[j] = 1.0
            elif sv >= SOFT[3]: m_soft[j] = sv

    bg_frac = np.zeros(P, dtype=np.float32)
    m_fuzz = m_exact.copy()
    win_bg = m_exact.copy()

    if v and P > 0:
        gs = [v[i:i + 2] for i in range(len(v) - 1)] if len(v) >= 2 else []
        if gs:
            cnt = np.zeros(P, dtype=np.int32)
            bg_counts = list(collections.Counter(gs).items())
            for b, w in bg_counts:
                arr = bg_inv.get(b)
                if arr is not None:
                    cnt[arr] += w
            if kind == "name":
                bg_frac = (cnt / len(gs)).astype(np.float32)

            # 編集類似度(全型・長さ4以上、1文字誤読 O/0, I/1, B/8, S/5, カ/力 等を拾う)
            if len(v) >= 4:
                uniq_gs = list(dict.fromkeys(gs))
                ucnt = np.zeros(P, dtype=np.int32)
                for b in uniq_gs:
                    arr = bg_inv.get(b)
                    if arr is not None:
                        ucnt[arr] += 1
                n_ug = len(uniq_gs)
                min_bg = max(1, n_ug - 2 * max(1, len(v) // 4))
                cand_js = np.flatnonzero((m_exact < 1.0) & (ucnt >= min_bg))
                if len(cand_js) > 40:
                    top = np.argpartition(ucnt[cand_js], -40)[-40:]
                    cand_js = cand_js[top]
                if len(cand_js):
                    if is_id:
                        # ID は同一長さ近傍トークン対比を優先し、年度部分(-2026- 等)だけの無関係コード衝突を抑制する
                        lv = len(v)
                        fcut = 84.0 if lv >= 8 else 75.0
                        for j in cand_js:
                            j = int(j)
                            toks = id_toks[j]
                            if toks:
                                near_toks = [tk_s for tk_s in toks if abs(len(tk_s) - lv) <= max(1, lv // 6)]
                                r = max((float(fuzz.ratio(v, tk_s)) for tk_s in near_toks), default=0.0)
                                if r < fcut and lv >= 6:
                                    # 行割れ等でトークンが分断された場合のみ partial_ratio を厳しめ閾値で許容
                                    rp = float(fuzz.partial_ratio(v, texts[j]))
                                    if rp >= 88.0:
                                        r = max(r, rp)
                            else:
                                r = float(fuzz.partial_ratio(v, texts[j]))
                            if r >= fcut:
                                m_fuzz[j] = min(r, 99.0) / 100.0
                    else:
                        scores = process.cdist([v], [texts[j] for j in cand_js], scorer=fuzz.partial_ratio, score_cutoff=75)[0]
                        for ci, r in enumerate(scores):
                            if r >= 75:
                                j = int(cand_js[ci])
                                m_fuzz[j] = min(float(r), 99.0) / 100.0
                # 局所窓 2-gram 密度(行割れ・列混入対策)
                min_wbg = max(1 if len(v) == 4 else 2, int(np.ceil(n_ug * 0.68)))
                w_js = np.flatnonzero((m_exact < 1.0) & ((ucnt >= min_wbg) | (m_fuzz >= 0.75)))
                if len(w_js) > 24:
                    top_w = np.argpartition(ucnt[w_js], -24)[-24:]
                    w_js = w_js[top_w]
                win_w = len(v) + (24 if is_id else 60)
                for j in w_js:
                    wf, wpos = _window_bg(texts[j], bg_counts, len(gs), win_w)
                    if wf > win_bg[j]:
                        win_bg[j] = wf
                    hit_ok = (m_fuzz[j] >= (0.84 if len(v) >= 8 else 0.75)) if is_id else (wf >= 0.65 or m_fuzz[j] >= 0.75)
                    if hit_ok and j not in hit_pos:
                        hit_pos[j] = [wpos]
        elif kind == "name":
            bg_frac = m_exact.copy()

    m_legacy = np.maximum(m_exact, m_soft)
    if kind in ("id", "name") and len(v) >= 4:
        thr = (0.84 if len(v) >= 8 else 0.75) if kind == "id" else 0.75
        m_legacy = np.where(m_exact >= 1.0, 1.0, np.where(m_fuzz >= thr, np.maximum(m_soft, m_fuzz), m_soft))

    if kind != "name":
        bg_frac = m_legacy

    return m_legacy, m_exact, m_fuzz, win_bg, bg_frac, hit_pos


def _page_window_cooccur(n_fields, weights, hit_pos_list, key_idx, P):
    """ページごとに局所窓(幅220字)での共起得点・一致割合・主キー近接割合を求める。"""
    win_w = np.zeros(P, dtype=np.float32)
    win_frac = np.zeros(P, dtype=np.float32)
    key_near_frac = np.zeros(P, dtype=np.float32)
    if n_fields == 0 or P == 0:
        return win_w, win_frac, key_near_frac

    page_hits = collections.defaultdict(list)
    for fi, hp in enumerate(hit_pos_list):
        for j, ps in hp.items():
            for p in ps:
                page_hits[j].append((p, fi))

    denom_f = max(n_fields, 1)
    denom_other = max(n_fields - 1, 1)
    for j, evs in page_hits.items():
        if len(evs) == 1:
            fi = evs[0][1]
            win_w[j] = weights[fi]
            win_frac[j] = 1.0 / denom_f
            continue
        evs.sort()
        have = [0] * n_fields
        cur_w = 0.0
        cur_n = 0
        best_w = 0.0
        best_n = 0
        l = 0
        for r in range(len(evs)):
            pr, fr = evs[r]
            if have[fr] == 0:
                cur_w += weights[fr]
                cur_n += 1
            have[fr] += 1
            while pr - evs[l][0] > 220:
                fl = evs[l][1]
                have[fl] -= 1
                if have[fl] == 0:
                    cur_w -= weights[fl]
                    cur_n -= 1
                l += 1
            if cur_w > best_w or (cur_w == best_w and cur_n > best_n):
                best_w = cur_w
                best_n = cur_n
        win_w[j] = best_w
        win_frac[j] = best_n / denom_f

        if n_fields > 1 and key_idx in range(n_fields):
            kps = hit_pos_list[key_idx].get(j)
            if kps:
                near = 0
                for fi in range(n_fields):
                    if fi == key_idx: continue
                    fps = hit_pos_list[fi].get(j)
                    if fps and any(abs(p - kp) <= 180 for p in fps for kp in kps):
                        near += 1
                key_near_frac[j] = near / denom_other

    return win_w, win_frac, key_near_frac


def pair_features(tk):
    """全(サンプル, ページ)の組の特徴 [U, P, F]。同じ手続のサンプル同士の比較、同じファイルの前後のページ、局所窓での共起、文字類似度を入れる。"""
    idx = _get_index(tk)
    pages, units = tk["pages"], tk["units"]
    P, U = idx.P, len(units)
    if P == 0 or U == 0:
        return np.zeros((U, P, len(FEATS)), np.float32)

    cache = {}

    def mrow(f):
        k = (f[0], f[1])
        res = cache.get(k)
        if res is None:
            m_leg, m_ex, m_fz, wbg, bgf, hpos = _match_field_indexed(f, idx)
            df = float((m_leg > 0).mean())
            idf = float(np.log((1 + P) / (1 + df * P)) / np.log(1 + P))
            res = (m_leg, m_ex, m_fz, wbg, bgf, hpos, idf)
            cache[k] = res
        return res

    X = np.zeros((U, P, len(FEATS)), np.float32)
    W = np.zeros((U, P), dtype=np.float32)
    WIN_W = np.zeros((U, P), dtype=np.float32)
    KEYX = np.zeros((U, P), dtype=np.float32)
    KEY_EX = np.zeros((U, P), dtype=np.float32)
    pids = [u["pid"] for u in units]

    proc_field_counts = {}
    for pid in set(pids):
        c = collections.Counter()
        for k in range(U):
            if pids[k] == pid:
                for g in {(gf[0], gf[1]) for gf in units[k]["fields"]}:
                    c[g] += 1
        proc_field_counts[pid] = c

    for ui, u in enumerate(units):
        fs = u["fields"]
        fc = proc_field_counts[pids[ui]]
        x = X[ui]
        acc = {t: [np.zeros(P, np.float32), np.zeros(P, np.float32)] for t in W0}
        nm = np.zeros(P, np.float32)
        nex = np.zeros(P, np.float32)
        rule = np.zeros(P, np.float32)
        bgm = np.zeros(P, np.float32)
        bgsum = np.zeros(P, np.float32)
        fzm = np.zeros(P, np.float32)
        fzsum = np.zeros(P, np.float32)
        wbgm = np.zeros(P, np.float32)
        wbgsum = np.zeros(P, np.float32)
        best_id_m = np.zeros(P, np.float32)
        best_id_idf = np.zeros(P, dtype=np.float32)
        best_id_score = -1.0
        best_id_idx = 0

        f_weights = []
        f_hpos = []

        for n, f in enumerate(fs):
            m, m_ex, m_fz, wbg, b, hpos, idf = mrow(f)
            uniq = 1.0 / max(1, fc[(f[0], f[1])])
            w = float(W0[f[0]] * idf * uniq)
            f_weights.append(w)
            f_hpos.append(hpos)

            W[ui] += w * m
            nm += (m > 0)
            nex += (m_ex >= 1.0)
            rule += np.where(m == 1, W0[f[0]], np.where(m > 0, W0[f[0]] * 2 / 3, 0))
            wbg_comb = np.maximum(m_ex, wbg)
            wbgm = np.maximum(wbgm, wbg)
            wbgsum += w * wbg_comb

            if f[0] == "name":
                bgm = np.maximum(bgm, b)
                bgsum += b * idf * uniq
            if f[0] == "id":
                m_id_comb = np.maximum(m, m_fz)
                if (m_id_comb > 0).any():
                    cur_best = float((m_id_comb * idf).max())
                    if cur_best > best_id_score:
                        best_id_score = cur_best
                        best_id_idx = n
                best_id_m = np.maximum(best_id_m, m_id_comb)
                best_id_idf = np.maximum(best_id_idf, np.where(m_id_comb > 0, idf, 0.0))

            if n == 0:
                x[:, 0] = m
                x[:, 1] = m * idf
                x[:, 2] = m * uniq
                x[:, 3] = f[0] == "id"
                x[:, 4] = idf
                x[:, 5] = min(len(f[1]), 20) / 20
                KEYX[ui] = (m == 1)
                KEY_EX[ui] = (m_ex >= 1.0)
                x[:, 46] = m_ex
                x[:, 47] = m_fz
            else:
                acc[f[0]][0] = np.maximum(acc[f[0]][0], m)
                acc[f[0]][1] += m * idf * uniq
                fzm = np.maximum(fzm, m_fz)
                fzsum += w * m_fz

        for k, t in enumerate(("id", "name", "date", "amt")):
            x[:, 6 + 2 * k] = acc[t][0]
            x[:, 7 + 2 * k] = acc[t][1]
        nf = max(len(fs), 1)
        x[:, 14] = bgm
        x[:, 15] = bgsum
        x[:, 16] = len(fs) / 6
        x[:, 17] = nm / 6
        x[:, 18] = nm / nf
        x[:, 19] = rule / 10
        x[:, 20] = W[ui]

        x[:, 48] = nex / nf
        x[:, 49] = fzm
        x[:, 50] = fzsum
        x[:, 51] = wbgm
        x[:, 52] = wbgsum
        x[:, 53] = best_id_m
        x[:, 54] = best_id_idf

        ww, wf, knf = _page_window_cooccur(len(fs), f_weights, f_hpos, best_id_idx if best_id_score > 0 else 0, P)
        WIN_W[ui] = ww
        x[:, 55] = ww
        x[:, 56] = wf
        x[:, 57] = knf

        w_max_pool = float(W[ui].max())
        x[:, 62] = W[ui] / (w_max_pool + 1e-6)

    tl = idx.tl
    file_id = idx.file_id
    n_files = idx.n_files
    n_pages_feat = np.log(P) / 7

    for pid in set(pids):
        g = [k for k in range(U) if pids[k] == pid]
        Wg = W[g]
        WWg = WIN_W[g]
        tot = Wg.sum(0) + 1e-6
        ww_tot = WWg.sum(0) + 1e-6
        mx = Wg.max(0)
        key_sum = KEYX[g].sum(0)
        key_ex_sum = KEY_EX[g].sum(0)
        any_on = (Wg > 0).sum(0) / len(g)
        ftot = np.bincount(file_id, weights=tot, minlength=n_files) + 1e-6
        share_all = Wg / tot[None, :]
        n1_share_all = np.stack([idx.nb1_max(share_all[a]) for a in range(len(g))])
        lg = len(g)

        if lg > 1:
            top2_idx = np.argpartition(Wg, -2, axis=0)[-2:]
            top1_i = top2_idx[1]
            top2_i = top2_idx[0]
            c1 = Wg[top1_i, np.arange(P)]
            c2 = Wg[top2_i, np.arange(P)]
            swap = c2 > c1
            best_i = np.where(swap, top2_i, top1_i)
            best_v = np.maximum(c1, c2)
            sec_v = np.minimum(c1, c2)

            wtop2 = np.argpartition(WWg, -2, axis=0)[-2:]
            wc1 = WWg[wtop2[1], np.arange(P)]
            wc2 = WWg[wtop2[0], np.arange(P)]
            wswap = wc2 > wc1
            wbest_i = np.where(wswap, wtop2[0], wtop2[1])
            wbest_v = np.maximum(wc1, wc2)
            wsec_v = np.minimum(wc1, wc2)
        else:
            best_i = None

        for a, ui in enumerate(g):
            w_ui = W[ui]
            ww_ui = WIN_W[ui]
            x = X[ui]
            oth = np.where(best_i == a, sec_v, best_v) if lg > 1 else np.zeros(P, dtype=np.float32)
            w_oth = np.where(wbest_i == a, wsec_v, wbest_v) if lg > 1 else np.zeros(P, dtype=np.float32)
            margin = w_ui - oth

            x[:, 21] = margin
            x[:, 22] = (Wg > w_ui[None]).sum(0) / lg
            x[:, 23] = any_on
            x[:, 24] = key_sum / lg
            x[:, 25] = w_ui / tot
            x[:, 36] = mx
            x[:, 37] = lg / 30
            x[:, 38] = n_pages_feat
            x[:, 35] = tl

            nb1 = idx.nb1_max(w_ui)
            nb2 = idx.nb2_max(w_ui)
            x[:, 26] = nb1
            x[:, 27] = nb2
            x[:, 39] = n1_share_all[a]
            x[:, 30] = np.where(idx.has_prev, margin[idx.prev_safe], 0.0)
            x[:, 31] = np.where(idx.has_next, margin[idx.next_safe], 0.0)

            fmax = np.zeros(n_files, dtype=np.float32)
            np.maximum.at(fmax, file_id, w_ui)
            fmax_p = fmax[file_id]
            fsum = np.bincount(file_id, weights=w_ui, minlength=n_files)
            x[:, 28] = fmax_p
            x[:, 29] = (fsum / ftot)[file_id]
            x[:, 32] = idx.file_log_pages
            x[:, 33] = idx.is_first
            x[:, 34] = idx.pos_norm

            x[:, 58] = ww_ui - w_oth
            x[:, 59] = ww_ui / ww_tot
            x[:, 60] = w_ui - nb1
            x[:, 61] = w_ui / (fmax_p + 1e-6)
            x[:, 63] = (key_ex_sum - KEY_EX[ui]) / max(lg - 1, 1) if lg > 1 else 0.0

    procs = tk.get("procs") or {}
    if procs:
        bg_inv = idx.bg_inv
        head_inv = idx.head_inv
        PQ = {}
        PH = {}
        for pid, names in procs.items():
            gs = [[v[i:i + 2] for i in range(len(v) - 1)] for v in (re.sub(r"\(.*?\)", "", nz(s)) for s in names) if len(v) >= 2]
            if not gs:
                PQ[pid] = np.zeros(P, dtype=np.float32)
                PH[pid] = np.zeros(P, dtype=np.float32)
                continue
            pq_max = np.zeros(P, dtype=np.float32)
            ph_max = np.zeros(P, dtype=np.float32)
            for g in gs:
                lg_len = len(g)
                cnt_p = np.zeros(P, dtype=np.int32)
                cnt_h = np.zeros(P, dtype=np.int32)
                for b, w in collections.Counter(g).items():
                    arr = bg_inv.get(b)
                    if arr is not None: cnt_p[arr] += w
                    harr = head_inv.get(b)
                    if harr is not None: cnt_h[harr] += w
                np.maximum(pq_max, cnt_p / lg_len, out=pq_max)
                np.maximum(ph_max, cnt_h / lg_len, out=ph_max)
            PQ[pid] = pq_max
            PH[pid] = ph_max

        for ui, u in enumerate(units):
            pid = u["pid"]
            if pid not in PQ: continue
            q = PQ[pid]
            oth = [PQ[k] for k in PQ if k != pid]
            x = X[ui]
            x[:, 40] = q
            x[:, 41] = PH[pid]
            x[:, 42] = q - (np.max(oth, 0) if oth else 0)
            x[:, 43] = (np.sum([o > q for o in oth], 0) / len(PQ)) if oth else 0

            pfmax = np.zeros(n_files, dtype=np.float32)
            np.maximum.at(pfmax, file_id, q)
            x[:, 44] = pfmax[file_id]
            x[:, 45] = idx.nb1_max(q)

    return X
