

# ---- 第3世代(v3): 大文字と小文字を区別し、実在の語の出やすさを反映した文字列で学習する ----
LOWER = "abcdefghijklmnopqrstuvwxyz"; TR = {ord(c): "-" for c in "‐‑‒–—―−─━"}; TR.update({ord("〜"): "~", ord("∼"): "~", ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"', ord("\\"): "¥"})
JA = []; JA_CDF = None; KATA = []; EN = []; EN_CDF = None; XK = []
PRE = ["PO", "SO", "NO", "ID", "INV", "REQ", "WO", "CR", "DO", "QO", "OP", "OS", "IO", "ORD", "DOC", "LOT", "ISO", "JOB", "COM", "OK", "FAX", "TEL", "No", "Ver", "ver", "Rev", "v", "QA", "QC", "IP", "IT", "OA", "PC", "DB", "FW", "OJT", "ROI", "KPI", "CO", "LTD", "INC", "TO", "CC", "FROM", "Re"]


def _load_v3():
    """語の頻度表(wordfreq の日本語 9 万語・英語 2.5 万語)を読み、字種を決める。字種 = 第2世代の字種 + 小文字 + 頻度表の語に出てくる残りの字。"""
    global JA, JA_CDF, KATA, EN, EN_CDF, XK, CHARS
    import json
    wf = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wordfreq.json"), encoding="utf-8")); seen = set(KEEP + LOWER); base = KEEP + LOWER + "".join(c for c in PUNCT + list("{}^`〇") + KANA + KANJI1 + NAME_EXTRA if not (c in seen or seen.add(c)))
    norm = lambda w: unicodedata.normalize("NFKC", w.translate(TR)).translate(TR); cnt = {}
    for w, f in wf["ja"]:
        for c in norm(w):
            if c not in seen and not c.isspace() and (0x3000 < ord(c) < 0xA000): cnt[c] = cnt.get(c, 0) + 1
    extra = "".join(sorted(c for c, n in cnt.items() if n >= 2 and len(c.encode("shift_jis", "ignore")) == 2)); XK = list(NAME_EXTRA) + list(extra); CHARS = base + extra + OTHER; ok = set(CHARS) - {OTHER}   # 手元の和文フォントで描ける字(Shift_JIS にある字)に限る
    ja = [(norm(w), f) for w, f in wf["ja"] if all(c in ok for c in norm(w)) and not norm(w).isascii()]; JA = [w for w, _ in ja]; p = np.array([f for _, f in ja]) ** 0.5; JA_CDF = np.cumsum(p / p.sum())
    KATA = [w for w in JA if len(w) >= 2 and all(0x30A1 <= ord(c) <= 0x30FC for c in w)]; en = [(w, f) for w, f in wf["en"] if w.isascii() and w.isalpha()]; EN = [w for w, _ in en]; p = np.array([f for _, f in en]) ** 0.5; EN_CDF = np.cumsum(p / p.sum())


def ja_word(rng): return JA[min(int(np.searchsorted(JA_CDF, rng.random())), len(JA) - 1)]


def en_word(rng):
    w = EN[min(int(np.searchsorted(EN_CDF, rng.random())), len(EN) - 1)]; k = rng.random()
    return w if k < 0.5 else w.capitalize() if k < 0.78 else w.upper()


def jp_word_v3(rng):
    k = rng.random(); pool = KANJI1 if rng.random() < 0.8 else XK
    if k < 0.36: return ja_word(rng)
    if k < 0.43: return str(rng.choice(KATA))
    if k < 0.50: return str(rng.choice(G.T1)) + (str(rng.choice(G.T2)) if rng.random() < 0.5 else "")
    if k < 0.54: return str(rng.choice(G.FILL if rng.random() < 0.5 else G.DEPT + G.ITEM))
    if k < 0.59: return G.company(rng) if rng.random() < 0.6 else "".join(rng.choice(pool, int(rng.integers(2, 5)))) + str(rng.choice(G.CO_SUF))
    if k < 0.68:
        sur = str(rng.choice(G.SUR)) if rng.random() < 0.6 else "".join(rng.choice(pool, int(rng.integers(1, 4)))); giv = "".join(rng.choice(GIVEN if rng.random() < 0.6 else pool, int(rng.integers(1, 3))))
        return sur + str(rng.choice(["", "", " ", " "])) + (giv if rng.random() < 0.75 else "")
    if k < 0.76:
        head = "".join(str(rng.choice(pool)) if rng.random() < 0.55 else str(rng.choice(T_WORDS)) for _ in range(int(rng.integers(1, 3))))
        return head + str(rng.choice(PART)) + ("".join(rng.choice(pool, int(rng.integers(1, 3)))) + str(rng.choice(PART)) if rng.random() < 0.5 else "")
    if k < 0.94: return "".join(rng.choice(pool, int(rng.integers(1, 7))))
    return "".join(rng.choice(KANA[:83] if rng.random() < 0.5 else KANA[83:], int(rng.integers(2, 8))))


def sentence(rng):
    """頻度表の語を続けた、文らしい文字列(語の境目に空白は入れない)。"""
    s = ""
    for _ in range(int(rng.integers(2, 10))):
        s += ja_word(rng) if rng.random() < 0.85 else jp_word_v3(rng)
        if rng.random() < 0.08: s += "、"
    return s + ("。" if rng.random() < 0.3 else "")


def ident(rng):
    """番号・型番。英字は O・I・Q も含む全部を使う(第2世代までは除いていたため、O を 0 と読む癖がついた)。"""
    L = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"); D = list("0123456789"); dg = lambda a, b: "".join(rng.choice(D, int(rng.integers(a, b)))); lt = lambda a, b: "".join(rng.choice(L, int(rng.integers(a, b))))
    pre = str(rng.choice(PRE)) if rng.random() < 0.3 else lt(1, 5); sep = str(rng.choice(["-", "-", "-", "", "/", "_", "."])); k = rng.random(); yy = str(rng.choice(["2025", "25", "2512", "2026", "R7", "2024", "26", "2603"]))
    if k < 0.25: return pre + sep + dg(2, 9)
    if k < 0.45: return pre + sep + yy + (sep or "-") + dg(2, 6)
    if k < 0.55: return pre + dg(1, 5) + (sep or "-") + dg(1, 6)
    if k < 0.65: return pre + sep + dg(1, 4) + lt(1, 3)
    if k < 0.75: return lt(1, 3) + (sep or "-") + lt(1, 3) + dg(1, 5)
    if k < 0.83: return pre + "-" + dg(1, 4) + "-" + dg(1, 5)
    if k < 0.90: return dg(1, 5) + (sep or "-") + pre + (sep or "-") + dg(1, 5)
    if k < 0.95: return f"No.{dg(1, 6)}" if rng.random() < 0.5 else f"[{pre}{dg(2, 6)}]"
    return "".join(rng.choice(L + D + D, int(rng.integers(3, 12))))


def code_v3(rng):
    k = rng.random(); D = "0123456789"
    if k < 0.30: s = ident(rng)
    elif k < 0.42: s = G.date_str(rng, G.rand_date(rng, int(rng.integers(2019, 2028))))
    elif k < 0.56: a = int(rng.integers(1, 99999)) * int(rng.choice([1, 1, 10, 100, 1000])); s = str(rng.choice(["{:,}", "{:,}", "{:,}円", "¥{:,}", "{}", "{:,}-", "{:,}.00"])).format(a)
    elif k < 0.62: s = "".join(rng.choice(list(D), int(rng.integers(1, 12))))
    elif k < 0.67: s = f"{int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}" + (f":{int(rng.integers(0, 60)):02d}" if rng.random() < 0.4 else "")
    elif k < 0.71: s = f"{rng.uniform(0, 100):.{int(rng.integers(0, 3))}f}%"
    elif k < 0.75: s = str(rng.choice(["V", "v", "Ver.", "ver"])) + ".".join(str(int(rng.integers(0, 20))) for _ in range(int(rng.integers(2, 4))))
    elif k < 0.80: s = ".".join(str(int(rng.integers(0, 256))) for _ in range(4)) + (f"/{int(rng.integers(8, 33))}" if rng.random() < 0.25 else "")
    elif k < 0.84: s = f"0{int(rng.integers(1, 99))}-{int(rng.integers(100, 9999))}-{int(rng.integers(1000, 9999))}"
    elif k < 0.88: s = f"{en_word(rng).lower()}{str(rng.choice(['.', '_', '']))}{en_word(rng).lower()}@{en_word(rng).lower()}.{str(rng.choice(['co.jp', 'com', 'jp', 'ne.jp', 'or.jp']))}" if rng.random() < 0.5 else f"https://www.{en_word(rng).lower()}.{str(rng.choice(['co.jp', 'com', 'jp']))}/{en_word(rng).lower()}"
    elif k < 0.92: s = f"{int(rng.integers(1, 9999))}/{int(rng.integers(1, 9999))}" if rng.random() < 0.5 else f"{int(rng.integers(0, 999))}.{int(rng.integers(0, 999))}"
    elif k < 0.96: s = f"({int(rng.integers(1, 99))})" if rng.random() < 0.5 else f"#{int(rng.integers(1, 9999))}"
    else: s = f"{int(rng.integers(1, 13))}月{int(rng.integers(1, 29))}日" if rng.random() < 0.5 else f"第{int(rng.integers(1, 99))}{str(rng.choice(['条', '回', '期', '号', '版', '章']))}"
    if rng.random() < 0.03: s = unicodedata.normalize("NFKC", s).translate({c: c + 0xFEE0 for c in range(0x30, 0x3A)})
    return s


def rand_line_v3(rng, max_chars=38):
    k = rng.random(); sp = lambda: " " * int(rng.choice([0, 1, 1, 2, 3])); q = rng.random
    if k < 0.20: return sentence(rng)[:max_chars]
    if k < 0.40: parts = [jp_word_v3(rng) for _ in range(int(rng.integers(1, 5)))]
    elif k < 0.50: parts = [code_v3(rng)]
    elif k < 0.66: parts = [jp_word_v3(rng), str(rng.choice(["", ":", ":", " ", "No.", "No", "#", "="])), code_v3(rng)] + ([jp_word_v3(rng)] if rng.random() < 0.3 else [])
    elif k < 0.84: parts = [(code_v3, jp_word_v3, jp_word_v3, en_word, code_v3)[int(q() * 5)](rng) for _ in range(int(rng.integers(2, 7)))]
    elif k < 0.93: parts = [en_word(rng) for _ in range(int(rng.integers(1, 6)))]
    else: parts = [jp_word_v3(rng), code_v3(rng), jp_word_v3(rng), code_v3(rng)]
    s = ""
    for p in parts:
        if len(s) + len(p) > max_chars: break
        if s and rng.random() < 0.12: s += str(rng.choice(PUNCT[:12] + ["(", ")", ":", "/"]))
        s += (sp() if s else "") + p
    return s or code_v3(rng)


def ctc_len(lab): return len(lab) + sum(a == b for a, b in zip(lab, lab[1:]))   # CTC で必要なコマ数(同じ字が続くところは間に空白が要る)


def line_sample_v3(rng, H=32, max_w=640):
    """第3世代用の1行: (画像 uint8 [32, w], 正解文字列)。読み取りモデルは横 2 画素ごとに 1 コマ出す。細長い書体(横に縮める)と白抜き文字も作る。"""
    for _ in range(20):
        s = rand_line_v3(rng); fs = int(rng.integers(9, 46)); jf = JP_FONTS[int(rng.integers(len(JP_FONTS)))]; lf = LAT_FONTS[int(rng.integers(len(LAT_FONTS)))] if rng.random() < 0.4 else None; track = int(rng.choice([0, 0, 0, 0, 1, 2, 4]))
        pad_l, pad_r = int(rng.integers(0, fs)), int(rng.integers(0, fs)); top = int(rng.uniform(-0.08, 0.45) * fs); bot = int(rng.uniform(-0.05, 0.45) * fs); est = int(fs * (len(s) + 2) * 1.1) + pad_l + pad_r + track * len(s)
        im = Image.new("L", (est, fs * 3), 255); d = ImageDraw.Draw(im); y0 = fs
        if rng.random() < 0.25: draw_line(rng, d, int(rng.integers(0, fs * 2)), y0 - int(fs * rng.uniform(1.05, 1.5)), rand_line_v3(rng, 20), fs, jf, lf, 0)
        if rng.random() < 0.25: draw_line(rng, d, int(rng.integers(0, fs * 2)), y0 + int(fs * rng.uniform(1.05, 1.5)), rand_line_v3(rng, 20), fs, jf, lf, 0)
        chars, x1 = draw_line(rng, d, pad_l, y0, s, fs, jf, lf, 0, track)
        if rng.random() < 0.05: d.line([(pad_l, y0 + int(fs * 1.18)), (x1, y0 + int(fs * 1.18))], fill=0, width=1)   # 下線
        clutter(rng, d, est, fs * 3, fs); a = np.asarray(im)[max(0, y0 - top):y0 + fs + bot + int(fs * 0.12), :int(x1) + pad_r]
        if a.shape[0] < 8 or a.shape[1] < 8: continue
        if rng.random() < 0.5: ang = rng.uniform(-2.2, 2.2); M = cv2.getRotationMatrix2D((a.shape[1] / 2, a.shape[0] / 2), ang, 1.0); a = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderValue=255)
        r = rng.random(); sx = rng.uniform(0.6, 0.95) if r < 0.28 else rng.uniform(1.05, 1.3) if r < 0.33 else 1.0; w = int(round(a.shape[1] * H / a.shape[0] * sx))   # 細長い書体・幅広の書体
        if w > max_w or w < 8: continue
        if rng.random() < 0.5: a = degrade(rng, a); a = cv2.resize(a, (w, H), interpolation=cv2.INTER_AREA)
        else: a = degrade(rng, cv2.resize(a, (w, H), interpolation=cv2.INTER_AREA))
        lab = to_label(s)
        if rng.random() < 0.03: a = 255 - a   # 白抜き文字(読む側でも白黒を直すが、直し損ねに備える)
        if lab and ctc_len(lab) * 2 <= w - 2: return a, lab
    return np.full((H, 64), 255, np.uint8), OTHER
