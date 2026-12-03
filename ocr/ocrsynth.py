"""文字つきの合成画像を作る(読み取りモデルの学習用。検証データは使わない)。
  A 用: 1行の切り抜き(高さ 32)と、その行の正解文字列。
  B 用: 複数行が並ぶページの一部(パッチ)と、1文字ごとの中心位置・大きさ・字種。
  読む字種は 数字・英大文字(小文字は大文字に寄せる)・記号・年月日円。それ以外の文字(漢字・かな)はまとめて「□」1個にする。
  Windows に入っているフォントで描き、スキャン風の劣化(ぼけ、粗さ、ノイズ、二値化、JPEG、罫線、裏写り、印影、傾き)をかける。"""
import functools, os, sys, unicodedata
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rel"))
import synth_rel as G

if os.name == "nt" and os.environ.get("AFFINITY", "FFFF") != "0":   # 画面に出ない処理は Windows が高効率コアだけに寄せるので、高性能コア(i7-12700 では論理 0〜15)に固定する。別の PC では AFFINITY=0 で切る
    import ctypes
    _k = ctypes.WinDLL("kernel32"); _k.GetCurrentProcess.restype = ctypes.c_void_p; _k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; _k.SetProcessAffinityMask(_k.GetCurrentProcess(), int(os.environ.get("AFFINITY", "FFFF"), 16))

FD = "C:/Windows/Fonts/"
JP_FONTS = [("msgothic.ttc", 0), ("msgothic.ttc", 1), ("msgothic.ttc", 2), ("msmincho.ttc", 0), ("msmincho.ttc", 1), ("meiryo.ttc", 0), ("meiryob.ttc", 0), ("YuGothR.ttc", 0), ("YuGothM.ttc", 0), ("YuGothB.ttc", 0), ("YuGothL.ttc", 0), ("yumin.ttf", 0), ("yumindb.ttf", 0),
            ("BIZ-UDGothicR.ttc", 0), ("BIZ-UDGothicB.ttc", 0), ("BIZ-UDMinchoM.ttc", 0), ("UDDigiKyokashoN-R.ttc", 0), ("UDDigiKyokashoN-B.ttc", 0), ("HGRGE.TTC", 0), ("HGRGM.TTC", 0), ("HGRME.TTC", 0), ("HGRMB.TTC", 0), ("HGRKK.TTC", 0), ("HGRGY.TTC", 0), ("HGRPP1.TTC", 0), ("HGRSGU.TTC", 0)]
LAT_FONTS = ["arial.ttf", "arialbd.ttf", "times.ttf", "timesbd.ttf", "cour.ttf", "courbd.ttf", "consola.ttf", "calibri.ttf", "calibrib.ttf", "tahoma.ttf", "verdana.ttf", "georgia.ttf", "OCRB.TTF", "OCRAEXT.TTF", "segoeui.ttf", "segoepr.ttf", "segoesc.ttf", "ARIALN.TTF"]
JP_FONTS = [f for f in JP_FONTS if os.path.exists(FD + f[0])]; LAT_FONTS = [f for f in LAT_FONTS if os.path.exists(FD + f)]
if os.name != "nt":   # Linux(Colab など): apt で入れた日本語フォント(Noto CJK、IPA、Takao、VL ゴシック)と欧文フォント(Liberation、DejaVu、FreeFont)を使う
    import subprocess
    _fc = lambda lang: sorted({l.strip().rstrip(":") for l in subprocess.run(["fc-list", f":lang={lang}", "file"], capture_output=True, text=True).stdout.splitlines() if l.strip()})
    FD = ""; _jp = _fc("ja"); JP_FONTS = [(f, 0) for f in _jp if not any(k in f for k in ("ume-pgs", "ume-tgs", "Sousyo"))]; LAT_FONTS = [f for f in _fc("en") if f not in _jp and any(k in f for k in ("Liberation", "DejaVu", "Free")) and "Oblique" not in f and "Italic" not in f]
if os.environ.get("FONT_DIR"):   # 利用条件のはっきりした書体だけで描く(再配布できるモデルを作り直すとき。free_fonts.py get DIR で取りに行く。docs/release_checklist.md)
    import free_fonts
    FD = ""; JP_FONTS, LAT_FONTS, _hand = free_fonts.listing(os.environ["FONT_DIR"]); assert JP_FONTS and LAT_FONTS, "FONT_DIR に書体がありません(python free_fonts.py get DIR)"
KEEP = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-/.,:¥()#_%+*=@&~年月日円"; OTHER = "□"; CHARS = KEEP + OTHER; C2I = {c: i + 1 for i, c in enumerate(CHARS)}   # 0 は CTC の空白 / 背景
KANA = [chr(c) for c in range(0x3041, 0x3094)] + [chr(c) for c in range(0x30A1, 0x30F7)] + ["ー"]
KANJI1 = []
for _c in range(0x4E00, 0x9FA6):
    try: b = chr(_c).encode("shift_jis")
    except UnicodeEncodeError: continue
    if 0x889F <= int.from_bytes(b, "big") <= 0x9872: KANJI1.append(chr(_c))   # JIS 第1水準


PUNCT = list("、。・「」『』【】〒々※→○×△●■◆?!;'\"<>[]$|")
NAME_EXTRA = [c for c in "澤濱廣邊邉齋齊國眞惠德榮嶋嶌櫻藏瀨條壽寬曾槇檜淺澁瀧聰莊豐龜圓會萬彌與禮靜絋惇椎楢榊樋樫橘櫛柊柾栞茜菫葵蒼蓮凜颯翔遥遙暉煌璃琉瑠瑛玲皐眸瞳碧磯祇禄稔穣笙紬絢綺繭翠耀脩萌葡蕗薗蘭蝶裟諒謙讃迪遼邑郁醇鎧閏隼雫雛靖鞠頌駿魁鮎鯉鳳鴻鵬鷲鷹麟麿黛鼎咲嬉彗昴晃晟暢朋桔梗椿榎槙毬汐洸浩渚湊澪漣燦爽狛琢甫皓睦祥禎稜竣笹篤紗絃綾緋羽脇舜芹苑茉莉菖蒲萩葛蓉薫藍虹詠誼諄賢赳逸遵酉銑錦鑑雀霞鞍頁騎鴨鵜麓龍溝堺埼柵岡阜阪栃茨媛鹿熊梨韓椅畿萎嵐彙煎詣憬稽桁拳股錮勾痕挫塞斬恣摯餌嫉腫呪袖羞蹴憧拭芯腎須裾凄醒脊戚羨腺詮箋膳狙遡曽痩踪捉遜汰唾堆戴誰旦綻緻酎貼嘲捗爪鶴諦溺妬賭藤頓貪丼那奈謎鍋匂捻罵箸氾汎斑眉膝肘訃蔽餅璧蔑哺蜂貌睦勃昧枕蜜冥麺冶弥闇喩湧妖瘍沃拉辣慄侶瞭呂賂弄籠" if len(c.encode("shift_jis", "ignore")) == 2]   # 人名・地名・帳票でよく出る第2水準などの字(Shift_JIS で書ける字に限る = 手元の和文フォントが持っている字)
MODE = "digit"; KEEPSET = set(KEEP); DITHER = False


def set_charset(mode):
    """読む字種を切り替える。"digit" = A 用(番号向け。漢字・かなは □ にまとめる)、"full" = 汎用(かな・記号・JIS 第1水準の漢字・人名で使う字も読む)。"""
    global CHARS, C2I, KEEPSET, MODE
    MODE = mode; seen = set(KEEP)
    if mode == "v3": _load_v3(); C2I = {c: i + 1 for i, c in enumerate(CHARS)}; KEEPSET = set(CHARS) - {OTHER}; return
    CHARS = KEEP + ("".join(c for c in PUNCT + KANA + KANJI1 + NAME_EXTRA if not (c in seen or seen.add(c))) if mode == "full" else "") + OTHER
    C2I = {c: i + 1 for i, c in enumerate(CHARS)}; KEEPSET = set(CHARS) - {OTHER}


def load_charset(path):
    """学習時に書き出した字種の一覧(chars.txt)を読み込む。"""
    global CHARS, C2I, KEEPSET, MODE
    CHARS = open(path, encoding="utf-8").read().rstrip("\n"); C2I = {c: i + 1 for i, c in enumerate(CHARS)}; KEEPSET = set(CHARS) - {OTHER}; MODE = "v3" if "a" in CHARS else "full" if len(CHARS) > 100 else "digit"


def to_label(s):
    """文字列 → 読む字種の列(それ以外は □ にまとめる)。"""
    out = []; s = unicodedata.normalize("NFKC", s.translate(TR)).translate(TR) if MODE == "v3" else unicodedata.normalize("NFKC", s).upper()   # v3 は大文字と小文字を区別し、ダッシュ・波ダッシュの異体を1つにまとめる
    for ch in s:
        if ch.isspace(): continue
        if ch == "\\": ch = "¥"
        if ch in KEEPSET: out.append(ch)
        elif not out or out[-1] != OTHER: out.append(OTHER)
    return "".join(out)


@functools.lru_cache(maxsize=1024)
def font(path, index, size): return ImageFont.truetype(FD + path, size, index=index)


def jp_word(rng):
    k = rng.random()
    if k < 0.45: return str(rng.choice(G.T1)) + (str(rng.choice(G.T2)) if rng.random() < 0.5 else "")
    if k < 0.6: return str(rng.choice(G.FILL))
    if k < 0.7: return G.company(rng)
    if k < 0.78: return str(rng.choice(G.SUR))
    if k < 0.9: return "".join(rng.choice(KANJI1, int(rng.integers(1, 6))))
    return "".join(rng.choice(KANA, int(rng.integers(2, 8))))


GIVEN = list("太郎一二三子美恵智和也樹大翔陽菜結愛花香織奈央真誠健康浩博史明彦雄男夫之介輔平吾朗司志治隆弘光正義勝利幸信孝秀俊直人仁優由佳里沙紀江代枝")
PART = ["の", "を", "に", "は", "が", "で", "と", "も", "から", "まで", "より", "について", "により", "および", "または", "する", "した", "します", "しました", "している", "された", "されます", "ください", "です", "ます", "こと", "ため", "とおり", "など", "における", "に関する"]
T_WORDS = list(G.T1) + list(G.T2) + list(G.DEPT)


def jp_word_full(rng):
    """汎用モデル向けの和文の語。帳票の語・社名・人名のほか、字種を満遍なく見せるための無作為な漢字列・かな列・漢字かな混じり。"""
    k = rng.random(); pool = KANJI1 if rng.random() < 0.85 else NAME_EXTRA
    if k < 0.20: return str(rng.choice(G.T1)) + (str(rng.choice(G.T2)) if rng.random() < 0.5 else "")
    if k < 0.28: return str(rng.choice(G.FILL))
    if k < 0.34: return str(rng.choice(G.DEPT if rng.random() < 0.5 else G.ITEM))
    if k < 0.42: return G.company(rng) if rng.random() < 0.6 else "".join(rng.choice(pool, int(rng.integers(2, 5)))) + str(rng.choice(G.CO_SUF))
    if k < 0.56:   # 人名(姓 + 名)。姓・名とも、一覧にない字の組み合わせも混ぜる
        sur = str(rng.choice(G.SUR)) if rng.random() < 0.6 else "".join(rng.choice(pool, int(rng.integers(1, 4)))); giv = "".join(rng.choice(GIVEN if rng.random() < 0.6 else pool, int(rng.integers(1, 3))))
        return sur + str(rng.choice(["", "", " ", " "])) + (giv if rng.random() < 0.75 else "")
    if k < 0.72:   # 漢字かな混じり
        head = "".join(str(rng.choice(pool)) if rng.random() < 0.55 else str(rng.choice(T_WORDS)) for _ in range(int(rng.integers(1, 3))))
        return head + str(rng.choice(PART)) + ("".join(rng.choice(pool, int(rng.integers(1, 3)))) + str(rng.choice(PART)) if rng.random() < 0.5 else "")
    if k < 0.90: return "".join(rng.choice(pool, int(rng.integers(1, 7))))
    return "".join(rng.choice(KANA[:83] if rng.random() < 0.5 else KANA[83:], int(rng.integers(2, 8))))


def code(rng):
    """番号・日付・金額など、読ませたい文字列を1つ。"""
    k = rng.random(); L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"; D = "0123456789"
    if k < 0.28: s = G.id_template(rng)(int(rng.integers(0, 60)))
    elif k < 0.40: s = G.date_str(rng, G.rand_date(rng, int(rng.integers(2019, 2028))))
    elif k < 0.52: a = int(rng.integers(1, 99999)) * int(rng.choice([1, 10, 100, 1000])); s = str(rng.choice(["{:,}", "{:,}円", "¥{:,}", "{}", "{:,}-"])).format(a)
    elif k < 0.62: s = "".join(rng.choice(list(L + D + D), int(rng.integers(3, 12))))
    elif k < 0.70: s = "".join(rng.choice(list(L + D), int(rng.integers(2, 6)))) + str(rng.choice(["-", "_", "/", "."])) + "".join(rng.choice(list(D), int(rng.integers(2, 7))))
    elif k < 0.75: s = f"{int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}"
    elif k < 0.79: s = f"{rng.uniform(0, 100):.{int(rng.integers(0, 3))}f}%"
    elif k < 0.83: s = "V" + ".".join(str(int(rng.integers(0, 20))) for _ in range(int(rng.integers(2, 4))))
    elif k < 0.87: s = ".".join(str(int(rng.integers(0, 256))) for _ in range(4))
    elif k < 0.91: s = f"0{int(rng.integers(1, 99))}-{int(rng.integers(100, 9999))}-{int(rng.integers(1000, 9999))}"
    elif k < 0.95: s = str(int(rng.integers(0, 10 ** int(rng.integers(1, 9)))))
    else: s = f"({int(rng.integers(1, 99))})" if rng.random() < 0.5 else f"#{int(rng.integers(1, 9999))}"
    if rng.random() < 0.12: s = s.lower()
    if rng.random() < 0.04: s = unicodedata.normalize("NFKC", s).translate({c: c + 0xFEE0 for c in range(0x30, 0x3A)})   # 全角数字
    return s


def rand_line(rng, max_chars=38):
    k = rng.random(); sp = lambda: " " * int(rng.choice([0, 1, 1, 2, 3])); full = MODE == "full"; jw = jp_word_full if full else jp_word; a, b, c, e = (0.40, 0.50, 0.68, 0.92) if full else (0.12, 0.30, 0.55, 0.85)
    if k < a: parts = [jw(rng) for _ in range(int(rng.integers(1, 5)))]
    elif k < b: parts = [code(rng)]
    elif k < c: parts = [jw(rng), str(rng.choice(["", ":", ":", " ", "No.", "No", "#"])), code(rng)] + ([jw(rng)] if rng.random() < 0.3 else [])
    elif k < e: parts = [code(rng) if rng.random() < (0.4 if full else 0.55) else jw(rng) for _ in range(int(rng.integers(2, 7)))]
    else: parts = [jw(rng), code(rng), jw(rng), code(rng)]
    s = ""
    for p in parts:
        if len(s) + len(p) > max_chars: break
        if full and s and rng.random() < 0.12: s += str(rng.choice(PUNCT[:12] + ["(", ")", ":", "/"]))   # 句読点・かっこ
        s += (sp() if s else "") + p
    return s or code(rng)


def draw_line(rng, d, x, y, s, fs, jf, lf, fill, track=0):
    """文字列を (x, y) を左上にして描き、1文字ごとの (中心x, 中心y, 高さ, 字) を返す。和文は jf、英数字は lf(None なら jf)で描く。"""
    chars = []; i = 0
    while i < len(s):
        j = i; asc = ord(s[i]) < 128
        while j < len(s) and (ord(s[j]) < 128) == asc: j += 1
        f = font(lf, 0, fs) if (asc and lf) else font(jf[0], jf[1], fs); run = s[i:j]
        if track:
            for ch in run:
                w = f.getlength(ch); d.text((x, y), ch, font=f, fill=fill); chars.append((x + w / 2, y + fs * 0.55, fs, ch)); x += w + track
        else:
            d.text((x, y), run, font=f, fill=fill); acc = 0.0
            for k, ch in enumerate(run): w = f.getlength(run[:k + 1]); chars.append((x + (acc + w) / 2, y + fs * 0.55, fs, ch)); acc = w
            x += acc
        i = j
    return chars, x


def degrade(rng, a, strength=1.0, th=None):
    """白地に黒で描いた画像(uint8)に、スキャン風の劣化をかける。th = 字の高さの目安(画素。省略時は画像の高さ)。
    劣化を重ねても字が読める範囲に収める: 小さい字では「かすれ」をかけず、ぼかしと縮小を弱める。字と地の濃さの差が小さいときは二値化・網点をかけず、ノイズも弱める。"""
    a = a.astype(np.float32); h, w = a.shape; th = th or h; small = th < 26
    if rng.random() < 0.35:
        k = np.ones((2, 2), np.uint8)
        if rng.random() < 0.6: a = cv2.erode(a, k)   # 線が太る
        elif not small: a = cv2.dilate(a, k)   # かすれる
    bg = rng.uniform(195, 255); ink = min(rng.uniform(0, 95 if rng.random() < 0.85 else 140), bg - (105 if small else 85)); d = bg - ink; a = ink + (a / 255.0) * d; m = rng.random()
    binz = d >= 100 and m < 0.25 * strength; dith = not binz and (MODE == "v3" or DITHER) and d >= 110 and m < 0.33 * strength   # 二値化(FAX 風) / FAX の網点
    if not (binz or dith) and rng.random() < 0.3: gx = np.linspace(rng.uniform(-25, 0), rng.uniform(-25, 0), w)[None]; gy = np.linspace(rng.uniform(-20, 0), 0, h)[:, None]; a = a + gx + gy   # 影・むら
    if rng.random() < 0.65 * strength: a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 1.25) * float(np.clip(th / 32, 0.45, 1.3)) * (0.6 if binz or dith else 1.0))
    if rng.random() < 0.4 * strength: f = rng.uniform(max(0.5, min(0.95, 16 / th)), 0.95); a = cv2.resize(cv2.resize(a, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR if rng.random() < 0.7 else cv2.INTER_CUBIC)
    if not dith and rng.random() < 0.7 * strength: a = a + rng.normal(0, rng.uniform(1, min(13, d / (14 if binz else 10))), a.shape)
    if rng.random() < 0.15 * strength: q = rng.random(a.shape) < rng.uniform(0.001, 0.012); a[q] = rng.uniform(0, 120)   # ごみ
    if binz: a = np.where(a > ink + d * (rng.uniform(0.7, 0.88) if small else rng.uniform(0.6, 0.85)), 255.0, 0.0); a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 0.7))   # しきい値は字と地の間、地に近い側(細い線を残す)
    elif dith:   # 灰色の地が、規則的または不規則な点の模様になる(字は黒のまま残る)
        lvl = rng.uniform(0.86, 0.97); k = 1 if small else int(rng.choice([1, 1, 2]))
        if rng.random() < 0.65: B = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) if rng.random() < 0.5 else np.array([[6, 12, 10, 3], [11, 15, 13, 7], [9, 14, 5, 1], [4, 8, 2, 0]], np.float32); T = np.kron((B + 0.5) / 16, np.ones((k, k), np.float32)); T = np.tile(T, (h // T.shape[0] + 1, w // T.shape[1] + 1))[:h, :w]
        else: T = cv2.resize(rng.random((h // k + 1, w // k + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        a = np.where(np.clip((a - ink) / d, 0, 1) * lvl > T, 255.0, 0.0)
        if rng.random() < 0.5: a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 0.6))
    a = np.clip(a, 0, 255).astype(np.uint8)
    if rng.random() < 0.7 * strength: a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35 if small else 22, 95))])[1], cv2.IMREAD_GRAYSCALE)
    return a


def clutter(rng, d, W, H, fs):
    """罫線・下線・印影・裏写りを描く。"""
    if rng.random() < 0.35:
        for _ in range(int(rng.integers(1, 4))):
            g = int(rng.integers(0, 140)); t = int(rng.integers(1, 3))
            if rng.random() < 0.6: y = int(rng.integers(0, H)); d.line([(0, y), (W, y)], fill=g, width=t)
            else: x = int(rng.integers(0, W)); d.line([(x, 0), (x, H)], fill=g, width=t)
    if rng.random() < 0.06:   # 印影(灰色の円と字)
        r = int(rng.uniform(0.8, 1.6) * fs); cx, cy = int(rng.integers(0, W)), int(rng.integers(0, H)); g = int(rng.integers(110, 200)); d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=g, width=2)
        jf = JP_FONTS[int(rng.integers(len(JP_FONTS)))]; d.text((cx - r * 0.5, cy - r * 0.6), str(rng.choice(G.SUR))[:2], font=font(jf[0], jf[1], max(8, int(r * 0.6))), fill=g)


def line_sample(rng, H=32, max_w=512):
    """A 用: (画像 uint8 [32, w], 正解文字列)。"""
    for _ in range(20):
        s = rand_line(rng); fs = int(rng.integers(13, 46)); jf = JP_FONTS[int(rng.integers(len(JP_FONTS)))]; lf = LAT_FONTS[int(rng.integers(len(LAT_FONTS)))] if rng.random() < 0.4 else None; track = int(rng.choice([0, 0, 0, 0, 1, 2, 4]))
        pad_l, pad_r = int(rng.integers(0, fs)), int(rng.integers(0, fs)); top = int(rng.uniform(-0.08, 0.45) * fs); bot = int(rng.uniform(-0.05, 0.45) * fs); est = int(fs * (len(s) + 2) * 1.1) + pad_l + pad_r + track * len(s)
        im = Image.new("L", (est, fs * 3), 255); d = ImageDraw.Draw(im); y0 = fs
        if rng.random() < 0.25: draw_line(rng, d, int(rng.integers(0, fs * 2)), y0 - int(fs * rng.uniform(1.05, 1.5)), rand_line(rng, 20), fs, jf, lf, 0)   # 上の行がはみ出して写る
        if rng.random() < 0.25: draw_line(rng, d, int(rng.integers(0, fs * 2)), y0 + int(fs * rng.uniform(1.05, 1.5)), rand_line(rng, 20), fs, jf, lf, 0)
        chars, x1 = draw_line(rng, d, pad_l, y0, s, fs, jf, lf, 0, track); clutter(rng, d, est, fs * 3, fs)
        a = np.asarray(im)[max(0, y0 - top):y0 + fs + bot + int(fs * 0.12), :int(x1) + pad_r]
        if a.shape[0] < 8 or a.shape[1] < 8: continue
        if rng.random() < 0.5: ang = rng.uniform(-2.2, 2.2); M = cv2.getRotationMatrix2D((a.shape[1] / 2, a.shape[0] / 2), ang, 1.0); a = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderValue=255)
        w = int(round(a.shape[1] * H / a.shape[0]))
        if w > max_w or w < 8: continue
        if rng.random() < 0.5: a = degrade(rng, a); a = cv2.resize(a, (w, H), interpolation=cv2.INTER_AREA)   # 劣化 → 縮小 / 縮小 → 劣化 の両方
        else: a = degrade(rng, cv2.resize(a, (w, H), interpolation=cv2.INTER_AREA))
        lab = to_label(s)
        if lab and len(lab) * 4 <= w: return a, lab
    return np.full((H, 64), 255, np.uint8), OTHER


def patch_sample(rng, W=512, H=384, stride=4, with_text=False):
    """B 用: (画像 uint8 [H, W], 字種の地図 int64 [H/4, W/4](0 = 背景、-1 = 無視)、大きさの地図 float32)。"""
    im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im); y = int(rng.integers(-10, 20)); chars = []; texts = []; jf0 = JP_FONTS[int(rng.integers(len(JP_FONTS)))]; lf0 = LAT_FONTS[int(rng.integers(len(LAT_FONTS)))] if rng.random() < 0.4 else None; fs0 = int(rng.integers(13, 40))
    while y < H:
        same = rng.random() < 0.7; fs = fs0 if same else int(rng.integers(12, 46)); jf = jf0 if same else JP_FONTS[int(rng.integers(len(JP_FONTS)))]; lf = lf0 if same else None; x = int(rng.integers(-30, W // 3)) if rng.random() < 0.8 else int(rng.integers(0, W))
        if rng.random() < 0.12: y += int(fs * rng.uniform(0.5, 3)); continue
        while x < W:   # 1行に、間を空けていくつか並べる(表の列のように)
            s = rand_line(rng, int(rng.integers(4, 30))); x_a = x; c, x = draw_line(rng, d, x, y, s, fs, jf, lf, 0, int(rng.choice([0, 0, 0, 1, 2]))); chars += c; texts.append((s, x_a >= 2 and x <= W - 2 and y >= 2 and y + fs * 1.15 <= H)); x += int(fs * rng.uniform(0.6, 6))
            if rng.random() < 0.35: break
        y += int(fs * rng.uniform(1.05, 2.4))
    clutter(rng, d, W, H, fs0); clutter(rng, d, W, H, fs0); a = np.asarray(im); P = np.array([[c[0], c[1]] for c in chars], np.float32).reshape(-1, 2)
    if rng.random() < 0.5:
        ang = rng.uniform(-1.6, 1.6); M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0); a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
        if len(P): P = P @ M[:, :2].T + M[:, 2]
    a = degrade(rng, a); cls = np.zeros((H // stride, W // stride), np.int64); size = np.zeros((H // stride, W // stride), np.float32)
    for (cx, cy), c in zip(P, chars):
        ch = unicodedata.normalize("NFKC", c[3]).upper(); ch = "¥" if ch == "\\" else ch
        if ch.isspace() or len(ch) != 1: continue
        k = C2I[ch if ch in KEEP else OTHER]; gx, gy = int(cx // stride), int(cy // stride)
        if not (0 <= gx < W // stride and 0 <= gy < H // stride): continue
        r = max(1, int(c[2] * 0.22 / stride)); sub = cls[max(0, gy - r):gy + r + 1, max(0, gx - r):gx + r + 1]; sub[sub == 0] = -1   # 中心のまわりは採点しない
        cls[gy, gx] = k; size[gy, gx] = c[2] / 32.0
    return (a, cls, size, texts) if with_text else (a, cls, size)


# ---- 第3世代(v3): 大文字と小文字を区別し、実在の語の出やすさを反映した文字列で学習する ----
LOWER = "abcdefghijklmnopqrstuvwxyz"; TR = {ord(c): "-" for c in "‐‑‒–—―−─━"}; TR.update({ord("〇"): "○", ord("〜"): "~", ord("∼"): "~", ord("’"): "'", ord("‘"): "'", ord("“"): '"', ord("”"): '"', ord("\\"): "¥"})
JA = []; JA_CDF = None; KATA = []; EN = []; EN_CDF = None; XK = []; KP = []; KP_CDF = None; SYM3 = "Φφ▲▼▽◇☆★←↑↓⇒⇔≦≧≠±÷°〃§αβγμΩ"
HW = {}   # 全角カタカナ → 半角カタカナ(銀行の明細やシステムの印字に出る)
for _c in range(0xFF66, 0xFFA0):
    for _m in ("", "ﾞ", "ﾟ"):
        _f = unicodedata.normalize("NFKC", chr(_c) + _m)
        if len(_f) == 1: HW.setdefault(_f, chr(_c) + _m)


def to_half(s): return "".join(HW.get(c, c) for c in s)
KEIGO = ["御中", "御中", "御中", "御請求書", "御見積書", "御社", "御担当者様", "貴社", "各位", "殿", "様", "拝啓", "敬具", "御見積金額", "御請求金額", "御注文", "御芳名", "御住所", "御氏名", "ご担当者様", "ご査収", "卸売", "棚卸", "御礼", "御依頼", "御確認", "御承認", "御回答", "記", "以上"]
ITW = ["tcp", "udp", "http", "https", "ssh", "ftp", "sftp", "smtp", "pop3", "imap", "imaps", "dns", "ntp", "snmp", "rdp", "sql", "oracle", "mysql", "postgresql", "ldap", "smb", "nfs", "vpn", "ssl", "tls", "proxy", "http-proxy", "http-alt", "submission", "telnet", "icmp", "any", "allow", "deny", "permit", "open", "closed", "filtered", "root", "admin", "user", "backup", "batch", "job", "log", "error", "warning", "info", "ok", "ng", "null", "true", "false", "windows", "linux", "server", "client", "web", "app", "db", "dmz", "lan", "wan", "fw", "id", "os"]
PRE = ["PO", "SO", "NO", "ID", "INV", "REQ", "WO", "CR", "DO", "QO", "OP", "OS", "IO", "ORD", "DOC", "LOT", "ISO", "JOB", "COM", "OK", "FAX", "TEL", "No", "Ver", "ver", "Rev", "v", "QA", "QC", "IP", "IT", "OA", "PC", "DB", "FW", "OJT", "ROI", "KPI", "CO", "LTD", "INC", "TO", "CC", "FROM", "Re"]


def _load_v3():
    """語の頻度表(wordfreq の日本語 9 万語・英語 2.5 万語)を読み、字種を決める。字種 = 第2世代の字種 + 小文字 + 頻度表の語に出てくる残りの字。"""
    global JA, JA_CDF, KATA, EN, EN_CDF, XK, CHARS, KP, KP_CDF
    import json
    wf = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wordfreq.json"), encoding="utf-8")); seen = set(KEEP + LOWER); base = KEEP + LOWER + "".join(c for c in PUNCT + list("{}^`" + SYM3) + KANA + KANJI1 + NAME_EXTRA if not (c in seen or seen.add(c)))
    norm = lambda w: unicodedata.normalize("NFKC", w.translate(TR)).translate(TR); cnt = {}
    for w, f in wf["ja"]:
        for c in norm(w):
            if c not in seen and not c.isspace() and (0x3000 < ord(c) < 0xA000): cnt[c] = cnt.get(c, 0) + 1
    extra = "".join(sorted(c for c, n in cnt.items() if n >= 2 and len(c.encode("shift_jis", "ignore")) == 2)); XK = list(NAME_EXTRA) + list(extra); CHARS = base + extra + OTHER; ok = set(CHARS) - {OTHER}   # 手元の和文フォントで描ける字(Shift_JIS にある字)に限る
    ja = [(norm(w), f) for w, f in wf["ja"] if all(c in ok for c in norm(w)) and not norm(w).isascii()]; JA = [w for w, _ in ja]; p = np.array([f for _, f in ja]) ** 0.5; JA_CDF = np.cumsum(p / p.sum())
    kc = {}
    for w, f in ja:
        for c in w:
            if 0x4E00 <= ord(c) < 0xA000: kc[c] = kc.get(c, 0.0) + f ** 0.5
    KP = sorted(kc); q = np.array([kc[c] for c in KP]) ** 0.5; KP_CDF = np.cumsum(q / q.sum())   # 漢字の出やすさ(語の頻度表から。平方根でならす)
    KATA = [w for w in JA if len(w) >= 2 and all(0x30A1 <= ord(c) <= 0x30FC for c in w)]; en = [(w, f) for w, f in wf["en"] if w.isascii() and w.isalpha()]; EN = [w for w, _ in en]; p = np.array([f for _, f in en]) ** 0.5; EN_CDF = np.cumsum(p / p.sum())


def ja_word(rng): return JA[min(int(np.searchsorted(JA_CDF, rng.random())), len(JA) - 1)]


def en_word(rng):
    w = EN[min(int(np.searchsorted(EN_CDF, rng.random())), len(EN) - 1)]; k = rng.random()
    return w if k < 0.5 else w.capitalize() if k < 0.78 else w.upper()


class _KPool:
    """漢字を選ぶ: 半分は全部の字から均等に(珍しい字も見せる)、半分は出やすさに沿って(「日」と「曰」のような似た字で、よく出る方を優先させる)。"""
    def __init__(self, base): self.base = base
    def pick(self, rng): return str(rng.choice(self.base)) if rng.random() < 0.5 else KP[min(int(np.searchsorted(KP_CDF, rng.random())), len(KP) - 1)]


def _kchoice(rng, pool, n): return [pool.pick(rng) for _ in range(n)]


def jp_word_v3(rng):
    k = rng.random(); pool = _KPool(KANJI1 if rng.random() < 0.8 else XK)
    if k < 0.012: return str(rng.choice(KEIGO))
    if k < 0.027: return str(rng.choice(list("OOOTVUCHLXSYABDEFGIJKMNPQRWZ"))) + str(rng.choice(KATA))   # Oリング、Tシャツ、Vベルト のような 英字1字 + カタカナ語
    if k < 0.36: return ja_word(rng)
    if k < 0.43: return str(rng.choice(KATA))
    if k < 0.50: return str(rng.choice(G.T1)) + (str(rng.choice(G.T2)) if rng.random() < 0.5 else "")
    if k < 0.54: return str(rng.choice(G.FILL if rng.random() < 0.5 else G.DEPT + G.ITEM))
    if k < 0.59: return G.company(rng) if rng.random() < 0.6 else "".join(_kchoice(rng, pool, int(rng.integers(2, 5)))) + str(rng.choice(G.CO_SUF))
    if k < 0.68:
        sur = str(rng.choice(G.SUR)) if rng.random() < 0.6 else "".join(_kchoice(rng, pool, int(rng.integers(1, 4)))); giv = "".join((rng.choice(GIVEN, int(rng.integers(1, 3))) if rng.random() < 0.6 else _kchoice(rng, pool, int(rng.integers(1, 3)))))
        return sur + str(rng.choice(["", "", " ", " "])) + (giv if rng.random() < 0.75 else "")
    if k < 0.76:
        head = "".join(pool.pick(rng) if rng.random() < 0.55 else str(rng.choice(T_WORDS)) for _ in range(int(rng.integers(1, 3))))
        return head + str(rng.choice(PART)) + ("".join(_kchoice(rng, pool, int(rng.integers(1, 3)))) + str(rng.choice(PART)) if rng.random() < 0.5 else "")
    if k < 0.94: return "".join(_kchoice(rng, pool, int(rng.integers(1, 7))))
    return "".join(rng.choice(KANA[:83] if rng.random() < 0.5 else KANA[83:], int(rng.integers(2, 8))))


def sentence(rng):
    """頻度表の語を続けた、文らしい文字列(語の境目に空白は入れない)。ときどき「※」などで始める。"""
    s = str(rng.choice(["※", "※", "・", "注)", "(注)", "*", "①", "(1)", "1.", "■", "●", "□"])) + str(rng.choice(["", "", " "])) if rng.random() < 0.06 else ""
    for _ in range(int(rng.integers(2, 10))):
        s += ja_word(rng) if rng.random() < 0.85 else jp_word_v3(rng)
        if rng.random() < 0.08: s += "、"
    return s + ("。" if rng.random() < 0.3 else "")


def ident(rng):
    """番号・型番。実際の番号の作りに寄せる: 英字の接頭辞(O・I・Q も使う。PO・SO・MO のような「英字 + O」は多め)+ 年月や年 + 0 埋めの連番。数字のかたまりの長さは 2〜4・6・8 桁が中心。"""
    L = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"); D = list("0123456789"); r = rng.random; lt = lambda a, b: "".join(rng.choice(L, int(rng.integers(a, b))))
    def serial():   # 連番: 0 埋めが多い
        n = int(rng.choice([2, 3, 3, 4, 4, 4, 4, 5, 6])); v = int(rng.integers(0, 10 ** n) if r() < 0.35 else rng.integers(1, 10 ** int(rng.integers(1, n + 1))))
        return f"{v:0{n}d}" if r() < 0.85 else str(v)
    def date():   # 年月・年・年月日
        y = int(rng.integers(2019, 2029)); mo = int(rng.integers(1, 13)); k = r()
        return f"{y % 100:02d}{mo:02d}" if k < 0.45 else str(y) if k < 0.65 else f"{y % 100:02d}" if k < 0.75 else f"{y}{mo:02d}" if k < 0.88 else f"{y}{mo:02d}{int(rng.integers(1, 29)):02d}"
    if r() < 0.10: return lt(2, 5) + str(rng.choice(["", "", "", "-"])) + f"{int(rng.integers(1, 40)):0{int(rng.choice([2, 2, 3]))}d}"   # 機器名など(WEB01、MX01、SV-003)
    if r() < 0.10:   # 注文番号などの「英字 + O」: 後ろは年月か、0 で始まらない 4 桁以上の数
        po = str(rng.choice(list("PPPSSMMDWCNJQIRTBG"))) + "O"; nz = lambda: str(int(rng.integers(1, 10))) + "".join(rng.choice(D, int(rng.integers(3, 8)))); k = r()
        return po + date() + "-" + serial() if k < 0.4 else po + "-" + date() + "-" + serial() if k < 0.6 else po + nz() if k < 0.8 else po + "-" + nz()
    k = r(); pre = str(rng.choice(PRE)) if k < 0.2 else lt(1, 5) if k < 0.9 else lt(1, 3) + str(rng.choice(D)); sep = str(rng.choice(["-", "-", "-", "", "", "/", "_", "."])); k = r()
    if k < 0.24: return pre + date() + (sep or "-") + serial()
    if k < 0.40: return pre + "-" + date() + "-" + serial()
    if k < 0.56: return pre + serial()
    if k < 0.70: return pre + "-" + serial()
    if k < 0.76: return pre + sep + serial() + lt(1, 3)
    if k < 0.82: return lt(1, 3) + (sep or "-") + lt(1, 3) + serial()
    if k < 0.88: return pre + "-" + serial() + "-" + serial()
    if k < 0.92: return serial() + (sep or "-") + pre + (sep or "-") + serial()
    if k < 0.96: return f"No.{serial()}" if r() < 0.5 else f"[{pre}{serial()}]"
    return "".join(rng.choice(L + D + D, int(rng.integers(3, 12))))


def code_v3(rng):
    k = rng.random(); D = "0123456789"
    if k < 0.30: s = ident(rng)
    elif k < 0.42: s = G.date_str(rng, G.rand_date(rng, int(rng.integers(2019, 2028))))
    elif k < 0.56: a = int(rng.integers(1, 99999)) * int(rng.choice([1, 1, 10, 100, 1000])); s = str(rng.choice(["{:,}", "{:,}", "{:,}円", "¥{:,}", "{}", "{:,}-", "{:,}.00"])).format(a)
    elif k < 0.62: s = "".join(rng.choice(list(D), int(rng.choice([1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11]))))
    elif k < 0.67: s = f"{int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}" + (f":{int(rng.integers(0, 60)):02d}" if rng.random() < 0.4 else "")
    elif k < 0.71: s = f"{rng.uniform(0, 100):.{int(rng.integers(0, 3))}f}%"
    elif k < 0.75: s = str(rng.choice(["V", "v", "Ver.", "ver"])) + ".".join(str(int(rng.integers(0, 20))) for _ in range(int(rng.integers(2, 4))))
    elif k < 0.80: s = ".".join(str(int(rng.integers(0, 256))) for _ in range(4)) + (f"/{int(rng.integers(8, 33))}" if rng.random() < 0.25 else "")
    elif k < 0.84: s = f"0{int(rng.integers(1, 99))}-{int(rng.integers(100, 9999))}-{int(rng.integers(1000, 9999))}"
    elif k < 0.88: s = f"{en_word(rng).lower()}{str(rng.choice(['.', '_', '']))}{en_word(rng).lower()}@{en_word(rng).lower()}.{str(rng.choice(['co.jp', 'com', 'jp', 'ne.jp', 'or.jp']))}" if rng.random() < 0.5 else f"https://www.{en_word(rng).lower()}.{str(rng.choice(['co.jp', 'com', 'jp']))}/{en_word(rng).lower()}"
    elif k < 0.92: s = f"{int(rng.integers(1, 9999))}/{int(rng.integers(1, 9999))}" if rng.random() < 0.5 else f"{int(rng.integers(0, 999))}.{int(rng.integers(0, 999))}"
    elif k < 0.96: s = f"({int(rng.integers(1, 99))})" if rng.random() < 0.5 else f"#{int(rng.integers(1, 9999))}"
    else: s = f"{int(rng.integers(1, 13))}月{int(rng.integers(1, 29))}日" if rng.random() < 0.5 else f"第{int(rng.integers(1, 99))}{str(rng.choice(['条', '回', '期', '号', '版', '章']))}"
    r = rng.random(); n = lambda a, b: int(rng.integers(a, b))
    if r < 0.05: s = str(rng.choice(["+", "-", "▲", "△", "-", "±", "▼"])) + str(rng.choice(["{:,}", "{}.{}%", "{:,}円"])).format(n(1, 999999), n(0, 10))   # 符号つきの数
    elif r < 0.09: s = str(rng.choice(["", "", "Φ", "φ", "M", "R", "t"])) + str(n(1, 999)) + str(rng.choice(["×", "×", "x", "X", "*"])) + str(n(1, 999)) + str(rng.choice(["", "", "mm", "ST", "L", "×" + str(n(1, 99))]))   # 寸法
    elif r < 0.14: a = s; s = a + str(rng.choice(["〜", "〜", "~", "-", "→", "～"])) + (code_v3(rng) if rng.random() < 0.6 else "")   # 範囲(4/2〜4/7、12〜)
    elif r < 0.16: s = str(rng.choice(list("○×△●□■◇☆★※〃→←↑↓°§") + ["≦", "≧", "≠", "⇒", "α", "β", "μ", "Ω"])) + (s if rng.random() < 0.5 else "")
    elif r < 0.19: w = str(rng.choice(ITW)); s = w if rng.random() < 0.45 else w.upper() if rng.random() < 0.8 else w.capitalize()
    elif r < 0.21: w = str(rng.choice(["tcp", "udp", "tcp", "TCP", "UDP"])); s = f"{n(1, 65536)}/{w}"
    if rng.random() < 0.03: s = unicodedata.normalize("NFKC", s).translate({c: c + 0xFEE0 for c in range(0x30, 0x3A)})
    return s


def rand_line_v3(rng, max_chars=38):
    k = rng.random(); sp = lambda: " " * int(rng.choice([0, 1, 1, 2, 3])); q = rng.random
    if k < 0.025: return to_half(str(rng.choice(["カ)", "カ)", "(カ)", "ユ)", "", "", "フリコミ ", "シヤ)"])) + "".join(str(rng.choice(KATA)) if q() < 0.7 else "".join(rng.choice(KANA[83:], int(rng.integers(2, 8)))) for _ in range(int(rng.integers(1, 4)))) + str(rng.choice(["", "", "(カ", " " + code_v3(rng)])))[:max_chars]   # 半角カタカナ(振込の名義など)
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


_GL = {}


def glyph_ok(jf, s):
    """和文書体 jf が、文字列 s の ASCII 以外の字をすべて持っているか(無い字は空白や「豆腐」で描かれてしまう)。"""
    f = font(jf[0], jf[1], 20); nd = _GL.get((jf, None))
    if nd is None: nd = _GL[(jf, None)] = bytes(f.getmask("\uFFFE"))
    for c in s:
        if ord(c) < 128 or c.isspace(): continue
        v = _GL.get((jf, c))
        if v is None: m = f.getmask(c); v = _GL[(jf, c)] = m.getbbox() is not None and bytes(m) != nd
        if not v: return False
    return True


def pick_font(rng, s):
    """文字列 s を描ける和文書体を選ぶ(無作為に選んだ書体に無い字があれば、持っている書体を探す)。"""
    jf = JP_FONTS[int(rng.integers(len(JP_FONTS)))]
    if glyph_ok(jf, s): return jf
    for k in rng.permutation(len(JP_FONTS)):
        if glyph_ok(JP_FONTS[int(k)], s): return JP_FONTS[int(k)]
    return None


def ctc_len(lab): return len(lab) + sum(a == b for a, b in zip(lab, lab[1:]))   # CTC で必要なコマ数(同じ字が続くところは間に空白が要る)


def line_sample_v3(rng, H=32, max_w=640, text=None):
    """第3世代用の1行: (画像 uint8 [32, w], 正解文字列)。読み取りモデルは横 2 画素ごとに 1 コマ出す。細長い書体(横に縮める)と白抜き文字も作る。"""
    for _ in range(20):
        s = text if text is not None else rand_line_v3(rng); fs = int(rng.integers(10, 46)); jf = pick_font(rng, s)
        if jf is None: continue
        lf = LAT_FONTS[int(rng.integers(len(LAT_FONTS)))] if rng.random() < 0.4 else None; track = int(rng.choice([0, 0, 0, 0, 1, 2, 4]))
        pad_l, pad_r = int(rng.integers(0, fs)), int(rng.integers(0, fs)); top = int(rng.uniform(-0.08, 0.45) * fs); bot = int(rng.uniform(-0.05, 0.45) * fs); est = int(fs * (len(s) + 2) * 1.1) + pad_l + pad_r + track * len(s)
        im = Image.new("L", (est, fs * 3), 255); d = ImageDraw.Draw(im); y0 = fs
        if rng.random() < 0.25: draw_line(rng, d, int(rng.integers(0, fs * 2)), y0 - int(fs * rng.uniform(1.05, 1.5)), rand_line_v3(rng, 20), fs, jf, lf, 0)
        if rng.random() < 0.25: draw_line(rng, d, int(rng.integers(0, fs * 2)), y0 + int(fs * rng.uniform(1.05, 1.5)), rand_line_v3(rng, 20), fs, jf, lf, 0)
        chars, x1 = draw_line(rng, d, pad_l, y0, s, fs, jf, lf, 0, track)
        if rng.random() < 0.05: d.line([(pad_l, y0 + int(fs * 1.18)), (x1, y0 + int(fs * 1.18))], fill=0, width=1)   # 下線
        clutter(rng, d, est, fs * 3, fs); full = np.asarray(im)
        if rng.random() < float(os.environ.get("SHOW", 0.08)):   # 裏写り: 別の行を左右反転して薄く重ねる(正解には入れない)
            im2 = Image.new("L", im.size, 255); d2 = ImageDraw.Draw(im2); f2 = max(9, int(fs * rng.uniform(0.7, 1.3)))
            for yy in (y0 + int(fs * rng.uniform(-0.7, 0.5)), y0 + int(fs * rng.uniform(0.9, 1.6))): draw_line(rng, d2, int(rng.integers(0, fs * 3)), yy, rand_line_v3(rng, 34), f2, JP_FONTS[int(rng.integers(len(JP_FONTS)))], None, 0)
            b = cv2.GaussianBlur(np.asarray(im2)[:, ::-1].astype(np.float32), (0, 0), rng.uniform(0.4, 1.2)); full = np.clip(full.astype(np.float32) * (1 - rng.uniform(0.06, 0.33) * (1 - b / 255.0)), 0, 255).astype(np.uint8)
        a = full[max(0, y0 - top):y0 + fs + bot + int(fs * 0.12), :int(x1) + pad_r]
        if a.shape[0] < 8 or a.shape[1] < 8: continue
        if rng.random() < 0.5: ang = rng.uniform(-2.2, 2.2); M = cv2.getRotationMatrix2D((a.shape[1] / 2, a.shape[0] / 2), ang, 1.0); a = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderValue=255)
        r = rng.random(); sx = rng.uniform(0.6, 0.95) if r < 0.28 else rng.uniform(1.05, 1.3) if r < 0.33 else 1.0; w = int(round(a.shape[1] * H / a.shape[0] * sx))   # 細長い書体・幅広の書体
        if w > max_w or w < 8: continue
        if rng.random() < 0.5: a = degrade(rng, a); a = cv2.resize(a, (w, H), interpolation=cv2.INTER_AREA)
        else: a = degrade(rng, cv2.resize(a, (w, H), interpolation=cv2.INTER_AREA))
        lab = to_label(s)
        if rng.random() < 0.03: a = 255 - a   # 白抜き文字(読む側でも白黒を直すが、直し損ねに備える)
        if lab and (text is not None or ctc_len(lab) * 2 <= w - 2): return a, lab
    return np.full((H, 64), 255, np.uint8), OTHER


if __name__ == "__main__":
    rng = np.random.default_rng(0); os.makedirs("peek", exist_ok=True); rows = []
    for i in range(24): a, lab = line_sample(rng); print(a.shape, lab); rows.append(np.pad(a, ((2, 2), (2, 514 - a.shape[1])), constant_values=128))
    cv2.imwrite("peek/lines.png", np.concatenate(rows))
    a, cls, size = patch_sample(rng); vis = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    for gy, gx in zip(*np.where(cls > 0)): cv2.circle(vis, (int(gx * 4 + 2), int(gy * 4 + 2)), 2, (0, 0, 255) if CHARS[cls[gy, gx] - 1] != OTHER else (255, 128, 0), -1)
    cv2.imwrite("peek/patch.png", vis); print("chars", int((cls > 0).sum()), "ignore", int((cls < 0).sum()), "fonts", len(JP_FONTS), len(LAT_FONTS), "kanji", len(KANJI1), "classes", len(CHARS) + 1)
