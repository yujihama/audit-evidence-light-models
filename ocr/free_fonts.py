"""再配布できるモデルを作り直すときに使う、利用条件のはっきりした書体の一覧(配布に向けた整理。docs/release_checklist.md)。
  合成の字と印影は、今まで作業した Windows PC の書体で描いていた。Windows・Office に付く書体は、描いた画像を機械学習に使うことについて条件がはっきりしない。
  ここに挙げるのは、SIL Open Font License 1.1 または Apache License 2.0 で公開されている書体だけ(Google Fonts の配布物。google/fonts リポジトリの ofl/ と apache/ のフォルダ)。
  書体のファイルは、このリポジトリには入れない(get で取りに行く)。

usage:
  python free_fonts.py get DIR      → 書体を DIR に取りに行く(raw.githubusercontent.com)
  python free_fonts.py check DIR    → 読み手の字種(models/g3f/chars.txt)を、DIR の書体がどれだけ持っているかを表示する
学習のとき: 環境変数 FONT_DIR=DIR を付けて合成のスクリプト(ocrsynth.py、sealsynth.py、detsynth.py、gen_src.py)を動かすと、Windows の書体の代わりにこの書体だけを使う。"""
import os, sys, urllib.parse, urllib.request
BASE = "https://raw.githubusercontent.com/google/fonts/main/"
# (google/fonts の中のパス, 役目, 利用条件)。役目: gothic ゴシック / mincho 明朝 / maru 丸ゴシック / kyokasho 教科書体 / hand 手書き風 / brush 筆書き風 / dot ドット(感熱紙のレシート風)/ mono 等幅 / latin 欧文
FONTS = [
    ("ofl/notosansjp/NotoSansJP[wght].ttf", "gothic", "OFL-1.1"), ("ofl/bizudgothic/BIZUDGothic-Regular.ttf", "gothic", "OFL-1.1"), ("ofl/bizudgothic/BIZUDGothic-Bold.ttf", "gothic", "OFL-1.1"), ("ofl/bizudpgothic/BIZUDPGothic-Regular.ttf", "gothic", "OFL-1.1"),
    ("ofl/mplus1p/MPLUS1p-Regular.ttf", "gothic", "OFL-1.1"), ("ofl/mplus1p/MPLUS1p-Bold.ttf", "gothic", "OFL-1.1"), ("ofl/zenkakugothicnew/ZenKakuGothicNew-Regular.ttf", "gothic", "OFL-1.1"), ("ofl/zenkakugothicnew/ZenKakuGothicNew-Bold.ttf", "gothic", "OFL-1.1"),
    ("ofl/sawarabigothic/SawarabiGothic-Regular.ttf", "gothic", "OFL-1.1"), ("ofl/ibmplexsansjp/IBMPlexSansJP-Regular.ttf", "gothic", "OFL-1.1"), ("apache/kosugi/Kosugi-Regular.ttf", "gothic", "Apache-2.0"),
    ("ofl/notoserifjp/NotoSerifJP[wght].ttf", "mincho", "OFL-1.1"), ("ofl/bizudmincho/BIZUDMincho-Regular.ttf", "mincho", "OFL-1.1"), ("ofl/bizudmincho/BIZUDMincho-Bold.ttf", "mincho", "OFL-1.1"), ("ofl/bizudpmincho/BIZUDPMincho-Regular.ttf", "mincho", "OFL-1.1"),
    ("ofl/zenoldmincho/ZenOldMincho-Regular.ttf", "mincho", "OFL-1.1"), ("ofl/sawarabimincho/SawarabiMincho-Regular.ttf", "mincho", "OFL-1.1"), ("ofl/shipporimincho/ShipporiMincho-Regular.ttf", "mincho", "OFL-1.1"), ("ofl/hinamincho/HinaMincho-Regular.ttf", "mincho", "OFL-1.1"),
    ("ofl/zenmarugothic/ZenMaruGothic-Regular.ttf", "maru", "OFL-1.1"), ("apache/kosugimaru/KosugiMaru-Regular.ttf", "maru", "Apache-2.0"),
    ("ofl/kleeone/KleeOne-Regular.ttf", "kyokasho", "OFL-1.1"), ("ofl/zenkurenaido/ZenKurenaido-Regular.ttf", "hand", "OFL-1.1"), ("ofl/yomogi/Yomogi-Regular.ttf", "hand", "OFL-1.1"), ("ofl/yujisyuku/YujiSyuku-Regular.ttf", "brush", "OFL-1.1"),
    ("ofl/dotgothic16/DotGothic16-Regular.ttf", "dot", "OFL-1.1"), ("ofl/mplus1code/MPLUS1Code[wght].ttf", "mono", "OFL-1.1"),
    ("ofl/arimo/Arimo[wght].ttf", "latin", "OFL-1.1"), ("ofl/tinos/Tinos-Regular.ttf", "latin", "OFL-1.1"), ("ofl/cousine/Cousine-Regular.ttf", "latin", "OFL-1.1"), ("ofl/carlito/Carlito-Regular.ttf", "latin", "OFL-1.1"), ("ofl/courierprime/CourierPrime-Regular.ttf", "latin", "OFL-1.1"),
    ("ofl/robotomono/RobotoMono[wght].ttf", "latin", "OFL-1.1"), ("ofl/roboto/Roboto[wdth,wght].ttf", "latin", "OFL-1.1"), ("ofl/sourcesans3/SourceSans3[wght].ttf", "latin", "OFL-1.1"), ("ofl/inconsolata/Inconsolata[wdth,wght].ttf", "latin", "OFL-1.1"),
    ("ofl/librebaskerville/LibreBaskerville[wght].ttf", "latin", "OFL-1.1"), ("ofl/caveat/Caveat[wght].ttf", "latin-hand", "OFL-1.1")]
HAND = ("kyokasho", "hand", "brush")   # 手書き風として使う役目(gen_src.py の HAND の代わり)


def local(path): return os.path.basename(path).replace("[", "_").replace("]", "").replace(",", "_")


def get(d):
    os.makedirs(d, exist_ok=True); ok = 0
    for p, role, lic in FONTS:
        f = os.path.join(d, local(p))
        if not os.path.exists(f):
            try: urllib.request.urlretrieve(BASE + urllib.parse.quote(p), f)
            except Exception as e: print("  取れなかった:", p, e); continue
        ok += 1
    print(f"{ok} / {len(FONTS)} 個の書体が {d} にあります")


def listing(d):
    """DIR にある書体 → (和文の書体 [(パス, 0)], 欧文の書体 [パス], 手書き風の和文の書体 [パス])。ocrsynth.py が FONT_DIR のときに使う。"""
    jp, lat, hand = [], [], []
    for p, role, lic in FONTS:
        f = os.path.join(d, local(p))
        if not os.path.exists(f): continue
        if role.startswith("latin"): lat.append(f)
        else:
            jp.append((f, 0))
            if role in HAND: hand.append(f)
    return jp, lat, hand


def check(d):
    from PIL import ImageFont
    here = os.path.dirname(os.path.abspath(__file__))
    chars = None
    for sub in ("g3f", "g3f_clean", "g3f_sp"):
        p = os.path.join(here, "models", sub, "chars.txt")
        if os.path.exists(p):
            chars = open(p, encoding="utf-8").read().rstrip("\n")
            break
    if chars is None:
        os.environ.setdefault("FONT_DIR", d)
        import sys as _sys
        if here not in _sys.path:
            _sys.path.insert(0, here)
        import commercial_synth as CS
        chars = CS.CLEAN_CHARS
    jp, lat, hand = listing(d); need = [c for c in chars if not c.isascii()]; have = set()
    for f, _ in jp:
        ft = ImageFont.truetype(f, 20); nd = bytes(ft.getmask("￾")); mine = {c for c in need if bytes(ft.getmask(c)) != nd and ft.getmask(c).getbbox()}; have |= mine; print(f"  {os.path.basename(f):38} {len(mine):5} / {len(need)} 字")
    miss = [c for c in need if c not in have]; print(f"和文の書体 {len(jp)} 個(うち手書き風 {len(hand)})、欧文の書体 {len(lat)} 個。読み手の字種(ASCII 以外 {len(need)} 字)のうち、どれかの書体が持っている字: {len(have)}。どの書体にも無い字: {''.join(miss) or 'なし'}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "get": get(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "check": check(sys.argv[2])
    else: print(__doc__)
