"""各和文書体が第3世代の字種のうち何字を持っていないかを数える。"""
import ocrsynth as S
S.set_charset("v3"); cs = [c for c in S.CHARS if ord(c) > 127] + list("ｱｶﾞﾊﾟｰ")
for jf in S.JP_FONTS:
    miss = [c for c in cs if not S.glyph_ok(jf, c)]; print(jf[0], jf[1], "無い字", len(miss), "".join(miss[:40]))
