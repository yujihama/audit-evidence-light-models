"""画像編集モデル(FLUX.2 klein)に「見た目だけ」変えさせるための、元のページを作る。字はこちらで正確に描くので、描いた行の文字と位置がそのまま正解になる。
  書くのは、法令の文をもとに LLM が作った文(law_filter.py の出力)。統合報告書のように、見出しと段落(1 段か 2 段)で組む。
usage: python law_pages.py SENT.txt OUT_DIR N   → OUT_DIR/pNNNN.png と pNNNN.json({"lines": [[x0, y0, x1, y1, 文字], …]})"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw
import ocrsynth as S
S.set_charset("v3")


def page(rng, sents, W=960, H=1344):
    im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im); lines = []; m = int(rng.integers(56, 96)); y = int(rng.integers(60, 110)); two = rng.random() < 0.3; fs = int(rng.integers(20, 25) if two else rng.integers(22, 33)); ink = int(rng.integers(0, 60))
    def put(x, y, s, f):
        bb = f.getbbox(s); d.text((x, y), s, font=f, fill=ink); lines.append([x + bb[0], y + bb[1], x + bb[2], y + bb[3], s])
    def sent():
        for _ in range(50):
            s = sents[int(rng.integers(len(sents)))]; jf = S.pick_font(rng, s)
            if jf is not None and S.OTHER not in S.to_label(s): return s, jf
        raise RuntimeError("描ける文がありません")
    if rng.random() < 0.8:   # 見出し
        s, jf = sent(); hs = int(fs * rng.uniform(1.3, 1.7)); f = S.font(jf[0], jf[1], hs); s = s[:int(rng.integers(6, 17))].rstrip("、。")
        while f.getlength(s) > W - 2 * m and len(s) > 4: s = s[:-1]
        put(m, y, s, f); y += int(hs * rng.uniform(1.8, 2.6))
    cols = [(m, W // 2 - 18), (W // 2 + 18, W - m)] if two else [(m, W - m)]; y0 = y
    for x0, x1 in cols:
        y = y0
        while y + fs * 1.3 < H - m:
            s, jf = sent(); f = S.font(jf[0], jf[1], fs); pitch = int(fs * rng.uniform(1.5, 1.95)); txt = s
            for _ in range(int(rng.integers(0, 3))): txt += sent()[0] if S.pick_font(rng, txt) else ""   # 段落 = 1〜3 文
            txt = "".join(c for c in txt if S.glyph_ok(jf, c)); x = x0 + (fs if rng.random() < 0.5 else 0)
            while txt and y + fs * 1.3 < H - m:
                n = 1
                while n < len(txt) and f.getlength(txt[:n + 1]) <= x1 - x: n += 1
                if len(txt[:n].strip()) >= 2: put(x, y, txt[:n].strip(), f)
                txt = txt[n:]; x = x0; y += pitch
            y += int(pitch * rng.uniform(0.3, 1.1))
    return im, {"lines": lines}


if __name__ == "__main__":
    sents = [s for s in open(sys.argv[1], encoding="utf-8").read().split("\n") if s]; out, n = sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True); nl = 0
    for i in range(n): im, meta = page(np.random.default_rng(888000 + i), sents); im.save(f"{out}/p{i:04d}.png"); json.dump(meta, open(f"{out}/p{i:04d}.json", "w", encoding="utf-8"), ensure_ascii=False); nl += len(meta["lines"])
    print("PAGESDONE", n, "ページ", nl, "行")
