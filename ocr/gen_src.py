"""画像編集モデルに「見た目だけ」変えさせるための、元のページを作る。字はこちらで正確に描くので、書いた文字列の一覧がそのまま正解になる(すべて架空の値)。
  4 割のページは、値を手書き風の書体で描く。 usage: python gen_src.py OUT_DIR N   → OUT_DIR/pNNNN.png と pNNNN.json({"title", "strings": [書いた文字列], "hand": 値が手書き風か})"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import gen_codex as GC
S = GC.S; FD = "C:/Windows/Fonts/"
PRINT = [f for f in ("BIZ-UDGothicR.ttc", "BIZ-UDMinchoM.ttc", "msgothic.ttc", "msmincho.ttc", "meiryo.ttc", "YuGothM.ttc", "yumin.ttf") if os.path.exists(FD + f)]; HAND = [f for f in ("HGRGY.TTC", "HGRSKP.TTF", "HGRKK.TTC", "UDDigiKyokashoN-R.ttc") if os.path.exists(FD + f)]
if os.environ.get("FONT_DIR"):   # 利用条件のはっきりした書体だけで描く(free_fonts.py。docs/release_checklist.md)
    import free_fonts
    FD = ""; _jp, _lat, HAND = free_fonts.listing(os.environ["FONT_DIR"]); PRINT = [f for f, _ in _jp if f not in HAND]
COLS = ["品番", "品名", "数量", "金額"]


def page(rng, W=960, H=1344):
    title, items = GC.content(rng); hand = rng.random() < 0.4; fs = int(rng.integers(24, 36)); fp = ImageFont.truetype(FD + str(rng.choice(PRINT)), fs); fv = ImageFont.truetype(FD + str(rng.choice(HAND)), int(fs * 1.15)) if hand else fp; ft = ImageFont.truetype(FD + str(rng.choice(PRINT)), int(fs * 1.7))
    im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im); out = [title]; d.text((W // 2, 110), title, font=ft, fill=0, anchor="mm"); x0 = int(rng.integers(60, 110)); x1 = W - x0; xm = x0 + int(rng.integers(210, 280)); rh = int(fs * rng.uniform(2.0, 2.7)); y = 200; ink = int(rng.integers(0, 70)) if hand else 0
    for k, v in items:
        d.rectangle([x0, y, x1, y + rh], outline=0, width=2); d.line([xm, y, xm, y + rh], fill=0, width=2); d.text((x0 + 22, y + rh // 2), k, font=fp, fill=0, anchor="lm"); d.text((xm + 26, y + rh // 2), v, font=fv, fill=ink, anchor="lm"); out += [k, v]; y += rh
    y += int(rh * 0.8); n = int(rng.integers(2, 6)); xs = [x0, x0 + 190, x0 + 470, x0 + 600, x1]
    if y + (n + 1) * rh < H - 60:   # 明細の表
        for j, c in enumerate(COLS): d.rectangle([xs[j], y, xs[j + 1], y + rh], outline=0, width=2, fill=225); d.text((xs[j] + 16, y + rh // 2), c, font=fp, fill=0, anchor="lm"); out.append(c)
        for i in range(n):
            y += rh; row = [S.ident(rng), GC.G.item(rng), str(int(rng.integers(1, 999))), "{:,}".format(int(rng.integers(100, 999999)))]
            for j, v in enumerate(row):
                while d.textlength(v, font=fv) > xs[j + 1] - xs[j] - 30 and len(v) > 2: v = v[:-1]
                d.rectangle([xs[j], y, xs[j + 1], y + rh], outline=0, width=2); d.text((xs[j] + 16, y + rh // 2), v, font=fv, fill=ink, anchor="lm"); out.append(v)
    return im, {"title": title, "strings": out, "hand": bool(hand)}


if __name__ == "__main__":
    out, n = sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True)
    for i in range(n): im, meta = page(np.random.default_rng(777000 + i)); im.save(f"{out}/p{i:04d}.png"); json.dump(meta, open(f"{out}/p{i:04d}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("SRCDONE", n)
